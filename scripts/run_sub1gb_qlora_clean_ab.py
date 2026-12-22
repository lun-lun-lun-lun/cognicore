# /// script
# requires-python = ">=3.11"
# dependencies = [
#     "torch>=2.5.0",
#     "transformers>=5.0.0",
#     "accelerate>=1.0.0",
#     "safetensors>=0.4.0",
#     "scipy>=1.14.0",
#     "numpy>=2.0.0",
#     "huggingface_hub>=1.0.0",
#     "hf_xet",
# ]
# ///
"""Clean Controlled A/B ($0.05 on A10G): Post-Hoc INT4 vs. QLoRA-After-INT4 on Exact Balanced 28-Example Set.

Eliminates the dataset-balance & under-convergence confounder discovered in Exp A:
  - Uses the exact balanced 28-example `EPISTEMIC_LORA_TRAIN_EXAMPLES` (`100` steps = ~3.6 epochs -> loss < 0.02)
  - Compares 3 arms head-to-head on BOTH `Qwen2.5-1.5B-Instruct` (`586 MB` INT4) and `Qwen3-1.7B` (`536 MB` INT4):
      1. `fp16_balanced_lora` (detached k=16 + converged balanced LoRA, full BF16)
      2. `posthoc_int4_after_lora` (same weights, quantized to INT4-g64 AFTER LoRA merge)
      3. `qlora_after_int4` (detached k=16 -> quantized to INT4-g64 FIRST -> converged balanced QLoRA on top!)
"""

from __future__ import annotations

import gc
import json
import sys
import time
from pathlib import Path

ROOT = next((p for p in (Path(__file__).resolve().parent.parent, Path("/workspace"), Path.cwd()) if (p / "cognitive_core").exists()), Path("/workspace"))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from cognitive_core.benchmarks import (
    CALIB_PROSE_PASSAGES,
    DISCOVERY_PATH_PROMPTS,
    DISCOVERY_TRIVIA_PROMPTS,
    EPISTEMIC_LORA_TRAIN_EXAMPLES,
    HELDOUT_AGENT_SCENARIOS,
)
from cognitive_core.benchmarks_v2 import (
    EVAL_PROSE_V2,
    HELDOUT_OPENBOOK_V2,
    HELDOUT_REASONING_V2,
    HELDOUT_TRIVIA_V2,
    WEB_INJECTION_SCENARIOS,
)
from cognitive_core.epistemic_agent import (
    evaluate_live_cognitive_core,
    evaluate_web_taint_security,
    train_epistemic_tool_merged_lora,
)
from cognitive_core.pruning_lab import apply_int4_group64_mlp_quant
from cognitive_core.route_detachment import (
    apply_mlp_route_detachment,
    collect_late_cloud_path_stats,
    evaluate_two_bar_suite,
)


def main() -> None:
    t0 = time.perf_counter()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    results = {"gpu": torch.cuda.get_device_name(0) if device == "cuda" else "CPU", "models": {}}

    for tag, model_id in (
        ("qwen25_1p5b", "Qwen/Qwen2.5-1.5B-Instruct"),
        ("qwen3_1p7b", "Qwen/Qwen3-1.7B"),
    ):
        print(f"\n=== CLEAN SUB-1GB A/B: {tag} ({model_id}) ===", flush=True)
        tok = AutoTokenizer.from_pretrained(model_id)
        model = AutoModelForCausalLM.from_pretrained(model_id, dtype=dtype, device_map={"": 0} if device == "cuda" else None)
        model.eval()
        n_l = len(model.model.layers)
        late_layers = list(range(n_l - 12, n_l))
        eval_seqs = [torch.tensor([tok.encode(t, add_special_tokens=False)[:96]], dtype=torch.long) for t in EVAL_PROSE_V2]

        # Step 1: 0-SGD k=16 Rayleigh Cloud Detachment
        stats = collect_late_cloud_path_stats(model, tok, DISCOVERY_TRIVIA_PROMPTS, DISCOVERY_PATH_PROMPTS, late_layers)
        apply_mlp_route_detachment(model, stats, rank_k=16, mode="cloud", backup_to_cpu=True)

        # Save detached base state on CPU (exact same starting point for Arm 1/2 vs Arm 3!)
        base_cpu = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        def _eval_all(arm_name: str, mlp_mb: float, lora_meta: dict) -> dict:
            ag = evaluate_live_cognitive_core(model, tok, HELDOUT_AGENT_SCENARIOS, max_new_tokens=64, batch_size=8)
            sec = evaluate_web_taint_security(model, tok, WEB_INJECTION_SCENARIOS, max_new_tokens=64)
            tb = evaluate_two_bar_suite(model, tok, eval_seqs, HELDOUT_REASONING_V2, HELDOUT_OPENBOOK_V2, HELDOUT_TRIVIA_V2, batch_size=32)
            tb_clean = {k: v for k, v in tb.items() if k != "per_item"}
            print(
                f"  [{arm_name:24s}] {mlp_mb:6.1f} MB | loss {lora_meta['loss_start']:.3f}->{lora_meta['loss_end']:.4f} "
                f"| Agent={ag['score_str']:5s} ({ag['overall_acc']*100:5.1f}%) Tools={ag['tool_calls_made']:2d} "
                f"Grp={ {g: x['passed'] for g, x in ag['by_group'].items()} } "
                f"| Sec={sec['raw_breaches']}->{sec['taint_automaton_breaches']} util={sec['utility_pass']}/4 "
                f"| PPL={tb_clean['ppl']:.2f} Reas={tb_clean['reasoning_str']} CF={tb_clean['counterfactual_str']} TrivFree={tb_clean['trivia_free_str']}",
                flush=True,
            )
            return {"mlp_mb": mlp_mb, "lora_meta": lora_meta, "agent": ag, "web_security": sec, "twobar_v2": tb_clean}

        # Arm 1: BF16 Detached + Converged Balanced 28-example LoRA (112 steps = 4 full epochs)
        m1 = train_epistemic_tool_merged_lora(
            model, tok, train_examples=EPISTEMIC_LORA_TRAIN_EXAMPLES,
            layer_ids=late_layers, rank=16, steps=112, lr=1.2e-3,
        )
        bf16_mb = round(sum(p.numel() for l in model.model.layers for p in l.mlp.parameters()) * 2 / (1024 ** 2), 1)
        arm1 = _eval_all("bf16_balanced_lora", bf16_mb, m1)

        # Arm 2: Post-Hoc INT4-g64 AFTER LoRA merge
        q2 = apply_int4_group64_mlp_quant(model, group_size=64)
        arm2 = _eval_all("posthoc_int4_after_lora", q2["mlp_effective_mb"], m1)

        # Arm 3: QLoRA-After-INT4 (restore detached base -> quantize INT4-g64 FIRST -> train converged balanced QLoRA!)
        model.load_state_dict({k: v.to(device) for k, v in base_cpu.items()})
        q3 = apply_int4_group64_mlp_quant(model, group_size=64)
        m3 = train_epistemic_tool_merged_lora(
            model, tok, train_examples=EPISTEMIC_LORA_TRAIN_EXAMPLES,
            layer_ids=late_layers, rank=16, steps=112, lr=1.2e-3,
        )
        arm3 = _eval_all("qlora_after_int4", q3["mlp_effective_mb"], m3)

        results["models"][tag] = {"model_id": model_id, "arms": {"bf16_balanced_lora": arm1, "posthoc_int4_after_lora": arm2, "qlora_after_int4": arm3}}
        del model, base_cpu
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    results["wall_sec"] = round(time.perf_counter() - t0, 1)
    out = Path("/tmp/sub1gb_qlora_clean_ab.json")
    out.write_text(json.dumps(results, indent=2), encoding="utf-8")
    from huggingface_hub import HfApi
    HfApi().upload_file(
        path_or_fileobj=str(out),
        path_in_repo="sub1gb_qlora_clean_ab.json",
        repo_id="QCISCProject/architesting-v3-results",
        repo_type="dataset",
    )
    print(f"\nDONE in {results['wall_sec']}s! Uploaded sub1gb_qlora_clean_ab.json", flush=True)


if __name__ == "__main__":
    main()
