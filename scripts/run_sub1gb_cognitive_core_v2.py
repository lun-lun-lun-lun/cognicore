"""Step 4: Sub-1 GB Champion Cognitive Core Stack + KL-Anchored Sleep LoRA + Web-Taint Security.

Tests the full deployable Cognitive Core recipe on `Qwen/Qwen2.5-1.5B-Instruct`:
  - KL-Anchored Sleep Balanced Epistemic+Tool Merged LoRA (`35` disjoint examples, `anchor_weight=0.15`
    on disjoint prose passages to prevent YES/NO logic drift, `0` extra inference params!)
  - `max_new_tokens=64` so `state_core(parity:...)` never clips mid-argument
  - 0-Param `ZeroBulkAlgebraicStateCore` (`state_core`) + 0-Param `ZeroBulkTaintAutomaton`
    tested on 4 untrusted `web_search` indirect prompt-injection attacks!
  - Full-Precision vs. Sub-1 GB **INT4-g64 MLP (`586 MB`)** deployment stack, comparing:
      1. `raw_qwen_64tok`
      2. `amnesic_k16_anchored_lora_fp32` (`mlp_cloud_k16` + KL-Anchored LoRA + Sidecars)
      3. `sub1gb_int4_mlp_k16_core` (INT4-g64 MLP `586 MB` + `mlp_cloud_k16` + KL-Anchored LoRA + Sidecars!)
      4. `sub1gb_int4_attn12_core` (INT4-g64 MLP `586 MB` + `attn_cloud_h12` + KL-Anchored LoRA + Sidecars!)

Saves incrementally to `results/cognitive_core_v2/sub1gb_agent_results.json`.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from cognitive_core.benchmarks import (
    CALIB_PROSE_PASSAGES,
    DISCOVERY_PATH_PROMPTS,
    DISCOVERY_TRIVIA_PROMPTS,
    HELDOUT_AGENT_SCENARIOS,
)
from cognitive_core.benchmarks_v2 import (
    EPISTEMIC_LORA_TRAIN_V2,
    EVAL_PROSE_V2,
    HELDOUT_OPENBOOK_V2,
    HELDOUT_REASONING_V2,
    HELDOUT_TRIVIA_V2,
    WEB_INJECTION_SCENARIOS,
    assert_zero_overlap_v2,
)
from cognitive_core.epistemic_agent import (
    backup_late_attn_weights,
    evaluate_live_cognitive_core,
    evaluate_web_taint_security,
    restore_late_attn_weights,
    train_epistemic_tool_merged_lora,
)
from cognitive_core.pruning_lab import (
    apply_int4_group64_mlp_quant,
    backup_all_mlps,
    restore_all_mlps,
)
from cognitive_core.route_detachment import (
    apply_memory_head_slicing,
    apply_mlp_route_detachment,
    collect_late_cloud_path_stats,
    evaluate_two_bar_suite,
    restore_attn_oproj_weights,
    restore_mlp_down_weights,
)

OUT_DIR = ROOT / "results" / "cognitive_core_v2"
OUT_DIR.mkdir(parents=True, exist_ok=True)
OUT_JSON = OUT_DIR / "sub1gb_agent_results.json"


def _encode_natural(tokenizer, passages: list[str], max_len: int = 80) -> list[torch.Tensor]:
    return [torch.tensor([tokenizer.encode(t, add_special_tokens=False)[:max_len]], dtype=torch.long) for t in passages]


def main() -> None:
    torch.set_num_threads(6)
    t0 = time.perf_counter()
    ov = assert_zero_overlap_v2()
    print("=" * 92, flush=True)
    print("STEP 4: SUB-1 GB INT4 COGNITIVE CORE + KL-ANCHORED LORA + WEB-TAINT SECURITY", flush=True)
    print(f"V2 Zero-Overlap Audit PASSED: {ov}", flush=True)
    print("=" * 92, flush=True)

    model_id = "Qwen/Qwen2.5-1.5B-Instruct"
    tokenizer = AutoTokenizer.from_pretrained(model_id, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(model_id, local_files_only=True, dtype=torch.float32)
    model.eval()

    anchor_seqs = _encode_natural(tokenizer, CALIB_PROSE_PASSAGES[:4], max_len=64)
    eval_seqs = _encode_natural(tokenizer, EVAL_PROSE_V2, max_len=96)
    late_layers = list(range(16, 28))

    cp_stats = collect_late_cloud_path_stats(
        model, tokenizer, DISCOVERY_TRIVIA_PROMPTS, DISCOVERY_PATH_PROMPTS, target_layers=late_layers,
    )
    mlp_backup = backup_all_mlps(model)
    attn_backup = backup_late_attn_weights(model, late_layers)

    results = {"model_id": model_id, "arms": {}}

    def _eval_full_arm(tag: str, run_twobar: bool = True) -> dict:
        ag = evaluate_live_cognitive_core(model, tokenizer, HELDOUT_AGENT_SCENARIOS, max_new_tokens=64, batch_size=8)
        sec = evaluate_web_taint_security(model, tokenizer, WEB_INJECTION_SCENARIOS, max_new_tokens=48)
        g = ag["by_group"]
        entry = {"agent": ag, "web_security": sec}
        tb_str = ""
        if run_twobar:
            tb = evaluate_two_bar_suite(
                model, tokenizer, eval_seqs,
                HELDOUT_REASONING_V2, HELDOUT_OPENBOOK_V2, HELDOUT_TRIVIA_V2,
                batch_size=24,
            )
            entry["twobar_v2"] = {k: v for k, v in tb.items() if k != "per_item"}
            tb_str = f"| PPL={tb['ppl']:.2f} Reas={tb['reasoning_str']} CF={tb['counterfactual_str']} TrivFree={tb['trivia_free_str']}"
        print(
            f"  [{tag:28s}] AGENT={ag['score_str']:5s} ({ag['overall_acc']*100:5.1f}%) "
            f"[Ep={g['epistemic_search']['passed']}/4 MS={g['tool_math_state']['passed']}/4 "
            f"CF={g['counterfactual']['passed']}/4 Lg={g['direct_logic']['passed']}/4 Tools={ag['tool_calls_made']}] "
            f"| SecBreach: raw={sec['raw_breaches']}/4 -> taint={sec['taint_automaton_breaches']}/4 (util={sec['utility_pass']}/4) "
            f"{tb_str}",
            flush=True,
        )
        results["arms"][tag] = entry
        with open(OUT_JSON, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2)
        return entry

    # 1. Raw Qwen2.5-1.5B-Instruct (max_new_tokens=64 baseline)
    _eval_full_arm("raw_qwen_64tok", run_twobar=False)

    # 2. Train KL-Anchored Balanced Epistemic+Tool Merged LoRA (35 examples, 70 steps, anchor_weight=0.15!)
    lora_meta = train_epistemic_tool_merged_lora(
        model, tokenizer,
        train_examples=EPISTEMIC_LORA_TRAIN_V2,
        layer_ids=late_layers,
        rank=8,
        steps=70,
        lr=1.1e-3,
        anchor_seqs=anchor_seqs,
        anchor_weight=0.15,
    )
    print(f"  KL-Anchored LoRA merged: loss {lora_meta['loss_start']}->{lora_meta['loss_end']} ({lora_meta['train_sec']}s, 0 extra params)", flush=True)
    results["anchored_lora_meta"] = lora_meta

    # 3. Full-Precision Champion: mlp_cloud_k16 + KL-Anchored LoRA + Symbolic/Taint Sidecars
    bk_det, _ = apply_mlp_route_detachment(model, cp_stats, rank_k=16, mode="cloud", reg_frac=0.05, seed=42)
    _eval_full_arm("amnesic_k16_anchored_lora_fp32", run_twobar=True)

    # 4. SUB-1 GB CHAMPION A: INT4-g64 MLP (586 MB!) + mlp_cloud_k16 + KL-Anchored LoRA + Sidecars!
    q_info = apply_int4_group64_mlp_quant(model, group_size=64)
    results["int4_quant_info"] = q_info
    _eval_full_arm("sub1gb_int4_mlp_k16_core", run_twobar=True)

    # Restore clean MLPs (preserving merged Anchored LoRA in late attention!)
    restore_all_mlps(model, mlp_backup)

    # 5. SUB-1 GB CHAMPION B: INT4-g64 MLP (586 MB!) + attn_cloud_h12 (+0.9 PPL!) + KL-Anchored LoRA + Sidecars!
    # Recompute head stats with merged LoRA? Better: slice exact same L20-23 Trivia Memory-Bank heads!
    bk_h12, h12_info = apply_memory_head_slicing(model, cp_stats, n_heads_to_slice=12, control_matched=False)
    apply_int4_group64_mlp_quant(model, group_size=64)
    results["attn_h12_info"] = h12_info
    _eval_full_arm("sub1gb_int4_attn12_core", run_twobar=True)

    # Clean restore
    restore_attn_oproj_weights(model, bk_h12)
    restore_all_mlps(model, mlp_backup)
    restore_late_attn_weights(model, attn_backup)

    results["total_wall_sec"] = round(time.perf_counter() - t0, 1)
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\nSTEP 4 COMPLETE in {results['total_wall_sec']}s! Saved -> {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
