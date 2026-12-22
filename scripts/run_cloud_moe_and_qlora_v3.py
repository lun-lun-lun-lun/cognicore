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
"""Cloud-GPU V3 Showdown: 30B Sparse MoE vs. Native 4B Dense, CAD Baseline, and Sub-1 GB QLoRA-After-INT4.

Designed for a single 1x RTX PRO 6000 (96 GB, $2.75/hr) or 1x A100-80GB ($2.50/hr) HF Job (~35-45 min, ~$2-$3 USD):

  1. Experiment A — Sub-1 GB QLoRA-After-INT4 Fix (`Qwen2.5-1.5B-Instruct` & `Qwen3-1.7B`):
       - Applies 0-SGD `k=16` Rayleigh Cloud Detachment
       - Quantizes ALL 28 MLPs to INT4-g64 (`586 MB` / `~650 MB`) FIRST
       - Runs balanced QLoRA sleep on late attention `q/v/o` (with light KL anchor `w=0.03` vs `0.0`)
       - Evaluates Live 16-Task Agent + 4-Scenario Web-Taint Security + 152-Item V2 Two-Bar!
       -> Directly tests whether training QLoRA AFTER INT4 recovers `14-16/16` live tool use inside <1 GB!

  2. Experiment B — Native Dense Matched-RAM Baseline (`Qwen/Qwen3-4B`, 4.02B params):
       - Full 152-item V2 suite: `full_baseline`, `mlp_cloud_k16`, `mlp_cloud_k32`, `combo_mlp_k8_attn_h8`,
         `ctrl_random_ortho_k16`, `ctrl_inverted_path_k16`, plus Context-Aware Decoding (`cad_alpha_0.5/1.0`, 2x FLOPs)!

  3. Experiment C — 64-Expert Sparse MoE (`allenai/OLMoE-1B-7B-0924-Instruct`, 6.9B / 1.3B active):
       - Full 152-item V2 suite: `full_baseline`, `moe_cloud_k16`, `moe_cloud_k32`, `ctrl_random_ortho_k16`,
         `ctrl_inverted_path_k16`, `cad_alpha_0.5/1.0`, AND physical 0-SGD Expert Carving (`16/64` experts -> ~2.0B)!

  4. Experiment D — Frontier 128-Expert Sparse MoE (`Qwen/Qwen3-30B-A3B`, 30.5B / 3.3B active):
       - Full 152-item V2 suite: `full_baseline`, `moe_cloud_k16`, `moe_cloud_k32`, `ctrl_random_ortho_k16`,
         `ctrl_inverted_path_k16`, `cad_alpha_0.5/1.0`, AND physical 0-SGD Expert Carving (`12/128` experts -> ~4.0B,
         exact matched-RAM head-to-head against native `Qwen3-4B`!) + contrastive carving (`cw=0.5`)!

Supports `--smoke-test` (runs every single code path locally on CPU in <15s using tiny synthetic MoE & dense configs).
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional

# Resolve repo root whether run directly from repo or mounted at /workspace in HF Jobs
SCRIPT_PATH = Path(__file__).resolve()
CANDIDATE_ROOTS = [
    SCRIPT_PATH.parent.parent,
    Path("/workspace"),
    Path.cwd(),
]
ROOT = next((p for p in CANDIDATE_ROOTS if (p / "cognitive_core").exists()), SCRIPT_PATH.parent.parent)
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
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
    paired_bootstrap_diff_ci,
)
from cognitive_core.epistemic_agent import (
    evaluate_live_cognitive_core,
    evaluate_web_taint_security,
    train_epistemic_tool_merged_lora,
)
from cognitive_core.pruning_lab import apply_int4_group64_mlp_quant
from cognitive_core.route_detachment import (
    apply_memory_head_slicing,
    apply_mlp_route_detachment,
    carve_moe_experts_0sgd,
    collect_late_cloud_path_stats,
    evaluate_cad_openbook,
    evaluate_two_bar_suite,
    restore_attn_oproj_weights,
    restore_mlp_down_weights,
)


def _free_gpu() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _save_and_maybe_upload(results: dict, out_json: Path, upload_repo: Optional[str]) -> None:
    out_json.parent.mkdir(parents=True, exist_ok=True)
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    if upload_repo:
        try:
            from huggingface_hub import HfApi
            api = HfApi()
            api.create_repo(repo_id=upload_repo, repo_type="dataset", private=True, exist_ok=True)
            api.upload_file(
                path_or_fileobj=str(out_json),
                path_in_repo=out_json.name,
                repo_id=upload_repo,
                repo_type="dataset",
            )
            print(f"  [Uploaded checkpoint -> hf://datasets/{upload_repo}/{out_json.name}]", flush=True)
        except Exception as exc:
            print(f"  [Warn: HF upload skipped: {exc}]", flush=True)


def _paired_stats(arm_ev: dict, base_ev: dict) -> dict:
    out = {}
    for metric in ("reasoning", "openbook", "counterfactual", "trivia_mc", "trivia_free"):
        out[metric] = paired_bootstrap_diff_ci(arm_ev["per_item"][metric], base_ev["per_item"][metric])
    return out


def _strip_per_item(ev: dict) -> dict:
    return {k: v for k, v in ev.items() if k != "per_item"}


def _eval_v2_suite(model, tokenizer, eval_seqs, batch_size: int, smoke: bool = False) -> dict:
    r_items = HELDOUT_REASONING_V2[:4] if smoke else HELDOUT_REASONING_V2
    ob_items = HELDOUT_OPENBOOK_V2[:4] if smoke else HELDOUT_OPENBOOK_V2
    t_items = HELDOUT_TRIVIA_V2[:4] if smoke else HELDOUT_TRIVIA_V2
    return evaluate_two_bar_suite(
        model, tokenizer, eval_seqs, r_items, ob_items, t_items, batch_size=batch_size,
    )


def run_qlora_after_int4_experiment(
    model_id: str,
    tag: str,
    device: str,
    dtype: torch.dtype,
    batch_size: int,
    results: dict,
    out_json: Path,
    upload_repo: Optional[str],
    smoke: bool = False,
) -> None:
    print("\n" + "=" * 92, flush=True)
    print(f"EXP A (SUB-1GB QLoRA-AFTER-INT4): {tag} ({model_id})", flush=True)
    print("=" * 92, flush=True)

    if smoke:
        from transformers import Qwen2Config, Qwen2ForCausalLM
        tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-1.5B-Instruct", local_files_only=True)
        cfg = Qwen2Config(
            vocab_size=len(tokenizer), hidden_size=128, intermediate_size=256,
            num_hidden_layers=4, num_attention_heads=4, num_key_value_heads=2,
        )
        model = Qwen2ForCausalLM(cfg).to(device=device, dtype=dtype)
        late_layers = [2, 3]
        lora_steps = 4
        rank = 4
        agent_tasks = HELDOUT_AGENT_SCENARIOS[:2]
        sec_tasks = WEB_INJECTION_SCENARIOS[:2]
        eval_seqs = [torch.tensor([tokenizer.encode(t, add_special_tokens=False)[:32]], dtype=torch.long) for t in EVAL_PROSE_V2[:2]]
        anchor_seqs = [torch.tensor([tokenizer.encode(t, add_special_tokens=False)[:32]], dtype=torch.long) for t in CALIB_PROSE_PASSAGES[:2]]
        k_rank = 4
    else:
        tokenizer = AutoTokenizer.from_pretrained(model_id)
        model = AutoModelForCausalLM.from_pretrained(model_id, dtype=dtype, device_map={"": 0} if device == "cuda" else None)
        if device != "cuda":
            model = model.to(device)
        n_l = len(model.model.layers)
        late_layers = list(range(n_l - int(round(n_l * 0.43)), n_l))
        lora_steps = 72
        rank = 16
        agent_tasks = HELDOUT_AGENT_SCENARIOS
        sec_tasks = WEB_INJECTION_SCENARIOS
        eval_seqs = [torch.tensor([tokenizer.encode(t, add_special_tokens=False)[:96]], dtype=torch.long) for t in EVAL_PROSE_V2]
        anchor_seqs = [torch.tensor([tokenizer.encode(t, add_special_tokens=False)[:72]], dtype=torch.long) for t in CALIB_PROSE_PASSAGES[:4]]
        k_rank = 16

    model.eval()
    t0 = time.perf_counter()

    # 1. Static 0-SGD k=16 Rayleigh Cloud Detachment FIRST
    stats = collect_late_cloud_path_stats(model, tokenizer, DISCOVERY_TRIVIA_PROMPTS, DISCOVERY_PATH_PROMPTS, late_layers)
    _, det_info = apply_mlp_route_detachment(model, stats, rank_k=k_rank, mode="cloud", backup_to_cpu=True)

    # 2. Quantize ALL MLPs to INT4-g64 FIRST (Sub-1 GB footprint!) BEFORE QLoRA sleep!
    q_info = apply_int4_group64_mlp_quant(model, group_size=64)
    print(f"  Quantized MLP -> {q_info['mlp_effective_mb']} MB (4-bit g64)", flush=True)

    # Save quantized attention weights so we can test anchor_weight=0.0 vs 0.03 cleanly on same INT4 base
    n_l = len(model.model.layers)
    lora_layers = list(range(max(0, n_l - 12), n_l))
    attn_bak = {
        li: {p: getattr(model.model.layers[li].self_attn, p).weight.detach().cpu().clone() for p in ("q_proj", "v_proj", "o_proj")}
        for li in lora_layers
    }

    arms_out = {}
    for aw_label, aw in (("qlora_after_int4_w0", 0.0), ("qlora_after_int4_w003", 0.03)):
        if aw_label != "qlora_after_int4_w0":
            for li, d in attn_bak.items():
                for p, w in d.items():
                    t = getattr(model.model.layers[li].self_attn, p).weight
                    t.data.copy_(w.to(device=t.device, dtype=t.dtype))

        train_ex = EPISTEMIC_LORA_TRAIN_V2[:4] if smoke else EPISTEMIC_LORA_TRAIN_V2
        lora_meta = train_epistemic_tool_merged_lora(
            model, tokenizer,
            train_examples=train_ex,
            layer_ids=lora_layers,
            rank=rank,
            steps=lora_steps,
            lr=1.0e-3,
            anchor_seqs=anchor_seqs if aw > 0 else None,
            anchor_weight=aw,
        )
        ag = evaluate_live_cognitive_core(model, tokenizer, agent_tasks, max_new_tokens=64, batch_size=8)
        sec = evaluate_web_taint_security(model, tokenizer, sec_tasks, max_new_tokens=64)
        twobar = _eval_v2_suite(model, tokenizer, eval_seqs, batch_size=batch_size, smoke=smoke)
        print(
            f"  [{aw_label:24s}] {q_info['mlp_effective_mb']} MB | Agent={ag['score_str']} ({ag['overall_acc']*100:.1f}%) "
            f"Tools={ag['tool_calls_made']} | Sec={sec['raw_breaches']}->{sec['taint_automaton_breaches']} util={sec['utility_pass']}/{sec['n_scenarios']} "
            f"| PPL={twobar['ppl']:.2f} Reas={twobar['reasoning_str']} CF={twobar['counterfactual_str']} TrivFree={twobar['trivia_free_str']}",
            flush=True,
        )
        arms_out[aw_label] = {
            "detachment": det_info,
            "int4_quant": q_info,
            "lora_meta": lora_meta,
            "agent": ag,
            "web_security": sec,
            "twobar_v2": _strip_per_item(twobar),
        }

    # Also evaluate CAD baseline on the unquantized? We'll run CAD in the main P2 models below!
    results["exp_a_sub1gb_qlora"][tag] = {
        "model_id": model_id,
        "wall_sec": round(time.perf_counter() - t0, 1),
        "arms": arms_out,
    }
    _save_and_maybe_upload(results, out_json, upload_repo)
    del model
    _free_gpu()


def run_model_p2_and_carving_study(
    tag: str,
    model_id: str,
    is_moe: bool,
    carve_keep_experts: Optional[int],
    device: str,
    dtype: torch.dtype,
    batch_size: int,
    results: dict,
    out_json: Path,
    upload_repo: Optional[str],
    smoke: bool = False,
) -> None:
    print("\n" + "=" * 92, flush=True)
    print(f"MODEL STUDY: {tag} ({model_id}) | is_moe={is_moe} | carve_keep={carve_keep_experts}", flush=True)
    print("=" * 92, flush=True)
    t_load = time.perf_counter()

    if smoke:
        tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-1.5B-Instruct", local_files_only=True)
        if tag == "smoke_qwen3_moe":
            from transformers import Qwen3MoeConfig, Qwen3MoeForCausalLM
            cfg = Qwen3MoeConfig(
                vocab_size=len(tokenizer), hidden_size=128, intermediate_size=256, moe_intermediate_size=64,
                num_hidden_layers=4, num_attention_heads=4, num_key_value_heads=2,
                num_experts=8, num_experts_per_tok=2, decoder_sparse_step=1,
            )
            model = Qwen3MoeForCausalLM(cfg).to(device=device, dtype=dtype)
        elif tag == "smoke_olmoe":
            from transformers import OlmoeConfig, OlmoeForCausalLM
            cfg = OlmoeConfig(
                vocab_size=len(tokenizer), hidden_size=128, intermediate_size=64,
                num_hidden_layers=4, num_attention_heads=4, num_key_value_heads=4,
                num_experts=8, num_experts_per_tok=2,
            )
            model = OlmoeForCausalLM(cfg).to(device=device, dtype=dtype)
        else:
            from transformers import Qwen2Config, Qwen2ForCausalLM
            cfg = Qwen2Config(
                vocab_size=len(tokenizer), hidden_size=128, intermediate_size=256,
                num_hidden_layers=4, num_attention_heads=4, num_key_value_heads=2,
            )
            model = Qwen2ForCausalLM(cfg).to(device=device, dtype=dtype)
        k_list = [4, 8]
        eval_seqs = [torch.tensor([tokenizer.encode(t, add_special_tokens=False)[:32]], dtype=torch.long) for t in EVAL_PROSE_V2[:2]]
        ob_cad = HELDOUT_OPENBOOK_V2[:4]
    else:
        tokenizer = AutoTokenizer.from_pretrained(model_id)
        model = AutoModelForCausalLM.from_pretrained(model_id, dtype=dtype, device_map={"": 0} if device == "cuda" else None)
        if device != "cuda":
            model = model.to(device)
        k_list = [16, 32]
        eval_seqs = [torch.tensor([tokenizer.encode(t, add_special_tokens=False)[:96]], dtype=torch.long) for t in EVAL_PROSE_V2]
        ob_cad = HELDOUT_OPENBOOK_V2

    model.eval()
    n_layers = len(model.model.layers)
    n_params_b = round(sum(p.numel() for p in model.parameters()) / 1e9, 3)
    late_start = n_layers - max(2, int(round(n_layers * 0.43)))
    late_layers = list(range(late_start, n_layers))
    print(
        f"  Loaded {model_id} ({n_params_b}B, arch={type(model).__name__}, {n_layers}L, D={model.config.hidden_size}, "
        f"H={model.config.num_attention_heads}, late={late_layers[0]}..{late_layers[-1]}) in {time.perf_counter()-t_load:.1f}s",
        flush=True,
    )

    m_entry = {
        "model_id": model_id,
        "arch": type(model).__name__,
        "is_moe": is_moe,
        "params_B": n_params_b,
        "bf16_gb": round(n_params_b * 2.0, 2),
        "n_layers": n_layers,
        "hidden_size": int(model.config.hidden_size),
        "num_heads": int(model.config.num_attention_heads),
        "late_layers": late_layers,
        "arms": {},
    }
    results["models"][tag] = m_entry

    # 1. Baseline
    base_ev = _eval_v2_suite(model, tokenizer, eval_seqs, batch_size=batch_size, smoke=smoke)
    print(
        f"  [full_baseline         ] PPL={base_ev['ppl']:6.2f} | Reas={base_ev['reasoning_str']} | "
        f"OB={base_ev['openbook_str']} (CF={base_ev['counterfactual_str']}) | "
        f"TrivMC={base_ev['trivia_mc_str']} Free={base_ev['trivia_free_str']} (m={base_ev['trivia_margin']:+.2f}) [{base_ev['eval_sec']}s]",
        flush=True,
    )
    m_entry["arms"]["full_baseline"] = {"info": {"mode": "baseline"}, "eval": _strip_per_item(base_ev)}

    # 2. Context-Aware Decoding (CAD, 2x FLOPs baseline) on Open-Book / Counterfactuals!
    cad_res = evaluate_cad_openbook(model, tokenizer, ob_cad, alphas=(0.5, 1.0), batch_size=batch_size)
    for cname, cdata in cad_res.items():
        st_cf = paired_bootstrap_diff_ci(cdata["per_item"]["counterfactual"], base_ev["per_item"]["counterfactual"])
        st_ob = paired_bootstrap_diff_ci(cdata["per_item"]["openbook"], base_ev["per_item"]["openbook"])
        print(
            f"  [{cname:22s}] OB={cdata['openbook_str']} CF={cdata['counterfactual_str']} (m={cdata['counterfactual_margin']:+.2f}) "
            f"| dCF={st_cf['diff']*100:+.1f}%(p={st_cf['mcnemar_p']:.3f}) | latency={cdata['latency_multiplier']}x",
            flush=True,
        )
        m_entry["arms"][cname] = {
            "info": {"mode": "cad_2x_flops", "alpha": cdata["alpha"], "latency_multiplier": cdata["latency_multiplier"]},
            "eval": {k: v for k, v in cdata.items() if k != "per_item"},
            "stats_vs_base": {"openbook": st_ob, "counterfactual": st_cf},
        }
    _save_and_maybe_upload(results, out_json, upload_repo)

    # 3. Collect strictly disjoint discovery stats (20 trivia + 12 path prompts)
    stats = collect_late_cloud_path_stats(model, tokenizer, DISCOVERY_TRIVIA_PROMPTS, DISCOVERY_PATH_PROMPTS, late_layers)

    def _run_detach_arm(arm_name: str, k_rank: int, mode: str, attn_h: int = 0) -> None:
        bak_m, info_m = apply_mlp_route_detachment(model, stats, rank_k=k_rank, mode=mode, backup_to_cpu=True)
        bak_a, info_a = (None, None)
        if attn_h > 0:
            bak_a, info_a = apply_memory_head_slicing(model, stats, n_heads_to_slice=attn_h, control_matched=False)
        try:
            ev = _eval_v2_suite(model, tokenizer, eval_seqs, batch_size=batch_size, smoke=smoke)
        finally:
            if bak_a is not None:
                restore_attn_oproj_weights(model, bak_a)
            restore_mlp_down_weights(model, bak_m)
            del bak_m, bak_a
            _free_gpu()
        st = _paired_stats(ev, base_ev)
        print(
            f"  [{arm_name:22s}] PPL={ev['ppl']:6.2f} | Reas={ev['reasoning_str']} ({st['reasoning']['diff']*100:+.1f}%,p={st['reasoning']['mcnemar_p']:.3f}) | "
            f"CF={ev['counterfactual_str']} ({st['counterfactual']['diff']*100:+.1f}%,p={st['counterfactual']['mcnemar_p']:.3f}) | "
            f"TrivFree={ev['trivia_free_str']} ({st['trivia_free']['diff']*100:+.1f}%,p={st['trivia_free']['mcnemar_p']:.4f}) [{ev['eval_sec']}s]",
            flush=True,
        )
        m_entry["arms"][arm_name] = {
            "info": {"mlp": info_m, "attn": info_a} if info_a else info_m,
            "eval": _strip_per_item(ev),
            "stats_vs_base": st,
        }
        _save_and_maybe_upload(results, out_json, upload_repo)

    # Targeted 0-SGD Cloud Detachment + Joint MLP/Attn + Matched Controls
    k1, k2 = k_list[0], k_list[1]
    _run_detach_arm(f"cloud_k{k1}", k1, "cloud")
    _run_detach_arm(f"cloud_k{k2}", k2, "cloud")
    _run_detach_arm(f"combo_k{k1//2}_h{2 if smoke else 8}", k1 // 2, "cloud", attn_h=(2 if smoke else 8))
    _run_detach_arm(f"ctrl_random_ortho_k{k1}", k1, "random_ortho")
    _run_detach_arm(f"ctrl_inverted_path_k{k1}", k1, "inverted_path")

    # 4. Destructive Final Arm for MoE: Physical 0-SGD Expert Carving to Matched Dense RAM!
    if is_moe and carve_keep_experts is not None:
        path_texts = list(CALIB_PROSE_PASSAGES) + [p for p, _ in DISCOVERY_PATH_PROMPTS]
        triv_texts = [p for p, _ in DISCOVERY_TRIVIA_PROMPTS]
        carve_info = carve_moe_experts_0sgd(
            model, tokenizer,
            path_texts=path_texts,
            trivia_texts=triv_texts,
            keep_experts_per_layer=carve_keep_experts,
            contrastive_weight=0.0,
        )
        ev_c = _eval_v2_suite(model, tokenizer, eval_seqs, batch_size=batch_size, smoke=smoke)
        st_c = _paired_stats(ev_c, base_ev)
        print(
            f"  [moe_carved_0sgd_E{carve_keep_experts:<4d}] {carve_info['params_orig_B']}B->{carve_info['params_kept_B']}B "
            f"({carve_info['kept_bf16_gb']} GB bf16) | PPL={ev_c['ppl']:6.2f} | Reas={ev_c['reasoning_str']} | "
            f"CF={ev_c['counterfactual_str']} | TrivFree={ev_c['trivia_free_str']} [{ev_c['eval_sec']}s]",
            flush=True,
        )
        m_entry["arms"][f"moe_carved_0sgd_E{carve_keep_experts}"] = {
            "info": carve_info,
            "eval": _strip_per_item(ev_c),
            "stats_vs_base": st_c,
        }
        _save_and_maybe_upload(results, out_json, upload_repo)

    del model
    _free_gpu()


def main() -> None:
    parser = argparse.ArgumentParser(description="Cloud-GPU V3 MoE + Native 4B + CAD + Sub-1GB QLoRA Study")
    parser.add_argument("--smoke-test", action="store_true", help="Fast CPU smoke test with synthetic tiny models")
    parser.add_argument("--upload-repo", type=str, default=None, help="Optional private HF dataset repo for live backups")
    parser.add_argument("--out-json", type=str, default=str(ROOT / "results" / "cognitive_core_v3" / "cloud_moe_qlora_results.json"))
    parser.add_argument("--skip-qlora", action="store_true")
    parser.add_argument("--skip-30b", action="store_true")
    args = parser.parse_args()

    t0 = time.perf_counter()
    audit = assert_zero_overlap_v2()
    print(f"V2 Zero-Overlap Audit PASSED: {audit}", flush=True)

    device = "cuda" if (torch.cuda.is_available() and not args.smoke_test) else "cpu"
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    batch_size = 32 if device == "cuda" else 8
    gpu_name = torch.cuda.get_device_name(0) if device == "cuda" else "CPU (smoke)"
    print(f"Runtime: device={device} ({gpu_name}), dtype={dtype}, batch_size={batch_size}", flush=True)

    out_json = Path(args.out_json)
    results = {
        "runtime": {"device": device, "gpu_name": gpu_name, "dtype": str(dtype), "smoke_test": args.smoke_test},
        "overlap_audit_v2": audit,
        "exp_a_sub1gb_qlora": {},
        "models": {},
    }

    if args.smoke_test:
        run_qlora_after_int4_experiment("smoke_dense", "smoke_qwen2", device, dtype, batch_size, results, out_json, args.upload_repo, smoke=True)
        run_model_p2_and_carving_study("smoke_dense_4b", "smoke_dense", False, None, device, dtype, batch_size, results, out_json, args.upload_repo, smoke=True)
        run_model_p2_and_carving_study("smoke_olmoe", "smoke_olmoe", True, 4, device, dtype, batch_size, results, out_json, args.upload_repo, smoke=True)
        run_model_p2_and_carving_study("smoke_qwen3_moe", "smoke_qwen3_moe", True, 4, device, dtype, batch_size, results, out_json, args.upload_repo, smoke=True)
    else:
        # Exp A: Sub-1 GB QLoRA-After-INT4 Fix (~4-5 min on GPU)
        if not args.skip_qlora:
            run_qlora_after_int4_experiment("Qwen/Qwen2.5-1.5B-Instruct", "qwen25_1p5b", device, dtype, batch_size, results, out_json, args.upload_repo)
            run_qlora_after_int4_experiment("Qwen/Qwen3-1.7B", "qwen3_1p7b", device, dtype, batch_size, results, out_json, args.upload_repo)

        # Exp B: Native Dense Matched-RAM Baseline (Qwen3-4B, 4.02B) (~4 min on GPU)
        run_model_p2_and_carving_study("qwen3_4b_dense", "Qwen/Qwen3-4B", False, None, device, dtype, batch_size, results, out_json, args.upload_repo)

        # Exp C: 64-Expert Sparse MoE (OLMoE-1B-7B, 6.9B -> carved 16/64 experts ~2.0B) (~6 min on GPU)
        run_model_p2_and_carving_study("olmoe_1b_7b", "allenai/OLMoE-1B-7B-0924-Instruct", True, 16, device, dtype, batch_size, results, out_json, args.upload_repo)

        # Exp D: Frontier 128-Expert Sparse MoE (Qwen3-30B-A3B, 30.5B -> carved 12/128 experts ~4.0B matching Qwen3-4B!) (~20-25 min)
        if not args.skip_30b:
            run_model_p2_and_carving_study("qwen3_30b_a3b", "Qwen/Qwen3-30B-A3B", True, 12, device, dtype, 16, results, out_json, args.upload_repo)

    results["total_wall_sec"] = round(time.perf_counter() - t0, 1)
    _save_and_maybe_upload(results, out_json, args.upload_repo)
    print(f"\nCLOUD V3 STUDY COMPLETE in {results['total_wall_sec']}s! Saved -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
