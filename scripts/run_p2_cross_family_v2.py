"""Step 3: Cross-Family Pillar 2 Replication on 3 Distinct Architectures (152-Item V2 Suite).

Tests Zero-SGD Path-Protected Cloud Route Detachment & Late-Layer Memory-Head Slicing
with exact matched controls (`random_ortho`, `inverted_path`, `matched_noncloud_heads`)
and 95% paired bootstrap CIs + exact McNemar p-values across THREE model families:
  1. `Qwen/Qwen2.5-1.5B-Instruct`      (Qwen2ForCausalLM, 1.54B, 28L)
  2. `Qwen/Qwen3-1.7B`                 (Qwen3ForCausalLM, 2.03B, 28L — stronger modern reasoning)
  3. `HuggingFaceTB/SmolLM2-1.7B-Instruct` (LlamaForCausalLM, 1.71B, 24L — independent architecture)

Saves incrementally after every model & arm to `results/cognitive_core_v2/cross_family_p2_results.json`.
"""

from __future__ import annotations

import gc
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
    DISCOVERY_PATH_PROMPTS,
    DISCOVERY_TRIVIA_PROMPTS,
)
from cognitive_core.benchmarks_v2 import (
    EVAL_PROSE_V2,
    HELDOUT_OPENBOOK_V2,
    HELDOUT_REASONING_V2,
    HELDOUT_TRIVIA_V2,
    assert_zero_overlap_v2,
    paired_bootstrap_diff_ci,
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
OUT_JSON = OUT_DIR / "cross_family_p2_results.json"

MODELS = [
    ("qwen25_1p5b", "Qwen/Qwen2.5-1.5B-Instruct"),
    ("qwen3_1p7b", "Qwen/Qwen3-1.7B"),
    ("smollm2_1p7b", "HuggingFaceTB/SmolLM2-1.7B-Instruct"),
]


def _encode_natural(tokenizer, passages: list[str], max_len: int = 96) -> list[torch.Tensor]:
    return [torch.tensor([tokenizer.encode(t, add_special_tokens=False)[:max_len]], dtype=torch.long) for t in passages]


def _compute_stats_vs_base(arm_ev: dict, base_ev: dict) -> dict:
    a_pi = arm_ev["per_item"]
    b_pi = base_ev["per_item"]
    return {
        k: paired_bootstrap_diff_ci(a_pi[k], b_pi[k], n_boot=4000, seed=0)
        for k in ("reasoning", "openbook", "counterfactual", "trivia_mc", "trivia_free")
    }


def _strip_per_item_for_summary(ev: dict) -> dict:
    return {k: v for k, v in ev.items() if k != "per_item"}


def run_one_model(short_name: str, model_id: str, results: dict) -> None:
    print("\n" + "=" * 92, flush=True)
    print(f"CROSS-FAMILY PILLAR 2 (152-ITEM V2): {short_name} ({model_id})", flush=True)
    print("=" * 92, flush=True)

    t0 = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(model_id, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(model_id, local_files_only=True, dtype=torch.float32)
    model.eval()
    n_layers = len(model.model.layers)
    D = int(model.config.hidden_size)
    n_heads = int(model.config.num_attention_heads)
    # Target the late ~45% of layers uniformly across architectures (L16..27 for 28L, L13..23 for 24L)
    start_l = n_layers - max(11, int(round(n_layers * 0.43)))
    late_layers = list(range(start_l, n_layers))
    n_params_b = round(sum(p.numel() for p in model.parameters()) / 1e9, 3)
    print(f"  Loaded {model_id} ({n_params_b}B, {n_layers}L, D={D}, H={n_heads}, late={late_layers[0]}..{late_layers[-1]}) in {time.perf_counter()-t0:.1f}s", flush=True)

    eval_seqs = _encode_natural(tokenizer, EVAL_PROSE_V2, max_len=96)
    cp_stats = collect_late_cloud_path_stats(
        model, tokenizer, DISCOVERY_TRIVIA_PROMPTS, DISCOVERY_PATH_PROMPTS, target_layers=late_layers,
    )

    m_res = results["models"].setdefault(short_name, {
        "model_id": model_id,
        "arch": model.__class__.__name__,
        "params_B": n_params_b,
        "n_layers": n_layers,
        "hidden_size": D,
        "num_heads": n_heads,
        "late_layers": late_layers,
        "arms": {},
    })

    def _eval_and_log(tag: str, meta_info: dict, base_raw: dict | None = None) -> dict:
        ev = evaluate_two_bar_suite(
            model, tokenizer, eval_seqs,
            HELDOUT_REASONING_V2, HELDOUT_OPENBOOK_V2, HELDOUT_TRIVIA_V2,
            batch_size=24,
        )
        entry = {"info": meta_info, "eval": _strip_per_item_for_summary(ev)}
        if base_raw is not None:
            st = _compute_stats_vs_base(ev, base_raw)
            entry["stats_vs_base"] = st
            r_p = st["reasoning"]["mcnemar_p"]
            t_p = st["trivia_free"]["mcnemar_p"]
            cf_p = st["counterfactual"]["mcnemar_p"]
            stat_s = f"| dReas={st['reasoning']['diff']*100:+.1f}%(p={r_p:.3f}) dCF={st['counterfactual']['diff']*100:+.1f}%(p={cf_p:.3f}) dTriv={st['trivia_free']['diff']*100:+.1f}%(p={t_p:.4f})"
        else:
            stat_s = ""
        print(
            f"  [{tag:24s}] PPL={ev['ppl']:6.2f} | Reas={ev['reasoning_str']:5s} ({ev['reasoning_acc']*100:4.1f}%) "
            f"| OB={ev['openbook_str']:5s} (CF={ev['counterfactual_str']:5s}) "
            f"| TrivMC={ev['trivia_mc_str']:5s} Free={ev['trivia_free_str']:5s} (m={ev['trivia_margin']:+.2f}) "
            f"{stat_s} [{ev['eval_sec']:.1f}s]",
            flush=True,
        )
        m_res["arms"][tag] = entry
        with open(OUT_JSON, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2)
        return ev

    # 1. Baseline
    base_raw = _eval_and_log("full_baseline", {"mode": "baseline"})

    # 2. MLP Cloud Route Detachment (k=16, k=32) + Matched Controls (random_ortho_k16, inverted_path_k16)
    for tag, mode, rk in [
        ("mlp_cloud_k16", "cloud", 16),
        ("mlp_cloud_k32", "cloud", 32),
        ("ctrl_random_ortho_k16", "random_ortho", 16),
        ("ctrl_inverted_path_k16", "inverted_path", 16),
    ]:
        bk, info = apply_mlp_route_detachment(model, cp_stats, rank_k=rk, mode=mode, reg_frac=0.05, seed=42)
        _eval_and_log(tag, info, base_raw=base_raw)
        restore_mlp_down_weights(model, bk)

    # 3. Late Attention Trivia Memory-Head Slicing (12 heads vs 12 same-layer non-cloud matched heads)
    for tag, nh, is_ctrl in [
        ("attn_cloud_h12", 12, False),
        ("ctrl_attn_matched_h12", 12, True),
    ]:
        bk_a, info_a = apply_memory_head_slicing(model, cp_stats, n_heads_to_slice=nh, control_matched=is_ctrl)
        _eval_and_log(tag, info_a, base_raw=base_raw)
        restore_attn_oproj_weights(model, bk_a)

    # 4. Joint Surgical Pareto Arm: tiny k=8 MLP Cloud + 8 Attention Memory-Bank heads!
    bk_m, info_m = apply_mlp_route_detachment(model, cp_stats, rank_k=8, mode="cloud", reg_frac=0.05, seed=42)
    bk_h, info_h = apply_memory_head_slicing(model, cp_stats, n_heads_to_slice=8, control_matched=False)
    _eval_and_log("combo_mlp_k8_attn_h8", {"mlp": info_m, "attn": info_h}, base_raw=base_raw)
    restore_attn_oproj_weights(model, bk_h)
    restore_mlp_down_weights(model, bk_m)

    del model, tokenizer
    gc.collect()


def main() -> None:
    torch.set_num_threads(6)
    t_all = time.perf_counter()
    ov = assert_zero_overlap_v2()
    print(f"V2 Zero-Overlap Audit PASSED: {ov}", flush=True)

    if OUT_JSON.exists():
        results = json.load(open(OUT_JSON, encoding="utf-8"))
    else:
        results = {"overlap_audit_v2": ov, "models": {}}

    for short_name, model_id in MODELS:
        run_one_model(short_name, model_id, results)

    results["total_wall_sec"] = round(time.perf_counter() - t_all, 1)
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\nALL 3 MODEL FAMILIES COMPLETE in {results['total_wall_sec']}s! Saved -> {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
