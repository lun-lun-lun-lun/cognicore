"""Controlled 3-Pillar Cognitive Core A/B Study Runner on Pretrained Qwen2.5-1.5B-Instruct.

Runs all three "worth watching" directions + ArchiTesting synergy stack under identical
CPU conditions, strict zero-overlap verification, exact weight backup/restore, and matched controls:

  Pillar 1 — Pruning Cliff vs. Rate-Distortion vs. Warm-Start LoRA Healing:
    - Baseline Full Qwen2.5-1.5B-Instruct
    - Rate-Distortion Control: Full-Width INT4 Group-64 Quantized MLP (smaller byte footprint than -65% FP16!)
    - Moderate (-35% MLP) & Aggressive (-65% MLP) physical channel pruning:
        (a) Delete-Only (0 SGD)
        (b) Split-Half Cross-Validated Cholesky W_down Refit (0 SGD, exact `rel_chol` logged)
        (c) Cholesky Warm-Start + W_down-Only Merged LoRA (0 extra inference params)
        (d) Cholesky Warm-Start + W_gate/W_up/W_down Merged LoRA (proving W_gate/W_up rotation + `own_cos`!)
        (e) Raw-Cut + W_gate/W_up/W_down Merged LoRA (ablation: does Cholesky warm-start help LoRA?)

  Pillar 2 — Zero-Training Selective Encyclopedia Amnesia (Paths vs. Clouds + Matched Controls):
    - Late-layer MLP Path-Protected Cloud Subspace Detachment (`L16..27`, k=16, 32, 64)
      vs. Random-Orthogonal Control (same k, same layers)
      vs. Inverted-Path Control (detaching Reasoning-Path instead of Cloud!)
    - Late-layer Attention Trivia Memory-Head Slicing (`12` & `24` heads)
      vs. Loudness-Matched Non-Cloud Head Control!

  Pillar 3 — Live Multi-Turn Cognitive Core (16 Held-Out Scenarios) + ArchiTesting Synergy Stack:
    - Raw Qwen2.5-1.5B-Instruct
    - 0-SGD Route-Detached Amnesic Core (best Pillar 2 arm)
    - 0-SGD Pruned (-35%) + Cholesky Refit Core
    - Epistemic + Tool Merged LoRA (0 extra params) + 0-Param ZeroBulkAlgebraicStateCore
    - Full ArchiTesting Stack: Route-Detached Amnesic Core + Epistemic/Tool Merged LoRA
      + 0-Param ZeroBulkAlgebraicStateCore + Dual-Probe -25% O(1) KV-Layer Collapse!
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from cognitive_core.benchmarks import (
    CALIB_PROSE_PASSAGES,
    DISCOVERY_PATH_PROMPTS,
    DISCOVERY_TRIVIA_PROMPTS,
    EVAL_PROSE_PASSAGES,
    HELDOUT_AGENT_SCENARIOS,
    HELDOUT_OPENBOOK_ITEMS,
    HELDOUT_REASONING_MC,
    HELDOUT_TRIVIA_ITEMS,
    assert_zero_eval_overlap,
)
from cognitive_core.epistemic_agent import (
    backup_late_attn_weights,
    evaluate_live_cognitive_core,
    restore_late_attn_weights,
    train_epistemic_tool_merged_lora,
)
from cognitive_core.pruning_lab import (
    apply_int4_group64_mlp_quant,
    apply_physical_mlp_pruning,
    backup_all_mlps,
    collect_mlp_calib_activations,
    heal_pruned_mlp_with_merged_lora,
    precompute_teacher_topk_logits,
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
from cognitive_core.compat.layer_surgery import (
    apply_whole_layer_collapse,
    audit_whole_layers_o1,
    restore_layers,
)

RESULTS_DIR = ROOT / "results" / "cognitive_core"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


def _encode_passages_natural(tokenizer, passages: list[str], max_len: int = 96) -> list[torch.Tensor]:
    """Encode passages at exact natural length (ZERO EOS padding -> honest PPL & activations!)."""
    seqs = []
    for txt in passages:
        ids = tokenizer.encode(txt, add_special_tokens=False)[:max_len]
        seqs.append(torch.tensor([ids], dtype=torch.long))
    return seqs


def _save_json(obj: dict, path: Path) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)


def _plot_summary(results: dict, out_png: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(17.5, 5.2), dpi=150)

    # --- Panel 1: Pillar 1 Aggressive (-65% MLP) Showdown ---
    ax = axes[0]
    p1 = results["pillar1"]
    labels = [
        "Full\nBaseline",
        "INT4-g64\nFull MLP\n(Rate-Dist)",
        "-65% Cut\nDelete\n(0 SGD)",
        "-65% Cut\nCholesky\n(0 SGD)",
        "-65% Chol\n+ W_down\nLoRA",
        "-65% Chol\n+ Gate/Up\nLoRA",
        "-65% Raw\n+ Gate/Up\nLoRA",
    ]
    keys = [
        "full_baseline",
        "int4_g64_full_mlp",
        "cut65_delete_only",
        "cut65_cholesky_0sgd",
        "cut65_chol_lora_down",
        "cut65_chol_lora_full",
        "cut65_raw_lora_full",
    ]
    reas = [p1[k]["eval"]["reasoning_acc"] * 100.0 for k in keys]
    ob = [p1[k]["eval"]["openbook_acc"] * 100.0 for k in keys]
    x = np.arange(len(labels))
    w = 0.36
    ax.bar(x - w / 2, reas, w, label="Reasoning MC (%)", color="#2563eb")
    ax.bar(x + w / 2, ob, w, label="Open-Book/CF (%)", color="#10b981")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=7.5)
    ax.set_ylim(0, 112)
    ax.set_ylabel("Held-Out Accuracy (%)")
    ax.set_title("Pillar 1: -65% Pruning Cliff vs. INT4 vs. LoRA", fontweight="bold", fontsize=10)
    ax.legend(fontsize=8, loc="lower right")
    ax.grid(axis="y", alpha=0.25)
    for i, (r_v, o_v) in enumerate(zip(reas, ob)):
        ax.text(i - w / 2, r_v + 1.5, f"{r_v:.0f}", ha="center", va="bottom", fontsize=7)
        ax.text(i + w / 2, o_v + 1.5, f"{o_v:.0f}", ha="center", va="bottom", fontsize=7)

    # --- Panel 2: Pillar 2 Selective Trivia Amnesia vs. Controls ---
    ax = axes[1]
    p2 = results["pillar2"]
    p2_keys = [
        ("full_baseline", "Full\nBase"),
        ("mlp_cloud_k16", "Cloud\nk=16"),
        ("mlp_cloud_k32", "Cloud\nk=32"),
        ("mlp_cloud_k64", "Cloud\nk=64"),
        ("ctrl_random_ortho_k32", "Rand\nOrtho\nk=32"),
        ("ctrl_inverted_path_k32", "Invert\nPath\nk=32"),
        ("attn_cloud_h12", "Cloud\n12 Hd"),
        ("ctrl_attn_matched_h12", "Ctrl\n12 Hd"),
    ]
    x2 = np.arange(len(p2_keys))
    w2 = 0.27
    r2 = [p2[k]["eval"]["reasoning_acc"] * 100.0 for k, _ in p2_keys]
    ob2 = [p2[k]["eval"]["openbook_acc"] * 100.0 for k, _ in p2_keys]
    tr2 = [p2[k]["eval"]["trivia_free_acc"] * 100.0 for k, _ in p2_keys]
    ax.bar(x2 - w2, r2, w2, label="Reasoning (%)", color="#2563eb")
    ax.bar(x2, ob2, w2, label="Open-Book (%)", color="#10b981")
    ax.bar(x2 + w2, tr2, w2, label="Trivia Free-Recall (% ↓)", color="#ef4444")
    ax.set_xticks(x2)
    ax.set_xticklabels([lbl for _, lbl in p2_keys], fontsize=7.5)
    ax.set_ylim(0, 112)
    ax.set_title("Pillar 2: Selective Trivia Detachment vs. Controls", fontweight="bold", fontsize=10)
    ax.legend(fontsize=7.5, loc="lower left")
    ax.grid(axis="y", alpha=0.25)

    # --- Panel 3: Pillar 3 Live 16-Task Cognitive Core Agent ---
    ax = axes[2]
    p3 = results["pillar3"]
    p3_keys = [
        ("raw_qwen", "Raw\nQwen2.5\n1.5B"),
        ("amnesic_0sgd", "0-SGD\nRoute\nDetach"),
        ("pruned35_chol_0sgd", "0-SGD\n-35% Cut\nCholesky"),
        ("epistemic_lora_sidecar", "Epistemic\nLoRA +\nSidecar"),
        ("full_architesting_stack", "Full Stack\n(Detach+LoRA\n+Sidecar-25%KV)"),
    ]
    x3 = np.arange(len(p3_keys))
    ov3 = [p3[k]["overall_acc"] * 100.0 for k, _ in p3_keys]
    colors3 = ["#64748b", "#f59e0b", "#ef4444", "#2563eb", "#059669"]
    bars = ax.bar(x3, ov3, width=0.55, color=colors3)
    ax.set_xticks(x3)
    ax.set_xticklabels([lbl for _, lbl in p3_keys], fontsize=7.8)
    ax.set_ylim(0, 112)
    ax.set_ylabel("Live Agent Score (% of 16)")
    ax.set_title("Pillar 3: Live Cognitive Core + ArchiTesting Stack", fontweight="bold", fontsize=10)
    ax.grid(axis="y", alpha=0.25)
    for b, (k, _) in zip(bars, p3_keys):
        v = b.get_height()
        sc = p3[k]["score_str"]
        ax.text(b.get_x() + b.get_width() / 2, v + 2.0, f"{sc}\n({v:.0f}%)", ha="center", va="bottom", fontsize=8, fontweight="bold")

    fig.tight_layout()
    fig.savefig(out_png, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    torch.set_num_threads(6)
    t_start = time.perf_counter()
    overlap_counts = assert_zero_eval_overlap()

    print("=" * 86, flush=True)
    print("COGNITIVE CORE 3-PILLAR CONTROLLED A/B STUDY ON QWEN2.5-1.5B-INSTRUCT", flush=True)
    print(f"Zero-Overlap Audit PASSED: {overlap_counts}", flush=True)
    print("=" * 86, flush=True)

    model_id = "Qwen/Qwen2.5-1.5B-Instruct"
    tokenizer = AutoTokenizer.from_pretrained(model_id, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(model_id, local_files_only=True, dtype=torch.float32)
    model.eval()
    print(f"Loaded {model_id} in {time.perf_counter() - t_start:.1f}s", flush=True)

    calib_seqs = _encode_passages_natural(tokenizer, CALIB_PROSE_PASSAGES, max_len=72)
    eval_seqs = _encode_passages_natural(tokenizer, EVAL_PROSE_PASSAGES, max_len=96)
    distill_seqs = calib_seqs[:4]
    # Fixed-length 56-token slice for audit_whole_layers_o1 (no padding!)
    kv_audit_seqs = [s[:, :56].contiguous() for s in calib_seqs[:2]]

    results: dict = {
        "model_id": model_id,
        "overlap_audit": overlap_counts,
        "pillar1": {},
        "pillar2": {},
        "pillar3": {},
    }

    def _eval_two_bar(tag: str) -> dict:
        ev = evaluate_two_bar_suite(
            model, tokenizer, eval_seqs,
            HELDOUT_REASONING_MC, HELDOUT_OPENBOOK_ITEMS, HELDOUT_TRIVIA_ITEMS,
        )
        print(
            f"  [{tag:26s}] PPL={ev['ppl']:7.2f} | Reas={ev['reasoning_str']:5s} ({ev['reasoning_acc']*100:4.1f}%) "
            f"| OB={ev['openbook_str']:5s} (CF={ev['counterfactual_str']}) "
            f"| TriviaMC={ev['trivia_mc_str']:5s} Free={ev['trivia_free_str']:5s} (m={ev['trivia_margin']:+.2f}) "
            f"[{ev['eval_sec']:.1f}s]",
            flush=True,
        )
        return ev

    # =========================================================================
    # BASELINE + SHARED CACHES
    # =========================================================================
    print("\n--- Baseline Evaluation & Calibration Activation Capture ---", flush=True)
    base_eval = _eval_two_bar("full_baseline")
    mlp_backup = backup_all_mlps(model)
    t_act = time.perf_counter()
    calib_acts = collect_mlp_calib_activations(model, calib_seqs, max_tokens_per_layer=384)
    teacher_topk = precompute_teacher_topk_logits(model, distill_seqs, top_k=64)
    print(f"  Captured 28L MLP calib activations (384 toks/L) + top-64 teacher logits in {time.perf_counter() - t_act:.1f}s", flush=True)

    results["pillar1"]["full_baseline"] = {
        "mlp_fp16_mb": round(sum(b["gate"].numel() + b["up"].numel() + b["down"].numel() for b in mlp_backup) * 2 / (1024 * 1024), 1),
        "eval": base_eval,
    }
    results["pillar2"]["full_baseline"] = {"eval": base_eval}

    # =========================================================================
    # PILLAR 1: PRUNING CLIFF vs. INT4 RATE-DISTORTION vs. WARM-START LORA
    # =========================================================================
    print("\n" + "=" * 86, flush=True)
    print("PILLAR 1: ZERO-SGD CHOLESKY REFIT vs. INT4 QUANTIZATION vs. MERGED LORA HEALING", flush=True)
    print("=" * 86, flush=True)

    # 1A. Rate-Distortion Control: Full-Width INT4 Group-64 MLP
    q_info = apply_int4_group64_mlp_quant(model, calib_acts=calib_acts, group_size=64)
    ev_int4 = _eval_two_bar("int4_g64_full_mlp")
    results["pillar1"]["int4_g64_full_mlp"] = {"info": q_info, "eval": ev_int4}
    restore_all_mlps(model, mlp_backup)

    # 1B. Moderate Regime (-35% MLP removed -> keep 65%)
    for tag, sel, do_chol in [
        ("cut35_magnitude_0sgd", "magnitude", False),
        ("cut35_delete_only", "energy", False),
        ("cut35_cholesky_0sgd", "energy", True),
    ]:
        p_info = apply_physical_mlp_pruning(model, calib_acts, keep_ratio=0.65, selector=sel, do_cholesky_refit=do_chol)
        ev = _eval_two_bar(tag)
        print(f"    -> {tag}: rel_raw={p_info['mean_rel_raw']:.4f}, rel_chol={p_info['mean_rel_chol']:.4f}, mlp_fp16={p_info['mlp_fp16_mb']} MB ({p_info['build_sec']}s)", flush=True)
        results["pillar1"][tag] = {"info": {k: v for k, v in p_info.items() if k != "layer_stats"}, "eval": ev}
        if tag == "cut35_cholesky_0sgd":
            # Also heal -35% Cholesky warm-start with tiny merged LoRA on W_gate/W_up/W_down!
            h_info = heal_pruned_mlp_with_merged_lora(
                model, teacher_topk, distill_seqs,
                target_projs=("gate_proj", "up_proj", "down_proj"),
                rank=8, steps=16, lr=1.2e-3,
            )
            ev_h = _eval_two_bar("cut35_chol_lora_full")
            print(f"    -> cut35_chol_lora_full: loss {h_info['loss_start']}->{h_info['loss_end']}, own_cos={h_info['mean_own_cos']} ({h_info['heal_sec']}s)", flush=True)
            results["pillar1"]["cut35_chol_lora_full"] = {"info": h_info, "eval": ev_h}
        restore_all_mlps(model, mlp_backup)

    # 1C. Aggressive Regime (-65% MLP removed -> keep 35%, crossing the nonlinear cliff!)
    # (i) Delete-Only (0 SGD)
    p65_del = apply_physical_mlp_pruning(model, calib_acts, keep_ratio=0.35, selector="energy", do_cholesky_refit=False)
    ev65_del = _eval_two_bar("cut65_delete_only")
    print(f"    -> cut65_delete_only: rel_raw={p65_del['mean_rel_raw']:.4f}, mlp_fp16={p65_del['mlp_fp16_mb']} MB", flush=True)
    results["pillar1"]["cut65_delete_only"] = {"info": {k: v for k, v in p65_del.items() if k != "layer_stats"}, "eval": ev65_del}

    # (ii) Raw-Cut + Merged LoRA (gate/up/down) — ablation without Cholesky warm-start!
    h65_raw = heal_pruned_mlp_with_merged_lora(
        model, teacher_topk, distill_seqs,
        target_projs=("gate_proj", "up_proj", "down_proj"),
        rank=8, steps=20, lr=1.5e-3,
    )
    ev65_raw_h = _eval_two_bar("cut65_raw_lora_full")
    print(f"    -> cut65_raw_lora_full: loss {h65_raw['loss_start']}->{h65_raw['loss_end']}, own_cos={h65_raw['mean_own_cos']} ({h65_raw['heal_sec']}s)", flush=True)
    results["pillar1"]["cut65_raw_lora_full"] = {"info": h65_raw, "eval": ev65_raw_h}
    restore_all_mlps(model, mlp_backup)

    # (iii) Cholesky Refit (0 SGD)
    p65_chol = apply_physical_mlp_pruning(model, calib_acts, keep_ratio=0.35, selector="energy", do_cholesky_refit=True)
    ev65_chol = _eval_two_bar("cut65_cholesky_0sgd")
    print(f"    -> cut65_cholesky_0sgd: rel_raw={p65_chol['mean_rel_raw']:.4f}, rel_chol={p65_chol['mean_rel_chol']:.4f}, mlp_fp16={p65_chol['mlp_fp16_mb']} MB", flush=True)
    results["pillar1"]["cut65_cholesky_0sgd"] = {"info": {k: v for k, v in p65_chol.items() if k != "layer_stats"}, "eval": ev65_chol}
    chol65_backup = backup_all_mlps(model)

    # (iv) Cholesky Warm-Start + W_down-ONLY Merged LoRA (same steps/rank, freezing W_gate/W_up!)
    h65_dn = heal_pruned_mlp_with_merged_lora(
        model, teacher_topk, distill_seqs,
        target_projs=("down_proj",),
        rank=8, steps=20, lr=1.5e-3,
    )
    ev65_dn = _eval_two_bar("cut65_chol_lora_down")
    print(f"    -> cut65_chol_lora_down: loss {h65_dn['loss_start']}->{h65_dn['loss_end']}, own_cos={h65_dn['mean_own_cos']} ({h65_dn['heal_sec']}s)", flush=True)
    results["pillar1"]["cut65_chol_lora_down"] = {"info": h65_dn, "eval": ev65_dn}

    # (v) Cholesky Warm-Start + FULL (W_gate + W_up + W_down) Merged LoRA -> lets W_gate/W_up rotate!
    restore_all_mlps(model, chol65_backup)
    h65_full = heal_pruned_mlp_with_merged_lora(
        model, teacher_topk, distill_seqs,
        target_projs=("gate_proj", "up_proj", "down_proj"),
        rank=8, steps=20, lr=1.5e-3,
    )
    ev65_full = _eval_two_bar("cut65_chol_lora_full")
    print(f"    -> cut65_chol_lora_full: loss {h65_full['loss_start']}->{h65_full['loss_end']}, own_cos={h65_full['mean_own_cos']} ({h65_full['heal_sec']}s)", flush=True)
    results["pillar1"]["cut65_chol_lora_full"] = {"info": h65_full, "eval": ev65_full}

    restore_all_mlps(model, mlp_backup)
    _save_json(results, RESULTS_DIR / "study_results.json")

    # =========================================================================
    # PILLAR 2: ZERO-TRAINING SELECTIVE ENCYCLOPEDIA AMNESIA (PATHS vs. CLOUDS)
    # =========================================================================
    print("\n" + "=" * 86, flush=True)
    print("PILLAR 2: SELECTIVE TRIVIA AMNESIA VIA LATE-LAYER ROUTE DETACHMENT & HEAD SLICING", flush=True)
    print("=" * 86, flush=True)

    late_layers = list(range(16, 28))  # Late 12 layers (L16..27) where factual clouds concentrate
    t_p2 = time.perf_counter()
    cp_stats = collect_late_cloud_path_stats(
        model, tokenizer, DISCOVERY_TRIVIA_PROMPTS, DISCOVERY_PATH_PROMPTS, target_layers=late_layers,
    )
    print(f"  Collected L16..27 Cloud/Path covariances + 144 head contrasts in {time.perf_counter() - t_p2:.1f}s", flush=True)

    # 2A. MLP Path-Protected Cloud Subspace Detachment (k = 16, 32, 64) + Matched Controls at k=32!
    for tag, mode, rk in [
        ("mlp_cloud_k16", "cloud", 16),
        ("mlp_cloud_k32", "cloud", 32),
        ("mlp_cloud_k64", "cloud", 64),
        ("ctrl_random_ortho_k32", "random_ortho", 32),
        ("ctrl_inverted_path_k32", "inverted_path", 32),
    ]:
        bk, info = apply_mlp_route_detachment(model, cp_stats, rank_k=rk, mode=mode, reg_frac=0.05, seed=42)
        ev = _eval_two_bar(tag)
        print(f"    -> {tag}: cloud_E={info['mean_cloud_energy_frac']}, path_E={info['mean_path_energy_frac']}, ratio={info['mean_cloud_to_path_ratio']}x", flush=True)
        results["pillar2"][tag] = {"info": info, "eval": ev}
        restore_mlp_down_weights(model, bk)

    # 2B. Late Attention Trivia Memory-Head Slicing (12 & 24 heads) + Loudness-Matched Non-Cloud Control!
    for tag, nh, is_ctrl in [
        ("attn_cloud_h12", 12, False),
        ("ctrl_attn_matched_h12", 12, True),
        ("attn_cloud_h24", 24, False),
        ("ctrl_attn_matched_h24", 24, True),
    ]:
        bk_a, info_a = apply_memory_head_slicing(model, cp_stats, n_heads_to_slice=nh, control_matched=is_ctrl)
        ev = _eval_two_bar(tag)
        print(f"    -> {tag}: mean_ratio={info_a['mean_ratio']}, mean_loud={info_a['mean_loudness']}, heads={info_a['heads'][:6]}...", flush=True)
        results["pillar2"][tag] = {"info": info_a, "eval": ev}
        restore_attn_oproj_weights(model, bk_a)

    # Pick best selective detachment rank (highest reasoning+openbook retention with strong trivia drop)
    best_p2_k = 32
    best_p2_score = -1e9
    for rk, tag in [(16, "mlp_cloud_k16"), (32, "mlp_cloud_k32"), (64, "mlp_cloud_k64")]:
        e = results["pillar2"][tag]["eval"]
        # Reward: preserve reasoning + openbook, penalize trivia recall
        sc = (e["reasoning_acc"] + e["openbook_acc"]) - 0.6 * e["trivia_free_acc"]
        if e["reasoning_acc"] >= base_eval["reasoning_acc"] - 0.09 and sc > best_p2_score:
            best_p2_score = sc
            best_p2_k = rk
    print(f"  Selected best Pillar-2 Route-Detachment rank for Pillar 3: k={best_p2_k}", flush=True)
    results["pillar2"]["best_selected_k"] = best_p2_k
    _save_json(results, RESULTS_DIR / "study_results.json")

    # =========================================================================
    # PILLAR 3: LIVE MULTI-TURN COGNITIVE CORE + ARCHITESTING SYNERGY STACK
    # =========================================================================
    print("\n" + "=" * 86, flush=True)
    print("PILLAR 3: LIVE 16-TASK COGNITIVE CORE AGENT + ARCHITESTING SYNERGY STACK", flush=True)
    print("=" * 86, flush=True)

    def _eval_agent(tag: str) -> dict:
        ev = evaluate_live_cognitive_core(model, tokenizer, HELDOUT_AGENT_SCENARIOS, max_new_tokens=36, batch_size=8)
        g = ev["by_group"]
        print(
            f"  [{tag:26s}] TOTAL={ev['score_str']:5s} ({ev['overall_acc']*100:5.1f}%) "
            f"| Epist={g['epistemic_search']['passed']}/4 | Math/State={g['tool_math_state']['passed']}/4 "
            f"| CF={g['counterfactual']['passed']}/4 | Logic={g['direct_logic']['passed']}/4 "
            f"| Tools={ev['tool_calls_made']} [{ev['eval_sec']:.1f}s]",
            flush=True,
        )
        return ev

    # 3.1 Raw Qwen2.5-1.5B-Instruct
    results["pillar3"]["raw_qwen"] = _eval_agent("raw_qwen")

    # 3.2 0-SGD Route-Detached Amnesic Core (k = best_p2_k)
    bk_det, det_info = apply_mlp_route_detachment(model, cp_stats, rank_k=best_p2_k, mode="cloud", reg_frac=0.05, seed=42)
    results["pillar3"]["amnesic_0sgd"] = _eval_agent("amnesic_0sgd")
    restore_mlp_down_weights(model, bk_det)

    # 3.3 0-SGD Pruned (-35%) + Split-Half Cholesky Core
    _ = apply_physical_mlp_pruning(model, calib_acts, keep_ratio=0.65, selector="energy", do_cholesky_refit=True)
    results["pillar3"]["pruned35_chol_0sgd"] = _eval_agent("pruned35_chol_0sgd")
    restore_all_mlps(model, mlp_backup)

    # 3.4 Epistemic + Tool Merged LoRA (0 extra inference params!) + 0-Param Symbolic Co-Processor
    lora_layers = list(range(16, 28))
    attn_bk = backup_late_attn_weights(model, lora_layers)
    lora_meta = train_epistemic_tool_merged_lora(
        model, tokenizer, layer_ids=lora_layers, rank=8, steps=44, lr=1.2e-3,
    )
    print(f"    -> Epistemic+Tool LoRA merged: loss {lora_meta['loss_start']}->{lora_meta['loss_end']} ({lora_meta['train_sec']}s, 0 extra params)", flush=True)
    results["pillar3"]["epistemic_lora_meta"] = lora_meta
    results["pillar3"]["epistemic_lora_sidecar"] = _eval_agent("epistemic_lora_sidecar")

    # 3.5 FULL ARCHITESTING SYNERGY STACK:
    #     Route-Detached Amnesic Core + Epistemic/Tool Merged LoRA + 0-Param Symbolic Co-Processor
    #     + Dual-Probe -25% Whole-Layer O(1) KV Collapse (from qwen_zerobulk/layer_surgery.py)!
    bk_det2, _ = apply_mlp_route_detachment(model, cp_stats, rank_k=best_p2_k, mode="cloud", reg_frac=0.05, seed=42)
    # Run quick O(1) KV Audit on our existing qwen_zerobulk stack (uniform 56-tok natural slices)
    aud_prose = audit_whole_layers_o1(model, kv_audit_seqs)
    # Protect late layers (L16..27) where our Epistemic LoRA + Route Detachment live -> collapse top 7 early/mid O(1) bulk layers!
    safe_early = [d for d in aud_prose["layers_sorted"] if d["layer"] < 16]
    collapse_ids = [d["layer"] for d in safe_early[:7]]
    orig_attns = apply_whole_layer_collapse(model, collapse_ids, aud_prose["layer_weights"])
    print(f"    -> Stacked ArchiTesting -25% O(1) KV Collapse on early/mid bulk layers: {collapse_ids}", flush=True)
    results["pillar3"]["full_stack_kv_collapsed_layers"] = collapse_ids
    results["pillar3"]["full_architesting_stack"] = _eval_agent("full_architesting_stack")
    # Also evaluate Full Stack on the Two-Bar Suite (trivia amnesia + reasoning + open-book!)
    results["pillar3"]["full_architesting_stack_twobar"] = _eval_two_bar("full_stack_twobar")

    # Clean restore
    restore_layers(model, orig_attns)
    restore_mlp_down_weights(model, bk_det2)
    restore_late_attn_weights(model, attn_bk)

    results["total_wall_sec"] = round(time.perf_counter() - t_start, 1)
    _save_json(results, RESULTS_DIR / "study_results.json")
    _plot_summary(results, RESULTS_DIR / "cognitive_core_ab_summary.png")
    print(f"\nDONE in {results['total_wall_sec']}s! Saved JSON & plot to {RESULTS_DIR}", flush=True)


if __name__ == "__main__":
    main()
