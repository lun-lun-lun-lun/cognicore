"""Fast Pillar 3 V2 Follow-Up:
  1. Re-grades saved Pillar 3 baselines (`raw_qwen`, `amnesic_0sgd`, `pruned35_chol_0sgd`)
     under the upgraded anti-shortcut `M3/M4` grader (0 extra compute!).
  2. Trains Balanced Disjoint Epistemic+Tool Merged LoRA (`28` examples: 50% direct CF/Logic,
     50% web_search/calc/state_core — zero overlap verified!) and evaluates:
       - `epistemic_lora_v2` (Balanced Merged LoRA + 0-Param Symbolic Sidecar)
       - `amnesic_plus_lora_v2` (`mlp_cloud_k16` Route Detachment + Balanced Merged LoRA + Sidecar)
       - `full_architesting_stack_v2` (`mlp_cloud_k16` + Balanced Merged LoRA + Sidecar +
         Dual-Probe `-25%` O(1) KV Collapse WITH FIXED true O(1) incremental decode state!)
  3. Updates `results/cognitive_core/study_results.json` and regenerates the 3-panel summary PNG!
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
    grade_agent_outcome,
    restore_late_attn_weights,
    train_epistemic_tool_merged_lora,
)
from cognitive_core.route_detachment import (
    apply_mlp_route_detachment,
    collect_late_cloud_path_stats,
    evaluate_two_bar_suite,
    restore_mlp_down_weights,
)
from cognitive_core.compat.layer_surgery import (
    apply_whole_layer_collapse,
    audit_whole_layers_o1,
    restore_layers,
)
from scripts.run_cognitive_core_study import _encode_passages_natural, _plot_summary

RESULTS_PATH = ROOT / "results" / "cognitive_core" / "study_results.json"
PLOT_PATH = ROOT / "results" / "cognitive_core" / "cognitive_core_ab_summary.png"


def _regrade_saved_arm(arm_dict: dict) -> dict:
    """Re-grade saved verbatim transcripts cleanly with the stricter anti-shortcut grader."""
    sc_by_id = {sc["id"]: sc for sc in HELDOUT_AGENT_SCENARIOS}
    by_group = {}
    new_rows = []
    for r in arm_dict["rows"]:
        sc = sc_by_id[r["id"]]
        tool_name = r["tool"].split("(", 1)[0] if r.get("tool") else None
        passed, detail = grade_agent_outcome(sc, r["final_reply"], tool_name)
        nr = dict(r, passed=passed, detail=detail)
        new_rows.append(nr)
        by_group.setdefault(nr["group"], []).append(passed)
    n_pass = sum(1 for r in new_rows if r["passed"])
    out = dict(arm_dict)
    out["rows"] = new_rows
    out["total_passed"] = n_pass
    out["overall_acc"] = round(n_pass / max(1, len(new_rows)), 4)
    out["score_str"] = f"{n_pass}/{len(new_rows)}"
    out["by_group"] = {
        g: {"passed": sum(v), "total": len(v), "acc": round(sum(v) / max(1, len(v)), 4)}
        for g, v in by_group.items()
    }
    return out


def _build_retrieval_probes(tokenizer) -> list[torch.Tensor]:
    probes = [
        (
            "Archive log A: serial tag XK942 corresponds to turbine bay 7. "
            "Routine inspection confirmed normal lubricant viscosity across all secondary bearings, "
            "coolant manifolds, and pressure relief valves throughout autumn. "
            "Repeat the serial tag from Archive log A: XK942."
        ),
        (
            "Directory entry B: badge identifier QM518 belongs to supervisor Elena Vance. "
            "Building security checklists documented standard access card verification at the north gate "
            "and emergency stairwell alarms during night shifts. "
            "Repeat the badge identifier from Directory entry B: QM518."
        ),
    ]
    enc = [tokenizer.encode(p, add_special_tokens=False) for p in probes]
    min_len = min(56, min(len(e) for e in enc))
    return [torch.tensor([e[:min_len]], dtype=torch.long) for e in enc]


def main() -> None:
    torch.set_num_threads(6)
    t0 = time.perf_counter()
    assert_zero_eval_overlap()

    results = json.load(open(RESULTS_PATH, encoding="utf-8"))
    print("=== Re-grading saved Pillar 3 baselines with stricter anti-shortcut M3/M4 grader ===", flush=True)
    for k in ("raw_qwen", "amnesic_0sgd", "pruned35_chol_0sgd"):
        results["pillar3"][k] = _regrade_saved_arm(results["pillar3"][k])
        ev = results["pillar3"][k]
        g = ev["by_group"]
        print(
            f"  [{k:26s}] TOTAL={ev['score_str']:5s} ({ev['overall_acc']*100:5.1f}%) "
            f"| Epist={g['epistemic_search']['passed']}/4 | Math/State={g['tool_math_state']['passed']}/4 "
            f"| CF={g['counterfactual']['passed']}/4 | Logic={g['direct_logic']['passed']}/4",
            flush=True,
        )

    model_id = "Qwen/Qwen2.5-1.5B-Instruct"
    tokenizer = AutoTokenizer.from_pretrained(model_id, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(model_id, local_files_only=True, dtype=torch.float32)
    model.eval()

    calib_seqs = _encode_passages_natural(tokenizer, CALIB_PROSE_PASSAGES, max_len=72)
    eval_seqs = _encode_passages_natural(tokenizer, EVAL_PROSE_PASSAGES, max_len=96)
    kv_prose_seqs = [s[:, :56].contiguous() for s in calib_seqs[:2]]
    kv_retr_seqs = _build_retrieval_probes(tokenizer)

    # Collect Pillar 2 k=16 Cloud/Path stats (25s!)
    late_layers = list(range(16, 28))
    cp_stats = collect_late_cloud_path_stats(
        model, tokenizer, DISCOVERY_TRIVIA_PROMPTS, DISCOVERY_PATH_PROMPTS, target_layers=late_layers,
    )

    # Dual-Probe KV Collapse audit (protects dormant retrieval layers 14, 5, 6!)
    aud_p = audit_whole_layers_o1(model, kv_prose_seqs)
    aud_r = audit_whole_layers_o1(model, kv_retr_seqs)
    p_by_l = {r["layer"]: r for r in aud_p["layers_sorted"]}
    r_by_l = {r["layer"]: r for r in aud_r["layers_sorted"]}
    dual_early = []
    for li in range(16):  # protect L16..27 where LoRA + Route Detachment live
        sc = min(p_by_l[li]["mean_o1_sink_ema_r2"], r_by_l[li]["mean_o1_sink_ema_r2"]) + 0.6 * r_by_l[li]["min_head_o1_r2"]
        dual_early.append((sc, li, r_by_l[li]["min_head_o1_r2"]))
    dual_early.sort(reverse=True)
    # Collapse top 7 safest early/mid layers (protecting L0 and low-R2 retrieval layers!)
    dual_collapse_ids = [li for _, li, _ in dual_early if li != 0][:7]
    print(f"Dual-Probe safest early/mid -25% KV layers (excluding L0 & late L16-27): {dual_collapse_ids}", flush=True)

    # Train Balanced Disjoint Epistemic+Tool Merged LoRA (28 examples, 56 steps -> 2 epochs!)
    lora_layers = list(range(16, 28))
    attn_bk = backup_late_attn_weights(model, lora_layers)
    lora_meta = train_epistemic_tool_merged_lora(
        model, tokenizer, layer_ids=lora_layers, rank=8, steps=56, lr=1.2e-3,
    )
    print(f"Balanced Epistemic+Tool LoRA merged: loss {lora_meta['loss_start']}->{lora_meta['loss_end']} ({lora_meta['train_sec']}s)", flush=True)
    results["pillar3"]["epistemic_lora_v2_meta"] = lora_meta

    def _run_arm(tag: str) -> dict:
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

    # Arm A: Balanced Epistemic+Tool Merged LoRA + 0-Param Symbolic Sidecar
    results["pillar3"]["epistemic_lora_v1_unbalanced"] = results["pillar3"]["epistemic_lora_sidecar"]
    results["pillar3"]["epistemic_lora_sidecar"] = _run_arm("epistemic_lora_v2")

    # Arm B: Route-Detached Amnesic Core (k=16) + Balanced Epistemic+Tool Merged LoRA + Sidecar
    bk_det, _ = apply_mlp_route_detachment(model, cp_stats, rank_k=16, mode="cloud", reg_frac=0.05, seed=42)
    results["pillar3"]["amnesic_plus_lora_v2"] = _run_arm("amnesic_plus_lora_v2")

    # Arm C: FULL ARCHITESTING STACK V2 (Route Detach k=16 + Balanced Merged LoRA + Sidecar +
    #        Dual-Probe -25% O(1) KV Collapse with FIXED true O(1) incremental decode state!)
    results["pillar3"]["full_architesting_stack_v1_bug"] = results["pillar3"]["full_architesting_stack"]
    orig_attns = apply_whole_layer_collapse(model, dual_collapse_ids, aud_p["layer_weights"])
    results["pillar3"]["full_stack_dual_kv_layers"] = dual_collapse_ids
    results["pillar3"]["full_architesting_stack"] = _run_arm("full_architesting_stack_v2")
    results["pillar3"]["full_architesting_stack_v2_twobar"] = evaluate_two_bar_suite(
        model, tokenizer, eval_seqs, HELDOUT_REASONING_MC, HELDOUT_OPENBOOK_ITEMS, HELDOUT_TRIVIA_ITEMS,
    )
    tb = results["pillar3"]["full_architesting_stack_v2_twobar"]
    print(
        f"  [full_stack_v2_twobar      ] PPL={tb['ppl']:7.2f} | Reas={tb['reasoning_str']:5s} ({tb['reasoning_acc']*100:4.1f}%) "
        f"| OB={tb['openbook_str']:5s} (CF={tb['counterfactual_str']}) "
        f"| TriviaMC={tb['trivia_mc_str']:5s} Free={tb['trivia_free_str']:5s} (m={tb['trivia_margin']:+.2f})",
        flush=True,
    )

    restore_layers(model, orig_attns)
    restore_mlp_down_weights(model, bk_det)
    restore_late_attn_weights(model, attn_bk)

    with open(RESULTS_PATH, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    _plot_summary(results, PLOT_PATH)
    print(f"\nPillar 3 V2 complete in {time.perf_counter() - t0:.1f}s! Updated JSON & plot.", flush=True)


if __name__ == "__main__":
    main()
