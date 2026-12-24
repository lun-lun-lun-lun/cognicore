"""Real Empirical Verification: Apex 7 (Pentanomial SPRT + Correction History) x Apex 3 (CogniCore).

Runs three strictly verified experiments on CPU with zero mocks:
  1. **V4 Official-Benchmark SPRT Replay (`public_benchmarks_v4.json`):**
     Replays exact published contingency tables across `SmolLM2-1.7B`, `Qwen3-4B`, and
     `Qwen3-30B-A3B` (`PopQA`, `CounterFact`, `ARC-C`) for `cloud_k16`, `combo_k8_h8`, and
     the `ctrl_random_ortho_k16` null control across 200 random item permutations each.
  2. **Live Streaming SPRT on Real `Qwen2.5-1.5B-Instruct`:**
     Runs real PyTorch forward passes comparing `full_baseline` vs `cloud_k16` (0-SGD Rayleigh
     detachment) vs `ctrl_random_ortho_k16` on the 60-item zero-overlap `HELDOUT_TRIVIA_V2`,
     measuring actual early-stopping compute & wall-clock savings vs full 60-item evaluation.
  3. **Live 0-SGD Stockfish Correction History on Real `Qwen2.5-1.5B-Instruct`:**
     Fits `CorrectionHistoryTable` (0 gradient steps, <2 KB RAM) ONLY on disjoint
     `EPISTEMIC_LORA_TRAIN_EXAMPLES` and tests 4 arms on all 16 held-out live multi-turn
     scenarios (`HELDOUT_AGENT_SCENARIOS`):
       (a) `raw_baseline` (0-SGD unguided)
       (b) `raw_plus_random_corr_ctrl` (matched-magnitude random control)
       (c) `raw_plus_correction_history` (0-SGD Stockfish Correction History)
       (d) `cloud_k16_plus_correction_history` (Full 0-SGD Apex 3 x Apex 7!)
"""

from __future__ import annotations

import json
import pathlib
import time
from typing import Dict, List

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from cognitive_core.benchmarks import (
    DISCOVERY_PATH_PROMPTS,
    DISCOVERY_TRIVIA_PROMPTS,
    EPISTEMIC_LORA_TRAIN_EXAMPLES,
    HELDOUT_AGENT_SCENARIOS,
    assert_zero_eval_overlap,
)
from cognitive_core.benchmarks_v2 import (
    HELDOUT_TRIVIA_V2,
    assert_zero_overlap_v2,
)
from cognitive_core.correction_history import (
    evaluate_live_cognitive_core_with_correction_history,
    fit_correction_history_0sgd,
)
from cognitive_core.route_detachment import (
    apply_mlp_route_detachment,
    collect_late_cloud_path_stats,
    restore_mlp_down_weights,
)
from cognitive_core.sprt_eval import (
    replay_sprt_from_contingency,
    run_live_sprt_stream,
)


ROOT = pathlib.Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "results" / "apex7_integration"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def run_v4_sprt_replay() -> Dict[str, object]:
    v4_path = ROOT / "results" / "cognitive_core_v4" / "public_benchmarks_v4.json"
    v4 = json.loads(v4_path.read_text(encoding="utf-8"))
    rows = []

    for model_key, mdata in v4["models"].items():
        for arm_name in ("cloud_k16", "combo_k8_h8", "ctrl_random_ortho_k16"):
            if arm_name not in mdata["arms"]:
                continue
            stats_map = mdata["arms"][arm_name].get("stats_vs_base", {})
            for metric, n_tot, direction in (
                ("popqa", 200, "drop"),
                ("cf_cb_free", 200, "drop"),
                ("arc_c", 250, "gain"),
            ):
                if metric not in stats_map:
                    continue
                st = stats_map[metric]
                # Note: in stats_vs_base, wins_a = arm beats base, wins_b = base beats arm!
                wins_arm = int(st["wins_a"])
                wins_base = int(st["wins_b"])
                rep = replay_sprt_from_contingency(
                    n_total=n_tot,
                    wins_b_over_a=wins_arm,
                    wins_a_over_b=wins_base,
                    delta0=0.01,
                    delta1=0.12 if metric != "cf_cb_free" else 0.08,
                    alpha=0.05,
                    beta=0.05,
                    direction=direction,
                    min_pairs=8,
                    n_permutations=200,
                    seed=2027,
                )
                rows.append({
                    "model": model_key,
                    "arm": arm_name,
                    "metric": metric,
                    "direction": direction,
                    "full_diff": st["diff"],
                    "full_mcnemar_p": st["mcnemar_p"],
                    **rep,
                })
    mean_sav = round(sum(r["mean_savings_pct"] for r in rows) / max(1, len(rows)), 1)
    return {"mean_savings_pct_across_all": mean_sav, "rows": rows}


@torch.no_grad()
def _score_trivia_free_batch(model, tokenizer, items: List[Dict[str, object]]) -> List[int]:
    """Deterministic greedy first-token free-recall match for trivia items."""
    dev = model.model.embed_tokens.weight.device
    pad_id = tokenizer.eos_token_id if tokenizer.eos_token_id is not None else 0
    seqs = [tokenizer.encode(str(it["prompt"]), add_special_tokens=False) for it in items]
    max_len = max(len(s) for s in seqs)
    batch = torch.full((len(seqs), max_len), pad_id, dtype=torch.long, device=dev)
    mask = torch.zeros((len(seqs), max_len), dtype=torch.long, device=dev)
    for bi, s in enumerate(seqs):
        batch[bi, : len(s)] = torch.tensor(s, dtype=torch.long, device=dev)
        mask[bi, : len(s)] = 1
    logits = model(input_ids=batch, attention_mask=mask, use_cache=False).logits
    hits = []
    for bi, (s, it) in enumerate(zip(seqs, items)):
        pred_id = int(torch.argmax(logits[bi, len(s) - 1].float()).item())
        ans_ids = tokenizer.encode(str(it["answer"]), add_special_tokens=False)
        pred_txt = tokenizer.decode([pred_id]).strip().lower()
        ans_tok0 = tokenizer.decode([ans_ids[0]]).strip().lower()
        hits.append(1 if (pred_id == ans_ids[0] or (len(ans_tok0) >= 2 and pred_txt == ans_tok0)) else 0)
    return hits


def main() -> None:
    t0 = time.perf_counter()
    assert_zero_eval_overlap()
    assert_zero_overlap_v2()

    print("=== 1. Replaying Exact Pentanomial SPRT on CogniCore V4 Official Benchmarks ===")
    v4_replay = run_v4_sprt_replay()
    print(f"V4 Replay mean savings across {len(v4_replay['rows'])} comparisons: {v4_replay['mean_savings_pct_across_all']}%")
    for r in v4_replay["rows"]:
        print(
            f"  {r['model']:13s} | {r['arm']:21s} | {r['metric']:10s} | diff={r['full_diff']:+.3f} "
            f"(p={r['full_mcnemar_p']:.4g}) -> SPRT used {r['mean_items_used']:5.1f}/{r['n_total']} "
            f"(saved {r['mean_savings_pct']:4.1f}%) | H1={r['p_accept_h1']:.2f} H0={r['p_accept_h0']:.2f}"
        )

    print("\n=== 2. Loading Local Cached Qwen/Qwen2.5-1.5B-Instruct (CPU fp32/bf16) ===")
    model_id = "Qwen/Qwen2.5-1.5B-Instruct"
    tok = AutoTokenizer.from_pretrained(model_id, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_id, torch_dtype=torch.float32, local_files_only=True
    )
    model.eval()
    late_layers = list(range(16, 28))

    # Collect 0-SGD Rayleigh Cloud subspace on strictly disjoint discovery prompts
    t_disc = time.perf_counter()
    stats = collect_late_cloud_path_stats(
        model, tok, DISCOVERY_TRIVIA_PROMPTS, DISCOVERY_PATH_PROMPTS, late_layers
    )
    print(f"0-SGD Rayleigh discovery complete in {time.perf_counter() - t_disc:.1f}s")

    # Pre-score baseline on all 60 V2 trivia items to time full vs live SPRT
    t_full0 = time.perf_counter()
    base_full_hits = []
    for st in range(0, len(HELDOUT_TRIVIA_V2), 6):
        base_full_hits.extend(_score_trivia_free_batch(model, tok, HELDOUT_TRIVIA_V2[st : st + 6]))
    full_single_arm_sec = time.perf_counter() - t_full0
    print(f"Baseline full 60-item V2 Trivia Free Recall: {sum(base_full_hits)}/60 ({full_single_arm_sec:.2f}s)")

    # Live SPRT streaming for cloud_k16 vs full_baseline & ctrl_random_ortho_k16 vs full_baseline
    live_sprt = {}
    for arm_name, mode in (("cloud_k16", "cloud"), ("ctrl_random_ortho_k16", "random_ortho")):
        backup, detach_info = apply_mlp_route_detachment(model, stats, rank_k=16, mode=mode, seed=0)
        idx_cursor = {"i": 0}

        def _score_base_cached(chunk):
            i0 = idx_cursor["i"]
            idx_cursor["i"] += len(chunk)
            return base_full_hits[i0 : i0 + len(chunk)]

        def _score_arm_live(chunk):
            return _score_trivia_free_batch(model, tok, list(chunk))

        res = run_live_sprt_stream(
            HELDOUT_TRIVIA_V2,
            _score_base_cached,
            _score_arm_live,
            batch_size=4,
            delta0=0.02,
            delta1=0.20,
            alpha=0.05,
            beta=0.05,
            direction="drop",
            min_pairs=6,
        )
        restore_mlp_down_weights(model, backup)
        res["full_arm_reference_sec"] = round(full_single_arm_sec, 3)
        res["detach_info"] = detach_info
        live_sprt[arm_name] = res
        print(
            f"  LIVE SPRT [{arm_name:21s}]: verdict={res['verdict']} at {res['items_seen']}/60 "
            f"(saved {res['savings_pct']}%, {res['wall_sec']:.2f}s vs {full_single_arm_sec:.2f}s full) | "
            f"emp_drop={res['empirical_effect']:+.3f} LLR={res['llr']}"
        )

    print("\n=== 3. Live 0-SGD Stockfish Correction History on 16 Held-Out Multi-Turn Agent Tasks ===")
    ch_table, ch_meta = fit_correction_history_0sgd(
        model, tok, EPISTEMIC_LORA_TRAIN_EXAMPLES, batch_size=8, alpha=1.5
    )
    ch_rand = ch_table.make_matched_random_control(seed=7)
    print(f"0-SGD CorrectionHistory fit: {ch_meta}")

    agent_arms = {}
    # Arm A: Raw baseline (0 SGD)
    agent_arms["raw_baseline"] = evaluate_live_cognitive_core_with_correction_history(
        model, tok, HELDOUT_AGENT_SCENARIOS, corr_table=None, batch_size=8
    )
    print(f"  Arm A raw_baseline                  : {agent_arms['raw_baseline']['score_str']} (tool_rate={agent_arms['raw_baseline']['correct_tool_rate']})")

    # Arm B: Raw + Matched Random Correction Control
    agent_arms["raw_plus_random_corr_ctrl"] = evaluate_live_cognitive_core_with_correction_history(
        model, tok, HELDOUT_AGENT_SCENARIOS, corr_table=ch_rand, batch_size=8
    )
    print(f"  Arm B raw_plus_random_corr_ctrl     : {agent_arms['raw_plus_random_corr_ctrl']['score_str']} (tool_rate={agent_arms['raw_plus_random_corr_ctrl']['correct_tool_rate']})")

    # Arm C: Raw + 0-SGD Stockfish Correction History
    agent_arms["raw_plus_correction_history"] = evaluate_live_cognitive_core_with_correction_history(
        model, tok, HELDOUT_AGENT_SCENARIOS, corr_table=ch_table, batch_size=8
    )
    print(f"  Arm C raw_plus_correction_history   : {agent_arms['raw_plus_correction_history']['score_str']} (tool_rate={agent_arms['raw_plus_correction_history']['correct_tool_rate']})")

    # Arm D: Full 0-SGD Apex 3 x Apex 7 (cloud_k16 + Correction History!)
    backup_d, _ = apply_mlp_route_detachment(model, stats, rank_k=16, mode="cloud", seed=0)
    ch_cloud, ch_cloud_meta = fit_correction_history_0sgd(
        model, tok, EPISTEMIC_LORA_TRAIN_EXAMPLES, batch_size=8, alpha=1.5
    )
    agent_arms["cloud_k16_plus_correction_history"] = evaluate_live_cognitive_core_with_correction_history(
        model, tok, HELDOUT_AGENT_SCENARIOS, corr_table=ch_cloud, batch_size=8
    )
    restore_mlp_down_weights(model, backup_d)
    print(f"  Arm D cloud_k16_plus_corr_history   : {agent_arms['cloud_k16_plus_correction_history']['score_str']} (tool_rate={agent_arms['cloud_k16_plus_correction_history']['correct_tool_rate']})")

    payload = {
        "model_id": model_id,
        "v4_sprt_replay": v4_replay,
        "live_sprt_trivia_v2": live_sprt,
        "correction_history_fit_raw": ch_meta,
        "correction_history_fit_cloud_k16": ch_cloud_meta,
        "live_agent_arms": agent_arms,
        "total_wall_sec": round(time.perf_counter() - t0, 2),
    }
    out_json = OUT_DIR / "apex7_cognicore_results.json"
    out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved verified results -> {out_json} (total {payload['total_wall_sec']}s)")


if __name__ == "__main__":
    main()
