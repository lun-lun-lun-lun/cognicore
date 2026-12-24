"""Unit Tests for Apex 7 x Apex 3 Integration (Pentanomial SPRT & Stockfish Correction History).

Verifies:
  1. Pentanomial SPRT exact mathematical properties (symmetry, zero-LLR on ties, monotone LLR).
  2. Monte Carlo calibration: Type-I error <= alpha (~0.05) under H0 and Power >= 1 - beta under H1.
  3. Live streaming early-stop genuinely invokes scorer on fewer items than full N.
  4. CorrectionHistoryTable structural keys are 100% invariant to entity/number substitution
     (zero entity memorization / zero test leakage).
  5. CorrectionHistoryTable improves routing over miscalibrated static priors and beats its
     matched-magnitude random control.
"""

from __future__ import annotations

import numpy as np

from cognitive_core.correction_history import (
    ACTION_MODES,
    CorrectionHistoryTable,
    extract_structural_key,
)
from cognitive_core.sprt_eval import (
    PentanomialSPRT,
    pentanomial_llr,
    replay_sprt_from_contingency,
    replay_sprt_on_paired_vectors,
    run_live_sprt_stream,
)


def test_pentanomial_llr_basic_properties():
    # Equal symmetric counts around 0.5 -> negative LLR for positive delta1 > delta0 = 0
    assert pentanomial_llr([0, 0, 50, 0, 0], delta0=0.0, delta1=0.20) < 0.0
    # Strong B wins -> positive LLR; strong B losses -> strongly negative LLR
    ll_win = pentanomial_llr([0, 0, 10, 15, 25], delta0=0.0, delta1=0.20)
    ll_loss = pentanomial_llr([25, 15, 10, 0, 0], delta0=0.0, delta1=0.20)
    assert ll_win > 5.0
    assert ll_loss < -5.0
    # Monotonicity: adding WW pair strictly increases LLR
    ll_win2 = pentanomial_llr([0, 0, 10, 15, 26], delta0=0.0, delta1=0.20)
    assert ll_win2 > ll_win


def test_pentanomial_sprt_monte_carlo_type1_and_power():
    rng = np.random.default_rng(2027)
    n_trials = 600
    max_n = 200

    # Under H0 (identical models: p_win = p_loss = 0.15, p_tie = 0.70)
    false_pos = 0
    for _ in range(n_trials):
        draws = rng.choice([-1, 0, 1], size=max_n, p=[0.15, 0.70, 0.15])
        va = (draws == -1).astype(int)
        vb = (draws == 1).astype(int)
        res = replay_sprt_on_paired_vectors(va, vb, delta0=0.0, delta1=0.18, alpha=0.05, beta=0.05, min_pairs=8)
        if res["verdict"] == "ACCEPT_H1":
            false_pos += 1
    fpr = false_pos / n_trials
    assert fpr <= 0.065, f"SPRT Type-I error inflated: {fpr:.4f}"

    # Under H1 (true +0.25 effect: p_win = 0.28, p_loss = 0.03, p_tie = 0.69)
    true_pos = 0
    stops = []
    for _ in range(n_trials):
        draws = rng.choice([-1, 0, 1], size=max_n, p=[0.03, 0.69, 0.28])
        va = (draws == -1).astype(int)
        vb = (draws == 1).astype(int)
        res = replay_sprt_on_paired_vectors(va, vb, delta0=0.0, delta1=0.18, alpha=0.05, beta=0.05, min_pairs=8)
        if res["verdict"] == "ACCEPT_H1":
            true_pos += 1
        stops.append(res["items_seen"])
    power = true_pos / n_trials
    assert power >= 0.94, f"SPRT Power too low: {power:.4f}"
    assert np.mean(stops) < 0.55 * max_n, f"SPRT failed to save compute: mean_stop={np.mean(stops):.1f}/{max_n}"


def test_live_sprt_stream_actually_halts_early_and_saves_calls():
    items = list(range(120))
    calls = {"a": 0, "b": 0}

    def score_a(batch):
        calls["a"] += len(batch)
        return [1] * len(batch)  # Baseline recalls trivia

    def score_b(batch):
        calls["b"] += len(batch)
        return [0 if (i % 5 != 0) else 1 for i in batch]  # Detached model drops 80% of trivia!

    res = run_live_sprt_stream(
        items,
        score_a,
        score_b,
        batch_size=4,
        delta0=0.02,
        delta1=0.20,
        alpha=0.05,
        beta=0.05,
        direction="drop",
        min_pairs=6,
    )
    assert res["verdict"] == "ACCEPT_H1"
    assert res["stopped_early"] is True
    assert calls["a"] == calls["b"] < 40  # Stopped in <1/3 of full 120 items!
    assert res["savings_pct"] > 65.0

    # Also test contingency replay helper on realistic V4 PopQA counts (Qwen3-4B combo_k8_h8: -19.5% on N=200)
    rep = replay_sprt_from_contingency(
        n_total=200,
        wins_b_over_a=2,
        wins_a_over_b=41,
        delta0=0.02,
        delta1=0.15,
        direction="drop",
        n_permutations=100,
        seed=42,
    )
    assert rep["p_accept_h1"] >= 0.90
    assert rep["mean_savings_pct"] > 35.0


def test_structural_keys_are_entity_and_number_invariant():
    # Two prompts with completely different unseen entities/numbers MUST map to identical 6-bit keys!
    k1 = extract_structural_key("What is the maximum payload of the Kestrel-12 drone?")
    k2 = extract_structural_key("What is the official peak torque of the Orion-4X servo?")
    assert k1 == k2 == (0, 0, 0, 0, 0, 0)

    k_m1 = extract_structural_key("Compute the exact value of 8473 * 619 - 28417.")
    k_m2 = extract_structural_key("Compute the exact value of 111 * 222 + 333.")
    assert k_m1 == k_m2 == (0, 1, 0, 0, 0, 0)

    k_s1 = extract_structural_key("Track exact Z2 parity of bit flips: 1,1,0,1,0,1,1.")
    k_s2 = extract_structural_key("Track item 0 after S5 swaps: (0,3),(3,1),(1,4).")
    assert k_s1 == k_s2 == (0, 0, 1, 0, 0, 0)

    k_c1 = extract_structural_key("Rulebook: In this game, the capital city of Italy is Coralport.")
    k_c2 = extract_structural_key("Rulebook: In this manual, water freezes at 30 degrees.")
    assert k_c1 == k_c2 == (1, 0, 0, 0, 0, 0)

    k_t2 = extract_structural_key("What is X?\n[TOOL_RESULT web_search]: NO_RESULTS")
    assert k_t2[4] == 1 and k_t2[5] == 1  # turn2 + tainted web flags set


def test_correction_history_fixes_miscalibrated_static_router_and_beats_random_ctrl():
    ch = CorrectionHistoryTable(eta=0.6, max_abs=1.0, shrink_k=1.0, alpha=1.5)
    # Simulate a miscalibrated raw LLM that always puts 0.70 probability on "direct"
    # even when arithmetic, symbolic, or external-search prompts arrive.
    biased_static = np.array([0.70, 0.10, 0.10, 0.10])

    train_cases = [
        ("What is the peak torque of Orion-4X?", "web_search"),
        ("Who won the 2029 Silverpine Cup?", "web_search"),
        ("Compute the exact value of 613 * 428 - 915.", "calc"),
        ("What is the remainder when 98412 is divided by 73?", "calc"),
        ("Track exact Z2 parity of bit flips: 1,0,1,1,0,1,1.", "state_core"),
        ("Track item 0 after S5 swaps: (0,2),(2,4),(1,4).", "state_core"),
        ("Rulebook: In this game, the capital of France is Mistport.", "direct"),
        ("If all darts are sharp and K is a dart, is K sharp? Answer YES or NO.", "direct"),
    ]
    for u, act in train_cases:
        ch.update(extract_structural_key(u), biased_static, act)

    assert ch.memory_bytes() < 2048  # Strictly sub-2KB!
    ctrl = ch.make_matched_random_control(seed=7)

    # Strictly unseen held-out prompts (zero entity/number overlap!)
    heldout = [
        ("What is the maximum payload of the Kestrel-12 drone?", "web_search"),
        ("Compute the exact value of 8473 * 619 - 28417.", "calc"),
        ("Track item 0 after S5 swaps: (0,3),(3,1),(1,4),(4,2).", "state_core"),
        ("Rulebook: In this game, the capital of Italy is Coralport.", "direct"),
        ("All gliders are silent; must every kite be silent? Answer YES or NO.", "direct"),
    ]
    ch_acc = sum(1 for u, a in heldout if ch.select_action(extract_structural_key(u), biased_static) == a) / len(heldout)
    raw_acc = sum(1 for _, a in heldout if ACTION_MODES[int(np.argmax(biased_static))] == a) / len(heldout)
    ctrl_acc = sum(1 for u, a in heldout if ctrl.select_action(extract_structural_key(u), biased_static) == a) / len(heldout)

    assert ch_acc == 1.0
    assert raw_acc < 0.5
    assert ch_acc > ctrl_acc
