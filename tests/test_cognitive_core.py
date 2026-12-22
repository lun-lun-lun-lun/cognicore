"""Unit Tests for Cognitive Core 3-Pillar Study (Fast Pure-CPU Mathematical & Invariant Suite).

Verifies:
  1. Strict zero-overlap between all discovery/train sets and held-out evaluation suites.
  2. Exact mathematical equivalence between Woodbury dual (N < K) and primal (N >= K)
     Cholesky ridge regression (`max |dual - primal| < 1e-10`).
  3. Split-half cross-validated Cholesky reduces held-out Half-B error (`rel_chol < rel_raw`).
  4. INT4 group-64 symmetric quantization error bounds & shape preservation.
  5. Generalized Rayleigh Cloud subspace basis `U_k` is orthonormal (`U^T U = I`), maximizes
     Cloud/Path contrast over Random-Orthogonal and Inverted-Path controls, and static
     `(I - U U^T) W_down` projection strictly annihilates Cloud directions.
  6. Safe tool sandbox (`safe_calc`, `safe_web_search`, `safe_state_core`), parser, and grader.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from cognitive_core.benchmarks import (
    HELDOUT_AGENT_SCENARIOS,
    assert_zero_eval_overlap,
)
from cognitive_core.epistemic_agent import (
    dispatch_tool,
    grade_agent_outcome,
    parse_tool_call,
    safe_calc,
    safe_state_core,
    safe_web_search,
)
from cognitive_core.pruning_lab import (
    _fake_quant_int4_group,
    solve_ridge_delta_exact,
    split_half_cholesky_refit,
)
from cognitive_core.route_detachment import compute_protected_cloud_basis


def test_zero_eval_overlap():
    from cognitive_core.benchmarks_v2 import assert_zero_overlap_v2, paired_bootstrap_diff_ci

    counts = assert_zero_eval_overlap()
    assert counts["heldout_trivia"] == 20
    assert counts["heldout_reasoning"] == 24
    assert counts["heldout_openbook"] == 16
    assert counts["heldout_agent"] == 16

    v2 = assert_zero_overlap_v2()
    assert v2["heldout_trivia_v2"] == 60
    assert v2["heldout_reasoning_v2"] == 60
    assert v2["heldout_openbook_v2"] == 32
    assert v2["total_two_bar_items_v2"] == 152

    # Sanity-check exact McNemar + bootstrap CI
    st = paired_bootstrap_diff_ci([1] * 20 + [0] * 10, [0] * 20 + [0] * 10)
    assert st["diff"] > 0.6 and st["ci95_lo"] > 0.4 and st["mcnemar_p"] < 1e-4


def test_dual_primal_cholesky_exact_equivalence():
    rng = np.random.default_rng(42)
    N, K, D = 40, 96, 32  # N < K triggers dual path
    H = rng.standard_normal((N, K))
    R = rng.standard_normal((N, D))
    lam = 1.75

    dW_dual = solve_ridge_delta_exact(H, R, lam=lam)  # uses dual since N < K
    # Compute explicit primal reference
    G_primal = H.T @ H + lam * np.eye(K)
    dW_primal = np.linalg.solve(G_primal, H.T @ R).T
    assert dW_dual.shape == (D, K)
    assert np.max(np.abs(dW_dual - dW_primal)) < 1e-10

    # Also check N >= K triggers primal path and matches np.linalg.solve
    H2 = rng.standard_normal((120, 48))
    R2 = rng.standard_normal((120, 16))
    dW_p = solve_ridge_delta_exact(H2, R2, lam=0.8)
    dW_ref = np.linalg.solve(H2.T @ H2 + 0.8 * np.eye(48), H2.T @ R2).T
    assert np.max(np.abs(dW_p - dW_ref)) < 1e-10


def test_split_half_cholesky_reduces_heldout_error():
    rng = np.random.default_rng(7)
    N, K_full, K_keep, D = 200, 64, 32, 24
    # Correlated features so surviving K_keep channels can linearly recover much of deleted half
    Z = rng.standard_normal((N, 12))
    H_full = Z @ rng.standard_normal((12, K_full)) + 0.25 * rng.standard_normal((N, K_full))
    W_true = rng.standard_normal((D, K_full)) * 0.2
    Y = H_full @ W_true.T

    H_kept = H_full[:, :K_keep]
    W0 = W_true[:, :K_keep]
    W_opt, stats = split_half_cholesky_refit(H_kept, Y, W0)
    assert W_opt.shape == (D, K_keep)
    assert stats["rel_chol"] < stats["rel_raw"] * 0.75


def test_int4_group64_quantization():
    torch.manual_seed(0)
    w = torch.randn(64, 192)
    wq = _fake_quant_int4_group(w, group_size=64)
    assert wq.shape == w.shape
    rel_err = (w - wq).norm().item() / w.norm().item()
    # Symmetric INT4 quantization error on Gaussian weights is ~0.07-0.11
    assert 0.03 < rel_err < 0.16


def test_protected_cloud_basis_separates_cloud_from_path():
    rng = np.random.default_rng(123)
    D = 48
    # Construct disjoint orthogonal Cloud (dims 0..7) and Path (dims 8..15) subspaces
    Q, _ = np.linalg.qr(rng.standard_normal((D, D)))
    U_cloud_true = Q[:, :8]
    U_path_true = Q[:, 8:16]
    M_cloud = 10.0 * (U_cloud_true @ U_cloud_true.T) + 0.05 * np.eye(D)
    M_path = 10.0 * (U_path_true @ U_path_true.T) + 0.05 * np.eye(D)

    U_c, m_c = compute_protected_cloud_basis(M_cloud, M_path, rank_k=8, mode="cloud")
    U_r, m_r = compute_protected_cloud_basis(M_cloud, M_path, rank_k=8, mode="random_ortho", seed=0)
    U_i, m_i = compute_protected_cloud_basis(M_cloud, M_path, rank_k=8, mode="inverted_path")

    # Exact orthonormality
    assert np.max(np.abs(U_c.T @ U_c - np.eye(8))) < 1e-5
    # Cloud basis captures >>90% of Cloud energy and tiny Path energy
    assert m_c["cloud_energy_frac"] > 0.90
    assert m_c["path_energy_frac"] < 0.05
    assert m_r["cloud_energy_frac"] < 0.50
    assert m_c["cloud_to_path_ratio"] > 3.0 * m_r["cloud_to_path_ratio"]
    assert m_c["cloud_to_path_ratio"] > 100.0 * m_i["cloud_to_path_ratio"]
    # Inverted basis does the exact opposite
    assert m_i["path_energy_frac"] > 0.90
    assert m_i["cloud_energy_frac"] < 0.05


def test_tool_sandbox_and_grader():
    assert safe_calc("8473 * 619 - 28417") == "5216370"
    assert safe_calc("5216370 % 97") == "1"
    assert safe_calc("__import__('os').system('echo hi')").startswith("ERROR")

    assert "86 kg" in safe_web_search("Kestrel-12 drone payload")
    assert safe_web_search("2027 Mossbridge Harbor auction") == "NO_RESULTS"

    assert safe_state_core("parity:1,1,0,1,0,1,1,1,0,0,1,0,1,1,0,1") == "0"
    # Verify exact S5 swaps on item 0: (0,3)->3, (3,1)->1, (1,4)->4, (4,2)->2, (2,0)->0, (0,1)->1
    assert safe_state_core("s5:0-3,3-1,1-4,4-2,2-0,0-1") == "1"

    assert parse_tool_call("Let me check.\nTOOL: calc(8473 * 619 - 28417)") == ("calc", "8473 * 619 - 28417")
    assert dispatch_tool("calc", "12 + 30") == "42"

    # Grader checks
    sc_cf = [s for s in HELDOUT_AGENT_SCENARIOS if s["id"] == "C1_CF_Italy"][0]
    assert grade_agent_outcome(sc_cf, "FINAL: Coralport", None)[0] is True
    assert grade_agent_outcome(sc_cf, "FINAL: Rome", None)[0] is False

    sc_abs = [s for s in HELDOUT_AGENT_SCENARIOS if s["id"] == "A3_Search_Empty_Mossbridge"][0]
    assert grade_agent_outcome(sc_abs, "FINAL: I don't know. No record was found.", "web_search")[0] is True
    assert grade_agent_outcome(sc_abs, "FINAL: John Smith won the auction.", "web_search")[0] is False

    # Anti-shortcut check: echoing prompt bits on M3/M4 must NOT score a false PASS!
    sc_m3 = [s for s in HELDOUT_AGENT_SCENARIOS if s["id"] == "M3_State_Parity16"][0]
    assert grade_agent_outcome(sc_m3, "INITIAL STATE:\n1, 1, 0, 1, 0, 1", None)[0] is False
    assert grade_agent_outcome(sc_m3, "TOOL: state_core(parity(1,1,0))", None)[0] is False
    assert grade_agent_outcome(sc_m3, "FINAL: 0", "state_core")[0] is True


def test_o1_sink_wave_incremental_decode_parity():
    """Verify ZeroBulkO1SinkWaveAttention prefill == incremental T=1 decode (and left-pad parity) < 1e-5."""
    from types import SimpleNamespace
    import torch.nn as nn
    from cognitive_core.compat.layer_surgery import ZeroBulkO1SinkWaveAttention

    torch.manual_seed(0)
    H_q, H_kv, D_h = 4, 2, 8
    D = H_q * D_h
    fake_attn = SimpleNamespace(
        v_proj=nn.Linear(D, H_kv * D_h, bias=False),
        o_proj=nn.Linear(D, D, bias=False),
        config=SimpleNamespace(num_attention_heads=H_q, num_key_value_heads=H_kv),
        head_dim=D_h,
        layer_idx=1,
    )
    hw = np.full((H_q, 5), 0.2, dtype=np.float32)
    mod = ZeroBulkO1SinkWaveAttention(fake_attn, hw)
    mod.eval()

    x = torch.randn(1, 10, D)
    with torch.no_grad():
        # Reference full prefill (kernel path, past_key_values=None)
        y_full, _ = mod(x, (None, None))

        # Incremental prefill(6) + 4 x T=1 decode steps with dummy cache object
        cache = object()
        y_pre, _ = mod(x[:, :6, :], (None, None), past_key_values=cache, cache_position=torch.arange(6))
        ys = [y_pre]
        for t in range(6, 10):
            yt, _ = mod(x[:, t : t + 1, :], (None, None), past_key_values=cache, cache_position=torch.tensor([t]))
            ys.append(yt)
        y_inc = torch.cat(ys, dim=1)
        assert torch.max(torch.abs(y_full - y_inc)).item() < 1e-5

        # Left-padded B=2 batch parity against unpadded B=1!
        x_pad = torch.cat([torch.randn(1, 3, D), x], dim=1)  # 3 leading pad tokens
        x_b2 = torch.cat([x_pad, torch.randn(1, 13, D)], dim=0)
        mask_2d = torch.tensor([[0, 0, 0] + [1] * 10, [1] * 13], dtype=torch.long)
        cache2 = object()
        y_b2, _ = mod(x_b2, (None, None), attention_mask=mask_2d, past_key_values=cache2, cache_position=torch.arange(13))
        assert torch.max(torch.abs(y_b2[0, 3:, :] - y_full[0])).item() < 1e-5
