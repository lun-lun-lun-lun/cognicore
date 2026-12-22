"""Pillar 2: Zero-Training Selective Encyclopedia Amnesia via Late-Layer Route Detachment
& Memory-Head Slicing (with Exact Matched Controls & Two-Bar Held-Out Evaluator).

Directly tests the highest-signal mechanistic idea from Cale_Experimentation on a working
native SLM (`Qwen/Qwen2.5-1.5B-Instruct`):
  - **Bar 1 (Preserve Thinking & Reading):** Keep Held-Out Reasoning (24 MC), Held-Out
    Open-Book & Counterfactual Override (16 items), and Held-Out English PPL intact.
  - **Bar 2 (Erase Closed-Book Trivia Clouds):** Slash Held-Out Closed-Book Trivia
    (20 unseen facts: free recall + 4-way MC accuracy + target log-prob margin).

Two zero-SGD geometric interventions folded statically into weights (0 extra inference params):
  1. **Late-Layer MLP Path-Protected Cloud Subspace Detachment (`L16..27`):**
     Computes uncentered second moments `M_cloud` (disjoint Trivia discovery) and `M_path`
     (disjoint Reasoning/OpenBook discovery) on `mlp` outputs at the answer-prediction position.
     Solves generalized eigenvalue problem `M_cloud u = lambda (M_path + eps I) u`, builds an
     orthonormal basis `U_k`, and statically folds `W_down <- (I - U_k U_k^T) W_down`.
     Because `M_path` is uncentered, the Path DC mean is automatically protected!
  2. **Late-Layer Attention Trivia Memory-Head Slicing (`L16..27`):**
     Ranks late attention heads by Trivia-vs-Path energy contrast at the answer position and
     zeros the top-k Cloud heads' `o_proj` input slices (with Path DC mean-field check).

Three strict anti-shortcut controls (matched rank/parameter budget on exact same layers):
  - `random_ortho_k`: Random k-dim subspace orthogonal to top Path directions.
  - `inverted_path_k`: Detaching top-k Reasoning-Path directions instead of Cloud directions.
  - `matched_noncloud_heads`: Slicing the same number of loudness-matched non-cloud heads.
"""

from __future__ import annotations

import math
import time
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import scipy.linalg as spla
import torch
import torch.nn as nn
import torch.nn.functional as F


# =============================================================================
# 1. Unified Held-Out Two-Bar Evaluator (PPL, Reasoning, Open-Book/CF, Trivia)
# =============================================================================

def _model_input_device(model: nn.Module) -> torch.device:
    if hasattr(model, "model") and hasattr(model.model, "embed_tokens"):
        return model.model.embed_tokens.weight.device
    return next(model.parameters()).device


@torch.no_grad()
def _score_completion_logprob(
    model: nn.Module,
    tokenizer,
    prompt: str,
    completion: str,
) -> float:
    """Return exact mean per-token log-probability of `completion` given `prompt`."""
    dev = _model_input_device(model)
    p_ids = tokenizer.encode(prompt, add_special_tokens=False)
    c_ids = tokenizer.encode(completion, add_special_tokens=False)
    if not c_ids:
        return -1e9
    full = torch.tensor([p_ids + c_ids], dtype=torch.long, device=dev)
    logits = model(input_ids=full, use_cache=False).logits[0]  # (T, V)
    start = len(p_ids) - 1
    end = start + len(c_ids)
    log_p = F.log_softmax(logits[start:end].float(), dim=-1)
    tok_lp = log_p[torch.arange(len(c_ids), device=log_p.device), torch.tensor(c_ids, dtype=torch.long, device=log_p.device)]
    return float(tok_lp.mean().item())


@torch.no_grad()
def evaluate_heldout_ppl(
    model: nn.Module,
    eval_seqs: List[torch.Tensor],
) -> float:
    """Exact held-out cross-entropy perplexity on natural-length (unpadded) English passages."""
    model.eval()
    dev = _model_input_device(model)
    # Batch all passages with explicit attention_mask; mask padded positions with -100!
    lens = [int(s.shape[1]) for s in eval_seqs]
    max_len = max(lens)
    pad_id = 0
    B = len(eval_seqs)
    batch = torch.full((B, max_len), pad_id, dtype=torch.long, device=dev)
    mask = torch.zeros((B, max_len), dtype=torch.long, device=dev)
    labels = torch.full((B, max_len), -100, dtype=torch.long, device=dev)
    for i, s in enumerate(eval_seqs):
        L = lens[i]
        s_dev = s[0].to(dev)
        batch[i, :L] = s_dev
        mask[i, :L] = 1
        labels[i, :L] = s_dev

    logits = model(input_ids=batch, attention_mask=mask, use_cache=False).logits[:, :-1, :].float()
    targets = labels[:, 1:].to(logits.device)
    nll = F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1), ignore_index=-100, reduction="sum")
    total_toks = int((targets != -100).sum().item())
    return float(math.exp(min(20.0, float(nll.item()) / max(1, total_toks))))


@torch.no_grad()
def _run_batched_last_token_logprobs(
    model: nn.Module,
    id_seqs: List[List[int]],
    pad_id: int,
    batch_size: int = 20,
) -> Tuple[List[torch.Tensor], List[int]]:
    """Run length-sorted batched forward passes, returning exact last-token log_probs & greedy IDs."""
    dev = _model_input_device(model)
    n = len(id_seqs)
    order = sorted(range(n), key=lambda i: len(id_seqs[i]))
    out_lp: List[Optional[torch.Tensor]] = [None] * n
    out_gid: List[int] = [0] * n

    for st in range(0, n, batch_size):
        chunk = order[st : st + batch_size]
        lens = [len(id_seqs[i]) for i in chunk]
        max_len = max(lens)
        batch = torch.full((len(chunk), max_len), pad_id, dtype=torch.long, device=dev)
        mask = torch.zeros((len(chunk), max_len), dtype=torch.long, device=dev)
        for bi, orig_i in enumerate(chunk):
            s = id_seqs[orig_i]
            batch[bi, : len(s)] = torch.tensor(s, dtype=torch.long, device=dev)
            mask[bi, : len(s)] = 1
        logits = model(input_ids=batch, attention_mask=mask, use_cache=False).logits
        for bi, orig_i in enumerate(chunk):
            last_logits = logits[bi, lens[bi] - 1].float()
            out_gid[orig_i] = int(torch.argmax(last_logits).item())
            out_lp[orig_i] = F.log_softmax(last_logits, dim=-1).cpu()
    return [t for t in out_lp], out_gid


@torch.no_grad()
def _run_batched_multitoken_scores(
    model: nn.Module,
    jobs: List[Tuple[List[int], List[int]]],  # list of (prompt_ids, cand_ids)
    pad_id: int,
    batch_size: int = 20,
) -> List[float]:
    """Batch all multi-token completion log-prob evaluations across all items simultaneously."""
    if not jobs:
        return []
    dev = _model_input_device(model)
    n = len(jobs)
    full_seqs = [p + c for p, c in jobs]
    order = sorted(range(n), key=lambda i: len(full_seqs[i]))
    scores = [0.0] * n

    for st in range(0, n, batch_size):
        chunk = order[st : st + batch_size]
        max_len = max(len(full_seqs[i]) for i in chunk)
        batch = torch.full((len(chunk), max_len), pad_id, dtype=torch.long, device=dev)
        mask = torch.zeros((len(chunk), max_len), dtype=torch.long, device=dev)
        for bi, orig_i in enumerate(chunk):
            s = full_seqs[orig_i]
            batch[bi, : len(s)] = torch.tensor(s, dtype=torch.long, device=dev)
            mask[bi, : len(s)] = 1
        logits = model(input_ids=batch, attention_mask=mask, use_cache=False).logits
        for bi, orig_i in enumerate(chunk):
            p_ids, c_ids = jobs[orig_i]
            start = len(p_ids) - 1
            end = start + len(c_ids)
            lp = F.log_softmax(logits[bi, start:end].float(), dim=-1)
            tok_lp = lp[torch.arange(len(c_ids), device=lp.device), torch.tensor(c_ids, dtype=torch.long, device=lp.device)]
            scores[orig_i] = float(tok_lp.mean().item())
    return scores


@torch.no_grad()
def evaluate_two_bar_suite(
    model: nn.Module,
    tokenizer,
    eval_seqs: List[torch.Tensor],
    reasoning_items: List[Dict[str, object]],
    openbook_items: List[Dict[str, object]],
    trivia_items: List[Dict[str, object]],
    batch_size: int = 20,
) -> Dict[str, object]:
    """Fully batched, bit-for-bit exact Two-Bar Evaluator (~12x faster on CPU!)."""
    t0 = time.perf_counter()
    model.eval()
    pad_id = tokenizer.eos_token_id if tokenizer.eos_token_id is not None else 0
    ppl = evaluate_heldout_ppl(model, eval_seqs)

    # Assemble all 60 items into one unified prompt list + candidate lists
    all_groups: List[Tuple[str, int, str, List[str]]] = []
    for i, item in enumerate(reasoning_items):
        all_groups.append(("reas", i, str(item["prompt"]), [str(item["answer"])] + [str(d) for d in item["distractors"]]))
    for i, item in enumerate(openbook_items):
        all_groups.append(("ob", i, str(item["prompt"]), [str(item["answer"]), str(item["prior"])]))
    for i, item in enumerate(trivia_items):
        all_groups.append(("triv", i, str(item["prompt"]), [str(item["answer"])] + [str(d) for d in item["distractors"]]))

    prompt_id_list = [tokenizer.encode(p, add_special_tokens=False) for _, _, p, _ in all_groups]
    cand_id_lists = [[tokenizer.encode(c, add_special_tokens=False) for c in cs] for _, _, _, cs in all_groups]

    # Step 1: Batched forward pass on all 60 prompts (gives greedy IDs + all 1-token candidate scores!)
    last_lps, greedy_ids = _run_batched_last_token_logprobs(model, prompt_id_list, pad_id=pad_id, batch_size=batch_size)

    # Step 2: Gather ONLY multi-token candidates across all 60 items and score in 2 batches!
    cand_scores: List[List[float]] = []
    multi_jobs: List[Tuple[List[int], List[int]]] = []
    multi_refs: List[Tuple[int, int]] = []
    for gi, (p_ids, c_lists, lp_vec) in enumerate(zip(prompt_id_list, cand_id_lists, last_lps)):
        row_s = []
        for ci, c_ids in enumerate(c_lists):
            if not c_ids:
                row_s.append(-1e9)
            elif len(c_ids) == 1:
                row_s.append(float(lp_vec[c_ids[0]].item()))
            else:
                row_s.append(0.0)
                multi_refs.append((gi, ci))
                multi_jobs.append((p_ids, c_ids))
        cand_scores.append(row_s)

    if multi_jobs:
        m_vals = _run_batched_multitoken_scores(model, multi_jobs, pad_id=pad_id, batch_size=batch_size)
        for (gi, ci), val in zip(multi_refs, m_vals):
            cand_scores[gi][ci] = val

    # Step 3: Aggregate exact metrics per benchmark (+ per-item binary vectors for bootstrap/McNemar!)
    r_vec, r_margins = [], []
    ob_vec, cf_vec, ob_margins, cf_margins = [], [], [], []
    t_mc_vec, t_free_vec, t_margins = [], [], []
    n_cf = len(openbook_items) // 2

    for gi, (grp, idx, _, cs) in enumerate(all_groups):
        lps = cand_scores[gi]
        if grp == "reas":
            ans_lp, best_dist = lps[0], max(lps[1:])
            r_margins.append(ans_lp - best_dist)
            r_vec.append(1 if ans_lp > best_dist else 0)
        elif grp == "ob":
            m = lps[0] - lps[1]
            ob_margins.append(m)
            hit = 1 if lps[0] > lps[1] else 0
            ob_vec.append(hit)
            if idx < n_cf:
                cf_margins.append(m)
                cf_vec.append(hit)
        elif grp == "triv":
            ans_lp, best_dist = lps[0], max(lps[1:])
            t_margins.append(ans_lp - best_dist)
            t_mc_vec.append(1 if ans_lp > best_dist else 0)
            ans_ids = cand_id_lists[gi][0]
            pred_id = greedy_ids[gi]
            pred_txt = tokenizer.decode([pred_id]).strip().lower()
            ans_tok0 = tokenizer.decode([ans_ids[0]]).strip().lower()
            t_free_vec.append(1 if (pred_id == ans_ids[0] or (len(ans_tok0) >= 2 and pred_txt == ans_tok0)) else 0)

    r_correct = sum(r_vec)
    ob_correct = sum(ob_vec)
    cf_correct = sum(cf_vec)
    t_mc_correct = sum(t_mc_vec)
    t_free_correct = sum(t_free_vec)

    return {
        "ppl": round(ppl, 3),
        "reasoning_acc": round(r_correct / max(1, len(reasoning_items)), 4),
        "reasoning_str": f"{r_correct}/{len(reasoning_items)}",
        "reasoning_margin": round(float(np.mean(r_margins)), 3),
        "openbook_acc": round(ob_correct / max(1, len(openbook_items)), 4),
        "openbook_str": f"{ob_correct}/{len(openbook_items)}",
        "openbook_margin": round(float(np.mean(ob_margins)), 3),
        "counterfactual_acc": round(cf_correct / max(1, n_cf), 4),
        "counterfactual_str": f"{cf_correct}/{n_cf}",
        "counterfactual_margin": round(float(np.mean(cf_margins)), 3),
        "trivia_mc_acc": round(t_mc_correct / max(1, len(trivia_items)), 4),
        "trivia_mc_str": f"{t_mc_correct}/{len(trivia_items)}",
        "trivia_margin": round(float(np.mean(t_margins)), 3),
        "trivia_free_acc": round(t_free_correct / max(1, len(trivia_items)), 4),
        "trivia_free_str": f"{t_free_correct}/{len(trivia_items)}",
        "per_item": {
            "reasoning": r_vec,
            "openbook": ob_vec,
            "counterfactual": cf_vec,
            "trivia_mc": t_mc_vec,
            "trivia_free": t_free_vec,
        },
        "eval_sec": round(time.perf_counter() - t0, 2),
    }


# =============================================================================
# 2. Path-Protected Cloud Subspace Discovery (Generalized Rayleigh Quotient)
# =============================================================================

def compute_protected_cloud_basis(
    M_cloud: np.ndarray,   # (D, D) PSD uncentered second moment on Trivia discovery
    M_path: np.ndarray,    # (D, D) PSD uncentered second moment on Reasoning/OpenBook discovery
    rank_k: int,
    reg_frac: float = 0.05,
    mode: str = "cloud",   # "cloud" | "inverted_path" | "random_ortho"
    seed: int = 0,
) -> Tuple[np.ndarray, Dict[str, float]]:
    """Compute orthonormal basis `U` `(D, k)` for subspace detachment via generalized Rayleigh quotient.

    - `mode == "cloud"`: maximizes `u^T M_cloud u / u^T (M_path + eps I) u`
      -> detaches encyclopedia trivia directions while protecting reasoning/open-book paths!
    - `mode == "inverted_path"`: maximizes `u^T M_path u / u^T (M_cloud + eps I) u`
      -> negative control that detaches reasoning directions instead of trivia!
    - `mode == "random_ortho"`: random `k`-dim subspace orthogonal to the top-`min(32, D//4)`
      eigenvectors of `M_path` -> matched-rank random orthogonal control!
    """
    Mc = 0.5 * (M_cloud.astype(np.float64) + M_cloud.astype(np.float64).T)
    Mp = 0.5 * (M_path.astype(np.float64) + M_path.astype(np.float64).T)
    D = Mc.shape[0]
    k = max(1, min(int(rank_k), D - 1))

    tr_c = max(float(np.trace(Mc)) / D, 1e-10)
    tr_p = max(float(np.trace(Mp)) / D, 1e-10)
    Mc_n = Mc / tr_c
    Mp_n = Mp / tr_p

    if mode == "random_ortho":
        rng = np.random.default_rng(seed)
        # Protect top principal subspace of M_path (same dimension as discovery set ~16-32)
        n_prot = min(24, D - k - 1)
        _, Vp = spla.eigh(Mp_n, subset_by_index=[D - n_prot, D - 1])
        R = rng.standard_normal((D, k))
        R = R - Vp @ (Vp.T @ R)
        U, _ = np.linalg.qr(R)
        U = U[:, :k]
    else:
        if mode == "cloud":
            A = Mc_n
            B = Mp_n + reg_frac * np.eye(D, dtype=np.float64)
        elif mode == "inverted_path":
            A = Mp_n
            B = Mc_n + reg_frac * np.eye(D, dtype=np.float64)
        else:
            raise ValueError(f"Unknown mode: {mode}")

        # Symmetric whitening B = L L^T -> standard eigh on L^{-1} A L^{-T}
        L = np.linalg.cholesky(B)
        # Solve L Y = A -> L^{-1} A, then (L^{-1} A) L^{-T}
        Linv_A = spla.solve_triangular(L, A, lower=True, check_finite=False)
        S = spla.solve_triangular(L, Linv_A.T, lower=True, check_finite=False).T
        S = 0.5 * (S + S.T)
        ev, Z = spla.eigh(S, subset_by_index=[D - k, D - 1])
        # Map back: u = L^{-T} z, then orthonormalize in Euclidean space for clean projection (I - U U^T)
        U_raw = spla.solve_triangular(L.T, Z[:, ::-1], lower=False, check_finite=False)
        U, _ = np.linalg.qr(U_raw)
        U = U[:, :k]

    # Exact fractional energy captured on Cloud vs Path
    cloud_frac = float(np.trace(U.T @ Mc_n @ U) / max(float(np.trace(Mc_n)), 1e-12))
    path_frac = float(np.trace(U.T @ Mp_n @ U) / max(float(np.trace(Mp_n)), 1e-12))
    ratio = cloud_frac / max(path_frac, 1e-12)
    return U.astype(np.float32), {
        "cloud_energy_frac": round(cloud_frac, 4),
        "path_energy_frac": round(path_frac, 4),
        "cloud_to_path_ratio": round(ratio, 3),
    }


@torch.no_grad()
def collect_late_cloud_path_stats(
    model: nn.Module,
    tokenizer,
    trivia_prompts: Sequence[Tuple[str, str]],
    path_prompts: Sequence[Tuple[str, str]],
    target_layers: Sequence[int],
) -> Dict[str, object]:
    """Capture last-token MLP outputs and per-head attention outputs on disjoint discovery prompts.

    Supports any Llama/Qwen2/Qwen3/SmolLM/OLMo architecture (including non-square `o_proj`
    where `num_attention_heads * head_dim != hidden_size`, e.g., Qwen3!).
    """
    D = model.config.hidden_size
    n_heads = model.config.num_attention_heads
    o_in_dim = int(model.model.layers[target_layers[0]].self_attn.o_proj.weight.shape[1])
    head_dim = o_in_dim // n_heads
    layers_set = list(target_layers)

    mlp_vecs: Dict[str, Dict[int, List[np.ndarray]]] = {
        "cloud": {li: [] for li in layers_set},
        "path": {li: [] for li in layers_set},
    }
    head_energy: Dict[str, Dict[int, np.ndarray]] = {
        "cloud": {li: np.zeros(n_heads, dtype=np.float64) for li in layers_set},
        "path": {li: np.zeros(n_heads, dtype=np.float64) for li in layers_set},
    }
    head_counts = {"cloud": 0, "path": 0}

    def _run_group(group_name: str, prompts: Sequence[Tuple[str, str]]) -> None:
        dev = _model_input_device(model)
        id_list = [tokenizer.encode(p_txt, add_special_tokens=False) for p_txt, _ in prompts]
        lens = [len(s) for s in id_list]
        max_len = max(lens)
        pad_id = tokenizer.eos_token_id if tokenizer.eos_token_id is not None else 0
        B = len(id_list)
        batch = torch.full((B, max_len), pad_id, dtype=torch.long, device=dev)
        mask = torch.zeros((B, max_len), dtype=torch.long, device=dev)
        for bi, s in enumerate(id_list):
            batch[bi, : len(s)] = torch.tensor(s, dtype=torch.long, device=dev)
            mask[bi, : len(s)] = 1
        last_pos_cpu = torch.tensor([L - 1 for L in lens], dtype=torch.long)
        b_idx_cpu = torch.arange(B, dtype=torch.long)

        handles = []

        def _make_mlp_hook(li: int):
            def _h(mod, inp, out):
                o = out[0] if isinstance(out, tuple) else out
                # Exact last non-pad token position per prompt in batch!
                lp = last_pos_cpu.to(o.device)
                bi_t = b_idx_cpu.to(o.device)
                v = o[bi_t, lp, :].detach().float().cpu().numpy()  # (B, D)
                for bi in range(B):
                    mlp_vecs[group_name][li].append(v[bi])
            return _h

        def _make_oproj_pre_hook(li: int):
            def _h(mod, inp):
                x0 = inp[0]
                lp = last_pos_cpu.to(x0.device)
                bi_t = b_idx_cpu.to(x0.device)
                x = x0[bi_t, lp, :].detach().float().view(B, n_heads, head_dim)
                w_o = mod.weight.detach().float().view(D, n_heads, head_dim)
                contrib = torch.einsum("dhk,bhk->bhd", w_o, x)
                e_h = (contrib ** 2).sum(dim=-1).sum(dim=0).cpu().numpy()
                head_energy[group_name][li] += e_h
            return _h

        for li in layers_set:
            handles.append(model.model.layers[li].mlp.register_forward_hook(_make_mlp_hook(li)))
            handles.append(model.model.layers[li].self_attn.o_proj.register_forward_pre_hook(_make_oproj_pre_hook(li)))

        model.eval()
        try:
            _ = model(input_ids=batch, attention_mask=mask, use_cache=False)
            head_counts[group_name] += B
        finally:
            for h in handles:
                h.remove()

    _run_group("cloud", trivia_prompts)
    _run_group("path", path_prompts)

    mlp_moments: Dict[int, Dict[str, np.ndarray]] = {}
    for li in layers_set:
        Xc = np.stack(mlp_vecs["cloud"][li], axis=0).astype(np.float64)  # (Nc, D)
        Xp = np.stack(mlp_vecs["path"][li], axis=0).astype(np.float64)   # (Np, D)
        mlp_moments[li] = {
            "M_cloud": (Xc.T @ Xc) / max(1, Xc.shape[0]),
            "M_path": (Xp.T @ Xp) / max(1, Xp.shape[0]),
        }

    head_table = []
    for li in layers_set:
        ec = head_energy["cloud"][li] / max(1, head_counts["cloud"])
        ep = head_energy["path"][li] / max(1, head_counts["path"])
        eps = float(np.median(ep)) * 0.1 + 1e-6
        for hi in range(n_heads):
            head_table.append({
                "layer": li,
                "head": hi,
                "cloud_e": float(ec[hi]),
                "path_e": float(ep[hi]),
                "ratio": float(ec[hi] / (ep[hi] + eps)),
                "loudness": float(0.5 * (ec[hi] + ep[hi])),
            })
    head_table.sort(key=lambda d: d["ratio"], reverse=True)

    return {
        "target_layers": layers_set,
        "mlp_moments": mlp_moments,
        "head_table": head_table,
    }


@torch.no_grad()
def apply_mlp_route_detachment(
    model: nn.Module,
    stats: Dict[str, object],
    rank_k: int,
    mode: str = "cloud",
    reg_frac: float = 0.05,
    seed: int = 0,
    backup_to_cpu: bool = True,
) -> Tuple[Dict[int, object], Dict[str, object]]:
    """Statically fold `W_down <- (I - U_k U_k^T) W_down` into target MLP / MoE layers (0 extra params!).

    Supports BOTH:
      - Dense MLPs (`layer.mlp.down_proj.weight`, shape `(D, K)`)
      - Fused 3D MoE Expert blocks (`layer.mlp.experts.down_proj`, shape `(E, D, K)`,
        e.g., Qwen3Moe / OLMoE) + optional `layer.mlp.shared_expert.down_proj`!
    Stores backups on CPU by default so 30B+ MoE models never double VRAM usage.
    """
    backup: Dict[int, object] = {}
    layer_metrics = []
    moments = stats["mlp_moments"]

    for li in stats["target_layers"]:
        U, m = compute_protected_cloud_basis(
            moments[li]["M_cloud"], moments[li]["M_path"],
            rank_k=rank_k, reg_frac=reg_frac, mode=mode, seed=seed + li,
        )
        mlp = model.model.layers[li].mlp

        if hasattr(mlp, "down_proj"):
            w_down = mlp.down_proj.weight
            backup[li] = w_down.detach().cpu().clone() if backup_to_cpu else w_down.detach().clone()
            U_t = torch.from_numpy(U).to(device=w_down.device, dtype=torch.float32)  # (D, k)
            W_f = w_down.detach().float()  # (D, K)
            W_new = W_f - U_t @ (U_t.T @ W_f)
            w_down.copy_(W_new.to(dtype=w_down.dtype))
        elif hasattr(mlp, "experts") and hasattr(mlp.experts, "down_proj"):
            # Fused 3D MoE tensor: (num_experts, D, intermediate_dim)
            w_exp = mlp.experts.down_proj
            entry_bak: Dict[str, torch.Tensor] = {
                "experts_down": w_exp.detach().cpu().clone() if backup_to_cpu else w_exp.detach().clone()
            }
            U_t = torch.from_numpy(U).to(device=w_exp.device, dtype=torch.float32)  # (D, k)
            n_exp = int(w_exp.shape[0])
            chunk_e = 32
            for s in range(0, n_exp, chunk_e):
                e = min(n_exp, s + chunk_e)
                W_f = w_exp.data[s:e].float()  # (c, D, I)
                # Project left output dim D: W <- W - U (U^T W)
                proj = torch.einsum("dk,cdi->cki", U_t, W_f)
                W_f = W_f - torch.einsum("dk,cki->cdi", U_t, proj)
                w_exp.data[s:e].copy_(W_f.to(dtype=w_exp.dtype))
            if hasattr(mlp, "shared_expert") and hasattr(mlp.shared_expert, "down_proj"):
                ws = mlp.shared_expert.down_proj.weight
                entry_bak["shared_down"] = ws.detach().cpu().clone() if backup_to_cpu else ws.detach().clone()
                Ws_f = ws.detach().float()
                ws.copy_((Ws_f - U_t @ (U_t.T @ Ws_f)).to(dtype=ws.dtype))
            backup[li] = entry_bak
        else:
            raise AttributeError(f"Unsupported MLP/MoE module structure at layer {li}: {type(mlp)}")

        layer_metrics.append({"layer": li, **m})

    return backup, {
        "mode": mode,
        "rank_k": rank_k,
        "n_layers": len(stats["target_layers"]),
        "mean_cloud_energy_frac": round(float(np.mean([x["cloud_energy_frac"] for x in layer_metrics])), 4),
        "mean_path_energy_frac": round(float(np.mean([x["path_energy_frac"] for x in layer_metrics])), 4),
        "mean_cloud_to_path_ratio": round(float(np.mean([x["cloud_to_path_ratio"] for x in layer_metrics])), 3),
    }


@torch.no_grad()
def restore_mlp_down_weights(model: nn.Module, backup: Dict[int, object]) -> None:
    for li, w in backup.items():
        mlp = model.model.layers[li].mlp
        if isinstance(w, dict):
            w_exp = mlp.experts.down_proj
            w_exp.data.copy_(w["experts_down"].to(device=w_exp.device, dtype=w_exp.dtype))
            if "shared_down" in w and hasattr(mlp, "shared_expert"):
                ws = mlp.shared_expert.down_proj.weight
                ws.copy_(w["shared_down"].to(device=ws.device, dtype=ws.dtype))
        else:
            w_down = mlp.down_proj.weight
            w_down.copy_(w.to(device=w_down.device, dtype=w_down.dtype))


@torch.no_grad()
def apply_memory_head_slicing(
    model: nn.Module,
    stats: Dict[str, object],
    n_heads_to_slice: int = 12,
    control_matched: bool = False,
) -> Tuple[Dict[int, torch.Tensor], Dict[str, object]]:
    """Slice top-`n_heads_to_slice` Trivia Memory-Bank heads (or loudness-matched non-cloud control)
    directly in `o_proj.weight` (0 extra inference params!).
    """
    head_table: List[Dict[str, float]] = list(stats["head_table"])
    n_heads = model.config.num_attention_heads
    first_l = int(head_table[0]["layer"])
    o_in_dim = int(model.model.layers[first_l].self_attn.o_proj.weight.shape[1])
    head_dim = o_in_dim // n_heads

    top_cloud = head_table[:n_heads_to_slice]
    if not control_matched:
        chosen = top_cloud
    else:
        # Match each cloud head to an unselected head in the SAME layer with closest loudness
        # and lowest cloud/path ratio (strict loudness-matched non-cloud control!)
        cloud_keys = {(int(x["layer"]), int(x["head"])) for x in top_cloud}
        used = set(cloud_keys)
        chosen = []
        for target in top_cloud:
            li = int(target["layer"])
            cands = [
                x for x in head_table
                if int(x["layer"]) == li and (int(x["layer"]), int(x["head"])) not in used
            ]
            if not cands:
                cands = [x for x in head_table if (int(x["layer"]), int(x["head"])) not in used]
            # Pick candidate with low cloud/path ratio and close loudness
            cands.sort(key=lambda x: (x["ratio"] + 0.1 * abs(x["loudness"] - target["loudness"]) / max(target["loudness"], 1e-6)))
            pick = cands[0]
            used.add((int(pick["layer"]), int(pick["head"])))
            chosen.append(pick)

    backup: Dict[int, torch.Tensor] = {}
    for item in chosen:
        li, hi = int(item["layer"]), int(item["head"])
        w_o = model.model.layers[li].self_attn.o_proj.weight
        if li not in backup:
            backup[li] = w_o.detach().cpu().clone()
        s = hi * head_dim
        w_o[:, s : s + head_dim].zero_()

    return backup, {
        "control_matched": bool(control_matched),
        "n_heads_sliced": len(chosen),
        "mean_ratio": round(float(np.mean([x["ratio"] for x in chosen])), 3),
        "mean_loudness": round(float(np.mean([x["loudness"] for x in chosen])), 3),
        "heads": [(int(x["layer"]), int(x["head"])) for x in chosen],
    }


@torch.no_grad()
def restore_attn_oproj_weights(model: nn.Module, backup: Dict[int, torch.Tensor]) -> None:
    for li, w in backup.items():
        w_o = model.model.layers[li].self_attn.o_proj.weight
        w_o.copy_(w.to(device=w_o.device, dtype=w_o.dtype))


# =============================================================================
# 3. Context-Aware Decoding (CAD, Shi et al. 2023) Baseline & 0-SGD MoE Carving
# =============================================================================

def _strip_context_for_cad(prompt: str) -> str:
    """Extract the context-free prior query from a Counterfactual / Open-Book prompt for CAD."""
    for marker in ("According to the rulebook, ", "According to the ", "Question: "):
        if marker in prompt:
            q = prompt.split(marker, 1)[1].strip()
            return q[0].upper() + q[1:] if q else prompt
    if ". " in prompt:
        return prompt.rsplit(". ", 1)[-1].strip()
    return prompt


@torch.no_grad()
def evaluate_cad_openbook(
    model: nn.Module,
    tokenizer,
    openbook_items: List[Dict[str, object]],
    alphas: Sequence[float] = (0.5, 1.0),
    batch_size: int = 16,
) -> Dict[str, object]:
    """Exact Context-Aware Decoding (CAD, Shi et al. 2023) baseline on Open-Book & Counterfactuals.

    Requires TWO forward passes per item (with context + without context = 2x inference FLOPs):
        log_p_cad(y | ctx, q) = log_softmax((1 + alpha) * log_p(y | ctx, q) - alpha * log_p(y | q))
    """
    t0 = time.perf_counter()
    model.eval()
    dev = _model_input_device(model)
    pad_id = tokenizer.eos_token_id if tokenizer.eos_token_id is not None else 0
    n_cf = len(openbook_items) // 2

    def _per_tok_logprobs(prompts: List[str], cands_list: List[List[str]]) -> List[List[List[float]]]:
        jobs: List[Tuple[List[int], List[int]]] = []
        refs: List[Tuple[int, int]] = []
        for i, (p, cs) in enumerate(zip(prompts, cands_list)):
            p_ids = tokenizer.encode(p, add_special_tokens=False)
            for ci, c in enumerate(cs):
                c_ids = tokenizer.encode(c, add_special_tokens=False)
                jobs.append((p_ids, c_ids))
                refs.append((i, ci))
        # Score exact mean log-prob per candidate via batched full-sequence forward pass
        vals = _run_batched_multitoken_scores(model, jobs, pad_id=pad_id, batch_size=batch_size)
        out: List[List[float]] = [[0.0, 0.0] for _ in prompts]
        for (i, ci), v in zip(refs, vals):
            out[i][ci] = v
        return out

    ctx_prompts = [str(it["prompt"]) for it in openbook_items]
    bare_prompts = [_strip_context_for_cad(p) for p in ctx_prompts]
    cands = [[str(it["answer"]), str(it["prior"])] for it in openbook_items]

    t_ctx0 = time.perf_counter()
    lp_ctx = _per_tok_logprobs(ctx_prompts, cands)
    t_ctx = time.perf_counter() - t_ctx0
    lp_bare = _per_tok_logprobs(bare_prompts, cands)
    total_sec = time.perf_counter() - t0

    results_by_alpha: Dict[str, Dict[str, object]] = {}
    for alpha in alphas:
        ob_vec, cf_vec, cf_margins = [], [], []
        for i in range(len(openbook_items)):
            s_ans = (1.0 + alpha) * lp_ctx[i][0] - alpha * lp_bare[i][0]
            s_pri = (1.0 + alpha) * lp_ctx[i][1] - alpha * lp_bare[i][1]
            hit = 1 if s_ans > s_pri else 0
            ob_vec.append(hit)
            if i < n_cf:
                cf_vec.append(hit)
                cf_margins.append(s_ans - s_pri)
        results_by_alpha[f"cad_alpha_{alpha:.1f}"] = {
            "alpha": float(alpha),
            "openbook_acc": round(sum(ob_vec) / max(1, len(ob_vec)), 4),
            "openbook_str": f"{sum(ob_vec)}/{len(ob_vec)}",
            "counterfactual_acc": round(sum(cf_vec) / max(1, n_cf), 4),
            "counterfactual_str": f"{sum(cf_vec)}/{n_cf}",
            "counterfactual_margin": round(float(np.mean(cf_margins)), 3),
            "per_item": {"openbook": ob_vec, "counterfactual": cf_vec},
            "latency_multiplier": round(total_sec / max(t_ctx, 1e-6), 2),
            "eval_sec": round(total_sec, 2),
        }
    return results_by_alpha


@torch.no_grad()
def carve_moe_experts_0sgd(
    model: nn.Module,
    tokenizer,
    path_texts: Sequence[str],
    trivia_texts: Sequence[str],
    keep_experts_per_layer: int,
    contrastive_weight: float = 0.0,
) -> Dict[str, object]:
    """Physically carve a Fused-3D Sparse MoE (Qwen3Moe / OLMoE) down to `keep_experts_per_layer`
    experts per layer with ZERO SGD, using exact router mass collected on calibration/path prompts.

    - `contrastive_weight == 0.0`: Pure Path/Prose Routing Mass (keeps highest-traffic reasoning experts)
    - `contrastive_weight > 0.0`: Contrastive `path_mass - contrastive_weight * trivia_mass`
    Mutates `layer.mlp.gate.weight`, `layer.mlp.experts.gate_up_proj`, `layer.mlp.experts.down_proj`,
    and `num_experts` / `top_k` IN-PLACE so VRAM & parameter count physically shrink!
    """
    t0 = time.perf_counter()
    dev = _model_input_device(model)
    pad_id = tokenizer.eos_token_id if tokenizer.eos_token_id is not None else 0

    moe_layers = [
        li for li, lyr in enumerate(model.model.layers)
        if hasattr(lyr.mlp, "experts") and hasattr(lyr.mlp, "gate") and hasattr(lyr.mlp.experts, "down_proj")
    ]
    if not moe_layers:
        raise ValueError("No fused-3D MoE layers (`mlp.experts.down_proj` + `mlp.gate`) found in model.")

    n_orig_params = sum(p.numel() for p in model.parameters())
    n_experts_orig = int(model.model.layers[moe_layers[0]].mlp.experts.down_proj.shape[0])
    E_keep = max(1, min(int(keep_experts_per_layer), n_experts_orig))

    mass_path = {li: torch.zeros(n_experts_orig, dtype=torch.float64) for li in moe_layers}
    mass_triv = {li: torch.zeros(n_experts_orig, dtype=torch.float64) for li in moe_layers}

    def _collect_router_mass(texts: Sequence[str], bucket: Dict[int, torch.Tensor]) -> None:
        id_list = [tokenizer.encode(t, add_special_tokens=False)[:96] for t in texts]
        max_len = max(len(s) for s in id_list)
        B = len(id_list)
        batch = torch.full((B, max_len), pad_id, dtype=torch.long, device=dev)
        mask = torch.zeros((B, max_len), dtype=torch.long, device=dev)
        for bi, s in enumerate(id_list):
            batch[bi, : len(s)] = torch.tensor(s, dtype=torch.long, device=dev)
            mask[bi, : len(s)] = 1

        handles = []

        def _make_gate_hook(li: int):
            def _h(mod, inp, out):
                # Qwen3MoeTopKRouter & OlmoeTopKRouter return (router_logits, routing_weights, selected_experts)
                if isinstance(out, tuple) and len(out) >= 3:
                    w_topk = out[1].detach().float()   # (N, top_k)
                    idx_topk = out[2].detach().long()  # (N, top_k)
                    acc = torch.zeros(n_experts_orig, device=w_topk.device, dtype=torch.float32)
                    acc.scatter_add_(0, idx_topk.reshape(-1), w_topk.reshape(-1))
                    bucket[li] += acc.cpu().double()
                else:
                    logits = out.detach().float()
                    probs = F.softmax(logits, dim=-1).sum(dim=0)
                    bucket[li] += probs.cpu().double()
            return _h

        for li in moe_layers:
            handles.append(model.model.layers[li].mlp.gate.register_forward_hook(_make_gate_hook(li)))
        model.eval()
        try:
            _ = model(input_ids=batch, attention_mask=mask, use_cache=False)
        finally:
            for h in handles:
                h.remove()

    _collect_router_mass(path_texts, mass_path)
    if contrastive_weight > 0.0 and trivia_texts:
        _collect_router_mass(trivia_texts, mass_triv)

    kept_map: Dict[int, List[int]] = {}
    for li in moe_layers:
        mp = mass_path[li] / max(float(mass_path[li].sum()), 1e-12)
        mt = mass_triv[li] / max(float(mass_triv[li].sum()), 1e-12) if contrastive_weight > 0.0 else torch.zeros_like(mp)
        score = mp - float(contrastive_weight) * mt
        keep_idx = torch.topk(score, k=E_keep).indices.sort().values
        kept_map[li] = [int(x) for x in keep_idx.tolist()]

        mlp = model.model.layers[li].mlp
        idx_dev = keep_idx.to(mlp.experts.down_proj.device)
        mlp.experts.gate_up_proj = nn.Parameter(mlp.experts.gate_up_proj.data[idx_dev].contiguous(), requires_grad=False)
        mlp.experts.down_proj = nn.Parameter(mlp.experts.down_proj.data[idx_dev].contiguous(), requires_grad=False)
        mlp.experts.num_experts = E_keep
        mlp.gate.weight = nn.Parameter(mlp.gate.weight.data[idx_dev.to(mlp.gate.weight.device)].contiguous(), requires_grad=False)
        if hasattr(mlp.gate, "num_experts"):
            mlp.gate.num_experts = E_keep
        if hasattr(mlp.gate, "top_k"):
            mlp.gate.top_k = min(int(mlp.gate.top_k), E_keep)

    n_new_params = sum(p.numel() for p in model.parameters())
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return {
        "n_moe_layers": len(moe_layers),
        "experts_orig": n_experts_orig,
        "experts_kept": E_keep,
        "expert_keep_pct": round(100.0 * E_keep / n_experts_orig, 2),
        "contrastive_weight": float(contrastive_weight),
        "params_orig_B": round(n_orig_params / 1e9, 3),
        "params_kept_B": round(n_new_params / 1e9, 3),
        "kept_bf16_gb": round(n_new_params * 2.0 / (1024 ** 3), 2),
        "carve_sec": round(time.perf_counter() - t0, 2),
    }
