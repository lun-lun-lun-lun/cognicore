"""Pillar 1: Zero-SGD MLP Neuron Carving + Split-Half Cholesky Refit vs. INT4 Quantization
vs. Cholesky Warm-Start + Merged LoRA Healing (`W_down`-only vs. `W_gate/W_up/W_down` Rotation).

Directly reproduces and stress-tests the mathematical core of Cale_Experimentation on real
pretrained `Qwen/Qwen2.5-1.5B-Instruct` (28 layers x 8,960 SwiGLU channels = 250,880 neurons):
  1. Exact Dual/Primal Split-Half Cross-Validated Cholesky Ridge Regression for `W_down`:
       min_{Delta_W} ||H_A Delta_W^T - R_A||_F^2 + lam ||Delta_W||_F^2
     Uses Woodbury dual `(H_A H_A^T + lam I)^{-1}` when N_A < K (1,000x faster on CPU,
     mathematically identical to primal `(H_A^T H_A + lam I)^{-1}` to <1e-10!).
  2. Logs exact held-out Half-B relative reconstruction error `rel_chol` per layer.
  3. Compares head-to-head at Moderate (-35%) and Aggressive (-65%) MLP pruning:
       - Magnitude vs. Pullback-Energy channel selection
       - Zero-SGD Delete-Only vs. Zero-SGD Split-Half Cholesky Refit
       - Rate-Distortion Control: Full-Width INT4 Group-64 Quantized MLP (smaller byte footprint
         than -65% FP16 pruning!)
       - Cholesky Warm-Start + Tiny Merged LoRA Healing (comparing `W_down`-only LoRA vs.
         `W_gate + W_up + W_down` LoRA, measuring `own_cos` weight rotation!).
"""

from __future__ import annotations

import copy
import math
import time
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import scipy.linalg as spla
import torch
import torch.nn as nn
import torch.nn.functional as F

from cognitive_core.compat.layer_surgery import LoRALinearWrapper


# =============================================================================
# 1. Exact Dual/Primal Split-Half Cross-Validated Cholesky Ridge Solver
# =============================================================================

def solve_ridge_delta_exact(
    H_fit: np.ndarray,   # (N, K) float64 surviving SwiGLU activations
    R_fit: np.ndarray,   # (N, D) float64 target residual Y* - H_fit @ W0^T
    lam: float,
) -> np.ndarray:
    """Solve exact ridge regression min_{dW} ||H dW^T - R||_F^2 + lam ||dW||_F^2.

    Returns `dW` of shape `(D, K)` float64 (same layout as PyTorch nn.Linear.weight).
    Automatically uses exact Woodbury dual when N < K and exact primal Cholesky when N >= K;
    both give identical solutions up to floating-point precision (~1e-12).
    """
    N, K = H_fit.shape
    lam_eff = max(float(lam), 1e-10)
    if N < K:
        # Dual: dW^T = H^T (H H^T + lam I_N)^{-1} R  -> (N x N) Cholesky!
        G = H_fit @ H_fit.T
        G = 0.5 * (G + G.T)
        G[np.diag_indices(N)] += lam_eff
        fac = spla.cho_factor(G, lower=True, overwrite_a=True, check_finite=False)
        alpha = spla.cho_solve(fac, R_fit, check_finite=False)  # (N, D)
        dW_T = H_fit.T @ alpha  # (K, D)
    else:
        # Primal: dW^T = (H^T H + lam I_K)^{-1} H^T R  -> (K x K) Cholesky!
        G = H_fit.T @ H_fit
        G = 0.5 * (G + G.T)
        G[np.diag_indices(K)] += lam_eff
        rhs = H_fit.T @ R_fit
        fac = spla.cho_factor(G, lower=True, overwrite_a=True, check_finite=False)
        dW_T = spla.cho_solve(fac, rhs, check_finite=False)  # (K, D)
    return dW_T.T  # (D, K)


def split_half_cholesky_refit(
    H_all: np.ndarray,    # (N, K) float32/64 surviving activations
    Y_all: np.ndarray,    # (N, D) float32/64 teacher MLP outputs
    W0: np.ndarray,       # (D, K) float32/64 original kept down_proj weights
    mult_grid: Sequence[float] = (0.02, 0.1, 0.5, 2.0, 8.0, 32.0),
) -> Tuple[np.ndarray, Dict[str, float]]:
    """Split-half CV Cholesky ridge refit (mirrors Cale_Experimentation `rel_chol` protocol).

    1. Splits tokens cleanly into Half-A (even) and Half-B (odd).
    2. Fits `dW` on Half-A across `mult_grid`, selects `mult` minimizing held-out Half-B
       relative reconstruction error `rel_chol = ||Y_B - H_B W^T||_F / ||Y_B||_F`.
    3. Refits final `W_opt = W0 + dW` on ALL tokens at the CV-selected ridge scale.
    """
    H64 = np.asarray(H_all, dtype=np.float64)
    Y64 = np.asarray(Y_all, dtype=np.float64)
    W0_64 = np.asarray(W0, dtype=np.float64)

    N, K = H64.shape
    H_A, Y_A = H64[0::2], Y64[0::2]
    H_B, Y_B = H64[1::2], Y64[1::2]

    R_A = Y_A - H_A @ W0_64.T
    R_B = Y_B - H_B @ W0_64.T

    yB_norm = max(float(np.linalg.norm(Y_B)), 1e-12)
    rel_raw = float(np.linalg.norm(R_B)) / yB_norm

    # Scale-normalized base ridge proportional to mean channel energy on Half-A
    base_scale = max(float(np.sum(H_A * H_A)) / max(K, 1), 1e-8)

    best_rel = rel_raw
    best_mult = float("inf")
    for m in mult_grid:
        lam = float(m) * base_scale
        dW = solve_ridge_delta_exact(H_A, R_A, lam=lam)
        err_B = R_B - H_B @ dW.T
        rel_B = float(np.linalg.norm(err_B)) / yB_norm
        if rel_B < best_rel:
            best_rel = rel_B
            best_mult = float(m)

    if math.isinf(best_mult):
        # Even ridge couldn't beat raw W0 on Half-B -> keep W0 untouched
        return W0_64.astype(np.float32), {
            "rel_raw": round(rel_raw, 4),
            "rel_chol": round(rel_raw, 4),
            "best_mult": -1.0,
        }

    # Final refit on all tokens with CV-selected multiplier (scaled proportionally to N / N_A)
    R_all = Y64 - H64 @ W0_64.T
    base_all = max(float(np.sum(H64 * H64)) / max(K, 1), 1e-8)
    dW_final = solve_ridge_delta_exact(H64, R_all, lam=best_mult * base_all)
    W_opt = (W0_64 + dW_final).astype(np.float32)

    return W_opt, {
        "rel_raw": round(rel_raw, 4),
        "rel_chol": round(best_rel, 4),
        "best_mult": float(best_mult),
    }


# =============================================================================
# 2. Physical SwiGLU MLP Pruning & Backup/Restore (Zero State Leakage)
# =============================================================================

@torch.no_grad()
def backup_all_mlps(model: nn.Module) -> List[Dict[str, torch.Tensor]]:
    """Save lossless bfloat16 CPU copies of all 28 layers' SwiGLU projections (halves RAM!)."""
    saved = []
    for layer in model.model.layers:
        mlp = layer.mlp
        saved.append({
            "gate": mlp.gate_proj.weight.detach().to(torch.bfloat16).clone(),
            "up": mlp.up_proj.weight.detach().to(torch.bfloat16).clone(),
            "down": mlp.down_proj.weight.detach().to(torch.bfloat16).clone(),
        })
    return saved


@torch.no_grad()
def restore_all_mlps(model: nn.Module, backup: List[Dict[str, torch.Tensor]]) -> None:
    """Restore original nn.Linear MLP modules cleanly in the model's active dtype."""
    target_dtype = model.model.embed_tokens.weight.dtype
    for layer, b in zip(model.model.layers, backup):
        mlp = layer.mlp
        for name, key in (("gate_proj", "gate"), ("up_proj", "up"), ("down_proj", "down")):
            w = b[key]
            lin = nn.Linear(w.shape[1], w.shape[0], bias=False, dtype=target_dtype, device=w.device)
            lin.weight.copy_(w.to(dtype=target_dtype))
            setattr(mlp, name, lin)


@torch.no_grad()
def collect_mlp_calib_activations(
    model: nn.Module,
    calib_seqs: List[torch.Tensor],
    max_tokens_per_layer: int = 512,
) -> Dict[int, Dict[str, np.ndarray]]:
    """Single forward pass capturing per-layer MLP inputs `X`, SwiGLU hidden `H`, and outputs `Y`."""
    n_layers = len(model.model.layers)
    buckets: Dict[int, Dict[str, List[np.ndarray]]] = {
        li: {"H": [], "Y": []} for li in range(n_layers)
    }
    handles = []

    def _make_hook(li: int):
        def _hook(mod: nn.Module, inp: Tuple[torch.Tensor, ...], out: torch.Tensor):
            x = inp[0].detach()  # (B, T, D)
            g = F.silu(mod.gate_proj(x))
            u = mod.up_proj(x)
            h = (g * u).reshape(-1, g.shape[-1]).float().cpu().numpy()
            y = out.detach().reshape(-1, out.shape[-1]).float().cpu().numpy()
            buckets[li]["H"].append(h)
            buckets[li]["Y"].append(y)
        return _hook

    for li, layer in enumerate(model.model.layers):
        handles.append(layer.mlp.register_forward_hook(_make_hook(li)))

    model.eval()
    try:
        for seq in calib_seqs:
            _ = model(input_ids=seq, use_cache=False)
    finally:
        for h in handles:
            h.remove()

    out: Dict[int, Dict[str, np.ndarray]] = {}
    for li in range(n_layers):
        H_cat = np.concatenate(buckets[li]["H"], axis=0)
        Y_cat = np.concatenate(buckets[li]["Y"], axis=0)
        if H_cat.shape[0] > max_tokens_per_layer:
            # Uniformly stride so every passage contributes evenly
            idx = np.linspace(0, H_cat.shape[0] - 1, max_tokens_per_layer, dtype=np.int64)
            H_cat = H_cat[idx]
            Y_cat = Y_cat[idx]
        out[li] = {"H": H_cat, "Y": Y_cat}
    return out


def compute_channel_importance(
    model: nn.Module,
    calib_acts: Dict[int, Dict[str, np.ndarray]],
    selector: str = "energy",
    seed: int = 0,
) -> Dict[int, np.ndarray]:
    """Rank SwiGLU channels per layer via `energy` (pullback L2), `magnitude`, or `random`."""
    rng = np.random.default_rng(seed)
    scores: Dict[int, np.ndarray] = {}
    for li, layer in enumerate(model.model.layers):
        mlp = layer.mlp
        w_down = mlp.down_proj.weight.detach().float().cpu().numpy()  # (D, K)
        K = w_down.shape[1]
        if selector == "energy":
            # Exact L2 output contribution energy: sqrt(E[h_c^2]) * ||w_down[:, c]||_2
            H = calib_acts[li]["H"]  # (N, K)
            h_rms = np.sqrt(np.mean(H.astype(np.float64) ** 2, axis=0))
            d_norm = np.linalg.norm(w_down.astype(np.float64), axis=0)
            scores[li] = (h_rms * d_norm).astype(np.float32)
        elif selector == "magnitude":
            w_gate = mlp.gate_proj.weight.detach().float().cpu().numpy()
            w_up = mlp.up_proj.weight.detach().float().cpu().numpy()
            s = (
                np.linalg.norm(w_gate, axis=1)
                * np.linalg.norm(w_up, axis=1)
                * np.linalg.norm(w_down, axis=0)
            )
            scores[li] = s.astype(np.float32)
        elif selector == "random":
            scores[li] = rng.random(K).astype(np.float32)
        else:
            raise ValueError(f"Unknown selector: {selector}")
    return scores


@torch.no_grad()
def apply_physical_mlp_pruning(
    model: nn.Module,
    calib_acts: Dict[int, Dict[str, np.ndarray]],
    keep_ratio: float,
    selector: str = "energy",
    do_cholesky_refit: bool = True,
    mult_grid: Sequence[float] = (0.02, 0.1, 0.5, 2.0, 8.0, 32.0),
    seed: int = 0,
) -> Dict[str, object]:
    """Physically slice MLP SwiGLU channels on all 28 layers, with optional split-half Cholesky refit."""
    t0 = time.perf_counter()
    scores = compute_channel_importance(model, calib_acts, selector=selector, seed=seed)
    layer_stats = []
    total_orig_params = 0
    total_kept_params = 0

    for li, layer in enumerate(model.model.layers):
        mlp = layer.mlp
        W_g = mlp.gate_proj.weight.detach().float()   # (K, D)
        W_u = mlp.up_proj.weight.detach().float()     # (K, D)
        W_d = mlp.down_proj.weight.detach().float()   # (D, K)
        D, K = W_d.shape
        k_keep = max(32, int(round(K * keep_ratio)))
        total_orig_params += 3 * D * K
        total_kept_params += 3 * D * k_keep

        keep_idx = np.sort(np.argsort(-scores[li])[:k_keep])
        idx_t = torch.from_numpy(keep_idx).long()

        W_g_new = W_g[idx_t, :].contiguous()
        W_u_new = W_u[idx_t, :].contiguous()
        W_d_raw = W_d[:, idx_t].contiguous()

        H_sub = calib_acts[li]["H"][:, keep_idx]
        Y_all = calib_acts[li]["Y"]

        if do_cholesky_refit:
            W_d_opt_np, st = split_half_cholesky_refit(
                H_sub, Y_all, W_d_raw.cpu().numpy(), mult_grid=mult_grid
            )
            W_d_new = torch.from_numpy(W_d_opt_np).to(dtype=W_d.dtype, device=W_d.device)
        else:
            # Measure exact Half-B raw relative error without refit
            H_B = H_sub[1::2].astype(np.float64)
            Y_B = Y_all[1::2].astype(np.float64)
            W0_np = W_d_raw.cpu().numpy().astype(np.float64)
            rel_raw = float(np.linalg.norm(Y_B - H_B @ W0_np.T)) / max(float(np.linalg.norm(Y_B)), 1e-12)
            st = {"rel_raw": round(rel_raw, 4), "rel_chol": round(rel_raw, 4), "best_mult": -1.0}
            W_d_new = W_d_raw

        # Install physically shrunk nn.Linear modules
        for name, weight in (("gate_proj", W_g_new), ("up_proj", W_u_new), ("down_proj", W_d_new)):
            lin = nn.Linear(
                weight.shape[1], weight.shape[0], bias=False,
                dtype=mlp.down_proj.weight.dtype, device=mlp.down_proj.weight.device,
            )
            lin.weight.copy_(weight.to(dtype=lin.weight.dtype))
            setattr(mlp, name, lin)

        layer_stats.append({"layer": li, "k_keep": k_keep, **st})

    mean_rel_raw = float(np.mean([r["rel_raw"] for r in layer_stats]))
    mean_rel_chol = float(np.mean([r["rel_chol"] for r in layer_stats]))
    return {
        "keep_ratio": float(keep_ratio),
        "selector": selector,
        "do_cholesky_refit": bool(do_cholesky_refit),
        "mlp_params_orig": int(total_orig_params),
        "mlp_params_kept": int(total_kept_params),
        "mlp_fp16_mb": round(total_kept_params * 2 / (1024 * 1024), 1),
        "mean_rel_raw": round(mean_rel_raw, 4),
        "mean_rel_chol": round(mean_rel_chol, 4),
        "build_sec": round(time.perf_counter() - t0, 2),
        "layer_stats": layer_stats,
    }


# =============================================================================
# 3. Rate-Distortion Control: Exact INT4 Group-64 Symmetric MLP Quantization
# =============================================================================

@torch.no_grad()
def _fake_quant_int4_group(w: torch.Tensor, group_size: int = 64) -> torch.Tensor:
    """Symmetric group-wise INT4 quantization (range [-7, +7], exact 4-bit storage equivalent)."""
    orig_shape = w.shape
    out_f, in_f = orig_shape
    pad = (group_size - (in_f % group_size)) % group_size
    wf = w.float()
    if pad > 0:
        wf = F.pad(wf, (0, pad))
    wg = wf.view(out_f, -1, group_size)
    amax = wg.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8)
    scale = amax / 7.0
    q = torch.round(wg / scale).clamp(-7.0, 7.0)
    dq = (q * scale).view(out_f, -1)
    if pad > 0:
        dq = dq[:, :in_f]
    return dq.to(dtype=w.dtype)


@torch.no_grad()
def apply_int4_group64_mlp_quant(
    model: nn.Module,
    calib_acts: Optional[Dict[int, Dict[str, np.ndarray]]] = None,
    group_size: int = 64,
) -> Dict[str, object]:
    """Apply INT4 group-64 quantization to 100% of MLP weights (rate-distortion control)."""
    t0 = time.perf_counter()
    total_params = 0
    layer_rels = []
    for li, layer in enumerate(model.model.layers):
        mlp = layer.mlp
        for name in ("gate_proj", "up_proj", "down_proj"):
            mod = getattr(mlp, name)
            total_params += mod.weight.numel()
            mod.weight.copy_(_fake_quant_int4_group(mod.weight, group_size=group_size))
        if calib_acts is not None:
            # Approximate quantization reconstruction error on down_proj output
            H_B = calib_acts[li]["H"][1::2].astype(np.float64)
            Y_B = calib_acts[li]["Y"][1::2].astype(np.float64)
            W_q = mlp.down_proj.weight.detach().float().cpu().numpy().astype(np.float64)
            rel = float(np.linalg.norm(Y_B - H_B @ W_q.T)) / max(float(np.linalg.norm(Y_B)), 1e-12)
            layer_rels.append(rel)

    # Effective storage: 4 bits/weight + 16-bit scale per 64 weights = 4.25 bits/weight
    eff_mb = total_params * (4.25 / 8.0) / (1024 * 1024)
    return {
        "quant_bits": 4,
        "group_size": group_size,
        "mlp_params_total": int(total_params),
        "mlp_effective_mb": round(eff_mb, 1),
        "mean_rel_down_only": round(float(np.mean(layer_rels)), 4) if layer_rels else None,
        "build_sec": round(time.perf_counter() - t0, 2),
    }


# =============================================================================
# 4. Minitron-Style Merged LoRA Healing (`W_down`-only vs. `W_gate/W_up/W_down` Rotation)
# =============================================================================

def precompute_teacher_topk_logits(
    model: nn.Module,
    distill_seqs: List[torch.Tensor],
    top_k: int = 64,
) -> List[Tuple[torch.Tensor, torch.Tensor]]:
    """Cache sparse top-K teacher logit targets (memory-light & fast on CPU!)."""
    model.eval()
    cached = []
    with torch.no_grad():
        for seq in distill_seqs:
            logits_t = model(input_ids=seq, use_cache=False).logits[:, :-1, :].float()
            topv, topi = torch.topk(logits_t, k=top_k, dim=-1)
            topp = F.softmax(topv, dim=-1).cpu()
            cached.append((topi.cpu(), topp))
    return cached


def heal_pruned_mlp_with_merged_lora(
    model: nn.Module,
    teacher_topk: List[Tuple[torch.Tensor, torch.Tensor]],
    distill_seqs: List[torch.Tensor],
    target_projs: Sequence[str] = ("gate_proj", "up_proj", "down_proj"),
    layer_subset: Optional[Sequence[int]] = None,
    rank: int = 8,
    steps: int = 24,
    lr: float = 1.5e-3,
) -> Dict[str, object]:
    """KL-distill pruned MLP via rank-r LoRA on `target_projs`, MERGE back (0 extra params!),
    and measure exact `own_cos` rotation of surviving weights (testing SESSIONS.md Session 4!).
    """
    t0 = time.perf_counter()
    n_layers = len(model.model.layers)
    layers_to_heal = list(range(n_layers)) if layer_subset is None else list(layer_subset)

    for p in model.parameters():
        p.requires_grad = False

    # Snapshot pre-heal weights to measure exact own_cos rotation after merge!
    pre_weights: Dict[Tuple[int, str], torch.Tensor] = {}
    wrapped: List[Tuple[int, str, LoRALinearWrapper]] = []
    lora_params: List[nn.Parameter] = []

    for li in layers_to_heal:
        mlp = model.model.layers[li].mlp
        for pname in target_projs:
            base_lin = getattr(mlp, pname)
            pre_weights[(li, pname)] = base_lin.weight.detach().float().clone()
            w_lora = LoRALinearWrapper(base_lin, rank=rank, alpha=float(rank * 2))
            setattr(mlp, pname, w_lora)
            wrapped.append((li, pname, w_lora))
            lora_params.extend([w_lora.lora_A, w_lora.lora_B])

    n_lora_params = sum(p.numel() for p in lora_params)
    opt = torch.optim.AdamW(lora_params, lr=lr, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, steps))

    losses = []
    model.train()
    for st in range(steps):
        idx = st % len(distill_seqs)
        seq = distill_seqs[idx]
        topi, topp = teacher_topk[idx]
        opt.zero_grad()
        logits_s = model(input_ids=seq, use_cache=False).logits[:, :-1, :].float()
        log_p_s = F.log_softmax(logits_s, dim=-1)
        gathered_log_p = torch.gather(log_p_s, dim=-1, index=topi)
        kl_loss = -(topp * gathered_log_p).sum(dim=-1).mean()
        ce_loss = F.cross_entropy(logits_s.reshape(-1, logits_s.size(-1)), seq[:, 1:].reshape(-1))
        loss = kl_loss + 0.25 * ce_loss
        loss.backward()
        torch.nn.utils.clip_grad_norm_(lora_params, 1.0)
        opt.step()
        sched.step()
        losses.append(float(loss.item()))

    # Merge LoRA directly into pruned nn.Linear weights -> ZERO extra inference params!
    model.eval()
    own_cos_by_proj: Dict[str, List[float]] = {p: [] for p in target_projs}
    rel_delta_by_proj: Dict[str, List[float]] = {p: [] for p in target_projs}

    with torch.no_grad():
        for li, pname, w_lora in wrapped:
            merged = w_lora.merge_into_base()
            setattr(model.model.layers[li].mlp, pname, merged)
            w_pre = pre_weights[(li, pname)]
            w_post = merged.weight.detach().float()
            # Row-wise cosine for gate/up (per neuron detector), col-wise for down (per neuron write)
            dim = 1 if pname in ("gate_proj", "up_proj") else 0
            cos = F.cosine_similarity(w_pre, w_post, dim=dim).mean().item()
            rel_d = (w_post - w_pre).norm().item() / max(w_pre.norm().item(), 1e-8)
            own_cos_by_proj[pname].append(cos)
            rel_delta_by_proj[pname].append(rel_d)

    return {
        "target_projs": list(target_projs),
        "rank": rank,
        "steps": steps,
        "n_lora_params_trained": int(n_lora_params),
        "extra_inference_params_after_merge": 0,
        "loss_start": round(losses[0], 4),
        "loss_end": round(losses[-1], 4),
        "mean_own_cos": {k: round(float(np.mean(v)), 5) for k, v in own_cos_by_proj.items()},
        "mean_rel_weight_delta": {k: round(float(np.mean(v)), 4) for k, v in rel_delta_by_proj.items()},
        "heal_sec": round(time.perf_counter() - t0, 2),
    }
