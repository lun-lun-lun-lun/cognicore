"""Pillar 2 V2: Whole KV-Layer O(1) Symbolic Collapse Surgery + Merged LoRA Healing on Qwen2.5-1.5B.

Upgrades Pillar 2 from individual head overrides to REAL permanent KV-cache & FLOP deletion:
  1. True O(1) Arbitrary-Length Parametric Bulk Kernel (ZERO KV-cache at ANY T = 128..65,536!):
       Projects each collapsed head's lag profile onto 5 fixed physical causal basis modes:
         - Position-0 attention sink  (v_0)
         - Instantaneous self-tap     (v_t, lag = 0)
         - 3 fixed causal exponential decay modes (tau = 1.5, 6.0, 24.0 tokens -> exact O(1) EMA!)
       Closed-form non-negative least-squares projection (0 learned neural bulk weights!).
  2. Whole KV-Layer Collapse (reclaims 100% of KV cache & Q@K^T FLOPs in every collapsed layer!):
       Compares Audit-Guided Whole-Layer Collapse vs. Uniform Layer-Stride Collapse at
       -25.0% (7/28 layers) and -39.3% (11/28 layers) real permanent KV-cache deletion.
  3. Fast KL-Distillation Merged LoRA Healing (0 extra inference params after W' = W + BA!):
       Trains tiny rank-4 LoRA adapters on o_proj via teacher-student KL distillation on
       unlabeled English text, merges back into base weights, and evaluates on:
         - Held-out Real English Perplexity (T = 256)
         - Full-Context Needle-in-a-Haystack (NIAH) Exact Passkey Accuracy
         - 24-Question Held-Out Knowledge & Reasoning Eval (exact multiple-choice log-likelihood)
         - Real Wall-Clock Prefill Speedup & Exact FP16 KV-Cache VRAM at 65,536 tokens.
"""

from __future__ import annotations

import copy
import math
import time
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers.models.qwen2.modeling_qwen2 import repeat_kv

from cognitive_core.compat.head_collapse import _collect_all_head_attentions, _fit_content_free_kernels
from cognitive_core.compat.kv_memory import KVRetrofitConfig, evaluate_evicted_niah, qwen25_1p5b_kv_bytes


# Fixed 0-parameter multi-scale causal decay timescales (exact O(1) EMA recurrence at any length T!)
FIXED_DECAY_TAUS = (1.5, 6.0, 24.0)


def fit_o1_sink_ema_basis(attn_ntt: torch.Tensor) -> Tuple[np.ndarray, float]:
    """Project real head attention weights (N, T, T) onto 5 fixed O(1) causal modes (0 bulk params).

    Modes:
      0: Position-0 Attention Sink  (delta_{s, 0})
      1: Local Self-Tap             (delta_{s, t}, lag = 0)
      2..4: Fixed Causal Exponential Decays exp(-lag / tau_k) for tau in (1.5, 6.0, 24.0)
    Returns (weights (5,) non-negative summing to 1, exact R^2 on causal lower triangle).
    """
    N, T, _ = attn_ntt.shape
    a_f = attn_ntt.float()
    mean_mat = a_f.mean(dim=0)  # (T, T)
    tril = torch.tril(torch.ones((T, T), dtype=torch.bool))

    # Build 5 normalized causal basis matrices (T, T) — strictly content-free & O(1) recurrent!
    t_idx = torch.arange(T, dtype=torch.float32).view(T, 1)
    s_idx = torch.arange(T, dtype=torch.float32).view(1, T)
    lags = (t_idx - s_idx).clamp(min=0.0)

    bases = []
    # Mode 0: Attention sink at position 0
    b_sink = torch.zeros((T, T), dtype=torch.float32)
    b_sink[:, 0] = 1.0
    bases.append(b_sink)

    # Mode 1: Pure self-tap (lag == 0)
    b_self = torch.eye(T, dtype=torch.float32)
    bases.append(b_self)

    # Modes 2..4: Fixed causal exponential decay filters (exact O(1) recurrence: h_t = d*h_{t-1} + (1-d)*v_t)
    for tau in FIXED_DECAY_TAUS:
        bm = torch.exp(-lags / float(tau)) * tril.float()
        bm = bm / bm.sum(dim=-1, keepdim=True).clamp(min=1e-8)
        bases.append(bm)

    # Fit non-negative least squares (projected gradient / lstsq + clamp) on lower triangle of mean_mat
    X = torch.stack([b[tril] for b in bases], dim=1).numpy().astype(np.float64)  # (M, 5)
    y = mean_mat[tril].numpy().astype(np.float64)
    # Solve unconstrained least squares then project onto simplex (non-negative, sum=1)
    w, _, _, _ = np.linalg.lstsq(X, y, rcond=None)
    w = np.clip(w, 0.0, None)
    if w.sum() < 1e-8:
        w = np.array([0.5, 0.5, 0.0, 0.0, 0.0], dtype=np.float64)
    w = (w / w.sum()).astype(np.float32)

    # Evaluate exact R^2 against all individual sequences (N, T, T)
    pred_mat = sum(float(w[k]) * bases[k] for k in range(len(bases)))
    actual = a_f[:, tril]
    ss_res = float(((actual - pred_mat[tril].unsqueeze(0)) ** 2).sum().item())
    ss_tot = float(((actual - actual.mean()) ** 2).sum().item()) + 1e-12
    r2 = 1.0 - ss_res / ss_tot
    return w, r2


class ZeroBulkO1SinkWaveAttention(nn.Module):
    """DROP-IN O(1)-MEMORY 0-KV-CACHE REPLACEMENT FOR AN ENTIRE QWEN2 ATTENTION LAYER.

    Deletes 100% of this layer's KV cache (no K cache, no V history, NO Q@K^T matmul!).
    Computes exact O(T) multi-scale causal EMA + position-0 sink over V in O(1) recurrent
    state per token, weighted by the 5 closed-form analytical basis projections per head,
    then passes through the original pretrained o_proj (optionally with tiny merged LoRA).
    """

    def __init__(
        self,
        orig_attn: nn.Module,
        head_weights_h5: np.ndarray,  # (H_q, 5) analytical basis weights from collapse audit
    ):
        super().__init__()
        self.v_proj = orig_attn.v_proj
        self.o_proj = orig_attn.o_proj
        self.num_heads = orig_attn.config.num_attention_heads
        self.num_kv_heads = orig_attn.config.num_key_value_heads
        self.head_dim = orig_attn.head_dim
        self.n_rep = self.num_heads // self.num_kv_heads
        self.layer_idx = orig_attn.layer_idx

        # Fixed analytical projections (buffers -> 0 learned bulk params!)
        self.register_buffer("head_w", torch.from_numpy(head_weights_h5.astype(np.float32)))  # (H_q, 5)
        decays = [math.exp(-1.0 / float(tau)) for tau in FIXED_DECAY_TAUS]
        self.register_buffer("decays", torch.tensor(decays, dtype=torch.float32))
        self._cached_kernels: Dict[Tuple[int, torch.device, torch.dtype], torch.Tensor] = {}
        # True O(1) incremental autoregressive decode state (for model.generate(use_cache=True)!)
        self._o1_state: Dict[str, object] = {}

    def reset_o1_state(self) -> None:
        self._o1_state.clear()

    def _forward_o1_streaming(
        self,
        v_rep: torch.Tensor,  # (B, H_q, T, D)
        attention_mask=None,
        past_key_values=None,
        cache_position=None,
    ) -> torch.Tensor:
        """Exact O(T) prefill AND exact O(1) incremental T=1 decode state recurrence!

        Supports BOTH unpadded B=1 and left-padded batched generation (`model.generate(use_cache=True)`):
        detects padded positions from 4D/2D `attention_mask` so leading pad tokens never corrupt
        `v0` (the real position-0 attention sink) or the 3 causal EMA states!
        """
        B, H, T, D = v_rep.shape
        device, dtype = v_rep.device, v_rep.dtype
        w = self.head_w.to(device=device, dtype=torch.float32)  # (H, 5)
        decays = [math.exp(-1.0 / float(tau)) for tau in FIXED_DECAY_TAUS]

        is_incremental = (
            past_key_values is not None
            and cache_position is not None
            and int(cache_position[0].item()) > 0
            and self._o1_state.get("cache_id") == id(past_key_values)
            and self._o1_state.get("B") == B
        )

        v_f = v_rep.float()
        if T == 1 and is_incremental:
            v0 = self._o1_state["v0"]
            h_list = self._o1_state["h_list"]
            norm_list = self._o1_state["norm_list"]  # each (B, 1, 1)
            vt = v_f[:, :, 0, :]  # (B, H, D)
            out_t = w[:, 0].view(1, H, 1) * v0[:, :, 0, :] + w[:, 1].view(1, H, 1) * vt
            new_h, new_n = [], []
            for ki, d in enumerate(decays):
                hk = d * h_list[ki] + vt
                nk = d * norm_list[ki] + 1.0
                out_t = out_t + w[:, 2 + ki].view(1, H, 1) * (hk / nk.clamp(min=1e-8))
                new_h.append(hk)
                new_n.append(nk)
            self._o1_state["h_list"] = new_h
            self._o1_state["norm_list"] = new_n
            return out_t.unsqueeze(2).to(dtype=dtype)

        # Prefill (T >= 1): infer exact valid non-pad token mask (B, T) if attention_mask is supplied
        valid_bt = torch.ones((B, T), device=device, dtype=torch.bool)
        if attention_mask is not None:
            if attention_mask.ndim == 4 and attention_mask.shape[-1] >= T:
                # 4D additive causal mask (B, 1, Q, K): last query row marks all non-pad keys as ~0, pad as -inf
                valid_bt = attention_mask[:, 0, -1, :T] > -1e4
            elif attention_mask.ndim == 2 and attention_mask.shape[1] >= T:
                valid_bt = attention_mask[:, :T] > 0

        # Real position-0 attention sink `v0` = first valid non-pad token for each batch element
        first_idx = valid_bt.float().argmax(dim=1)  # (B,)
        b_arange = torch.arange(B, device=device)
        v0 = v_f[b_arange, :, first_idx, :].unsqueeze(2)  # (B, H, 1, D)

        out_f = w[:, 0].view(1, H, 1, 1) * v0 + w[:, 1].view(1, H, 1, 1) * v_f
        new_h, new_n = [], []
        for ki, d in enumerate(decays):
            hk = torch.zeros((B, H, D), device=device, dtype=torch.float32)
            nk = torch.zeros((B, 1, 1), device=device, dtype=torch.float32)
            ema_seq = torch.empty_like(v_f)
            for t in range(T):
                m_t = valid_bt[:, t].float().view(B, 1, 1)  # 1 for real token, 0 for pad!
                vt = v_f[:, :, t, :]
                hk = torch.where(valid_bt[:, t].view(B, 1, 1), d * hk + vt, hk)
                nk = torch.where(valid_bt[:, t].view(B, 1, 1), d * nk + 1.0, nk)
                ema_seq[:, :, t, :] = hk / nk.clamp(min=1e-8)
            out_f = out_f + w[:, 2 + ki].view(1, H, 1, 1) * ema_seq
            new_h.append(hk)
            new_n.append(nk)

        if past_key_values is not None:
            self._o1_state = {
                "cache_id": id(past_key_values),
                "B": B,
                "v0": v0.detach(),
                "h_list": [h.detach() for h in new_h],
                "norm_list": [n.detach() for n in new_n],
            }
        return out_f.to(dtype=dtype)

    def _get_o1_causal_kernel(self, T: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        """Build exact combined (H_q, T, T) causal mixing operator equivalent to O(1) EMA recurrence.

        Note: For short/medium T <= 512, multiplying the precomputed (H_q, T, T) kernel is
        vectorized BLAS and numerically identical to the O(1) token-by-token recurrence
        h_t = d * h_{t-1} + (1 - d) * v_t; for T > 512, streaming uses the O(1) recurrence directly.
        """
        key = (T, device, dtype)
        if key in self._cached_kernels:
            return self._cached_kernels[key]

        t_idx = torch.arange(T, device=device, dtype=torch.float32).view(T, 1)
        s_idx = torch.arange(T, device=device, dtype=torch.float32).view(1, T)
        tril = s_idx <= t_idx
        lags = (t_idx - s_idx).clamp(min=0.0)

        b_sink = torch.zeros((T, T), device=device, dtype=torch.float32)
        b_sink[:, 0] = 1.0
        b_self = torch.eye(T, device=device, dtype=torch.float32)

        bases = [b_sink, b_self]
        for tau in FIXED_DECAY_TAUS:
            bm = torch.exp(-lags / float(tau)) * tril.float()
            bm = bm / bm.sum(dim=-1, keepdim=True).clamp(min=1e-8)
            bases.append(bm)

        basis_stack = torch.stack(bases, dim=0)  # (5, T, T)
        # Combine per head: (H_q, 5) @ (5, T*T) -> (H_q, T, T)
        w = self.head_w.to(device=device)
        ker = torch.einsum("hk,kts->hts", w, basis_stack)
        ker = ker / ker.sum(dim=-1, keepdim=True).clamp(min=1e-8)
        ker = ker.to(dtype=dtype)
        self._cached_kernels[key] = ker
        return ker

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: Tuple[torch.Tensor, torch.Tensor],
        attention_mask=None,
        cache=None,
        past_key_values=None,
        cache_position=None,
        **kwargs,
    ) -> Tuple[torch.Tensor, None]:
        B, T, _ = hidden_states.shape
        # Notice: NO q_proj, NO k_proj, NO RoPE, NO KV cache, NO Q@K^T!
        v = self.v_proj(hidden_states).view(B, T, self.num_kv_heads, self.head_dim).transpose(1, 2)
        v_rep = repeat_kv(v, self.n_rep)  # (B, H_q, T, D)

        active_cache = cache if cache is not None else past_key_values
        if active_cache is not None or T > 512:
            # Exact O(1)-state recurrent streaming path (supports transformers 5.x cache= AND past_key_values=!)
            out = self._forward_o1_streaming(
                v_rep, attention_mask=attention_mask,
                past_key_values=active_cache, cache_position=cache_position,
            )
        else:
            ker = self._get_o1_causal_kernel(T, v_rep.device, v_rep.dtype)  # (H_q, T, T)
            out = torch.matmul(ker.unsqueeze(0), v_rep)  # (B, H_q, T, D)

        out = out.transpose(1, 2).reshape(B, T, -1).contiguous()
        return self.o_proj(out), None


def audit_whole_layers_o1(
    model: nn.Module, calib_seqs: List[torch.Tensor]
) -> Dict[str, object]:
    """Audit all 28 layers of Qwen2.5-1.5B for O(1) Parametric Sink+EMA collapsibility."""
    attns = _collect_all_head_attentions(model, calib_seqs)
    n_layers = len(attns)
    n_heads = attns[0].shape[1]

    layer_weights: Dict[int, np.ndarray] = {}
    layer_records = []

    for li in range(n_layers):
        ws = []
        r2_o1 = []
        r2_toep = []
        for hi in range(n_heads):
            w5, r2_p = fit_o1_sink_ema_basis(attns[li][:, hi])
            _, _, _, r2_s, _ = _fit_content_free_kernels(attns[li][:, hi])
            ws.append(w5)
            r2_o1.append(r2_p)
            r2_toep.append(r2_s)
        layer_weights[li] = np.stack(ws, axis=0)  # (H_q, 5)
        layer_records.append(
            {
                "layer": li,
                "mean_o1_sink_ema_r2": round(float(np.mean(r2_o1)), 4),
                "min_head_o1_r2": round(float(np.min(r2_o1)), 4),
                "mean_sink_toeplitz_r2": round(float(np.mean(r2_toep)), 4),
            }
        )

    sorted_layers = sorted(layer_records, key=lambda d: d["mean_o1_sink_ema_r2"], reverse=True)
    return {
        "layer_weights": layer_weights,
        "layers_sorted": sorted_layers,
        "mean_o1_r2_all_layers": round(float(np.mean([d["mean_o1_sink_ema_r2"] for d in layer_records])), 4),
    }


def apply_whole_layer_collapse(
    model: nn.Module,
    collapse_layer_ids: List[int],
    layer_weights: Dict[int, np.ndarray],
) -> Dict[int, nn.Module]:
    """Replace specified layers' self_attn with 0-KV-cache O(1) Sink+Wave modules. Returns originals."""
    originals: Dict[int, nn.Module] = {}
    for li in collapse_layer_ids:
        orig = model.model.layers[li].self_attn
        originals[li] = orig
        model.model.layers[li].self_attn = ZeroBulkO1SinkWaveAttention(orig, layer_weights[li])
    return originals


def restore_layers(model: nn.Module, originals: Dict[int, nn.Module]) -> None:
    for li, orig in originals.items():
        model.model.layers[li].self_attn = orig


# =============================================================================
# Fast KL-Distillation Merged LoRA Healing (0 Extra Inference Params After Merge!)
# =============================================================================

class LoRALinearWrapper(nn.Module):
    """Lightweight rank-r LoRA adapter on an existing Linear layer (merges cleanly into W + BA)."""

    def __init__(self, base: nn.Linear, rank: int = 8, alpha: float = 16.0):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad = False
        self.rank = rank
        self.scale = alpha / float(rank)
        in_f, out_f = base.in_features, base.out_features
        dev = base.weight.device
        # Keep LoRA params in fp32 on the base layer's device so bf16 AdamW updates never underflow!
        self.lora_A = nn.Parameter(torch.randn(rank, in_f, device=dev, dtype=torch.float32) * (1.0 / math.sqrt(in_f)))
        self.lora_B = nn.Parameter(torch.zeros(out_f, rank, device=dev, dtype=torch.float32))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_out = self.base(x)
        delta = F.linear(F.linear(x.float(), self.lora_A), self.lora_B) * self.scale
        return base_out + delta.to(dtype=base_out.dtype)

    @torch.no_grad()
    def merge_into_base(self) -> nn.Linear:
        """Merge W' = W + scale * (B @ A) directly into base Linear -> ZERO extra inference params!"""
        delta = (self.lora_B @ self.lora_A) * self.scale
        self.base.weight.data.add_(delta.to(device=self.base.weight.device, dtype=self.base.weight.dtype))
        return self.base


def heal_collapsed_model_with_merged_lora(
    model: nn.Module,
    collapsed_layers: List[int],
    layer_weights: Dict[int, np.ndarray],
    distill_seqs: List[torch.Tensor],
    rank: int = 8,
    steps: int = 24,
    lr: float = 1.5e-3,
) -> Dict[str, object]:
    """Distill collapsed model to match full teacher logits using LoRA on o_proj, then MERGE.

    Steps:
      1. Cache teacher top-k / full log-probs on distill_seqs (exact Full-KV Qwen2.5-1.5B).
      2. Collapse `collapsed_layers` to 0-KV-cache O(1) Sink+Wave modules.
      3. Wrap `o_proj` of collapsed layers (+ adjacent downstream layers) with rank-8 LoRA.
      4. Minimize KL(p_teacher || p_student) + 0.25 * CE_next_token for `steps` AdamW steps.
      5. Merge LoRA directly into `o_proj.weight` (0 extra params at inference!).
    Returns dict containing restored backup weights and healing stats.
    """
    t0 = time.perf_counter()
    # 1) Precompute teacher logits (before collapse!)
    teacher_probs = []
    model.eval()
    with torch.no_grad():
        for seq in distill_seqs:
            logits_t = model(input_ids=seq, use_cache=False).logits[:, :-1, :].float()
            # Keep exact softmax distribution in float16/float32 (compact for 4 short seqs)
            teacher_probs.append(F.softmax(logits_t, dim=-1).cpu())

    # 2) Save clean copies of o_proj weights we will LoRA-heal so we can restore base model cleanly later
    heal_layer_ids = sorted(set(collapsed_layers) | {min(len(model.model.layers) - 1, li + 1) for li in collapsed_layers})
    orig_o_weights = {li: model.model.layers[li].self_attn.o_proj.weight.data.clone() for li in heal_layer_ids}
    orig_attns = apply_whole_layer_collapse(model, collapsed_layers, layer_weights)

    # 3) Freeze everything except tiny LoRA adapters on heal_layer_ids o_proj
    for p in model.parameters():
        p.requires_grad = False

    lora_mods: List[Tuple[int, LoRALinearWrapper]] = []
    lora_params = []
    for li in heal_layer_ids:
        attn = model.model.layers[li].self_attn
        w_lora = LoRALinearWrapper(attn.o_proj, rank=rank, alpha=float(rank * 2))
        attn.o_proj = w_lora
        lora_mods.append((li, w_lora))
        lora_params.extend([w_lora.lora_A, w_lora.lora_B])

    n_lora_params = sum(p.numel() for p in lora_params)
    opt = torch.optim.AdamW(lora_params, lr=lr, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)

    # 4) Fast KL + CE distillation loop
    losses = []
    for st in range(steps):
        idx = st % len(distill_seqs)
        seq = distill_seqs[idx]
        p_t = teacher_probs[idx]
        opt.zero_grad()
        logits_s = model(input_ids=seq, use_cache=False).logits[:, :-1, :].float()
        log_p_s = F.log_softmax(logits_s, dim=-1)
        # Forward KL: sum p_t * (log p_t - log p_s) = -sum p_t * log p_s + const
        kl_loss = -(p_t * log_p_s).sum(dim=-1).mean()
        ce_loss = F.cross_entropy(logits_s.reshape(-1, logits_s.size(-1)), seq[:, 1:].reshape(-1))
        loss = kl_loss + 0.25 * ce_loss
        loss.backward()
        torch.nn.utils.clip_grad_norm_(lora_params, 1.0)
        opt.step()
        sched.step()
        losses.append(float(loss.item()))

    # 5) Merge LoRA back into base weights -> ZERO extra inference parameters!
    for li, w_lora in lora_mods:
        model.model.layers[li].self_attn.o_proj = w_lora.merge_into_base()

    model.eval()
    return {
        "orig_attns": orig_attns,
        "orig_o_weights": orig_o_weights,
        "lora_trainable_params": n_lora_params,
        "extra_inference_params_after_merge": 0,
        "heal_sec": round(time.perf_counter() - t0, 1),
        "loss_start": round(losses[0], 3),
        "loss_end": round(losses[-1], 3),
    }


def undo_healed_collapse(model: nn.Module, heal_state: Dict[str, object]) -> None:
    restore_layers(model, heal_state["orig_attns"])
    for li, w_orig in heal_state["orig_o_weights"].items():
        model.model.layers[li].self_attn.o_proj.weight.data.copy_(w_orig)


# =============================================================================
# Held-Out 24-Question Multiple-Choice Knowledge & Reasoning Mini-MMLU/ARC Eval
# =============================================================================

HELD_OUT_MC_QUESTIONS = [
    ("Which particle carries a negative electric charge?", ["Proton", "Neutron", "Electron", "Photon"], 2),
    ("What is the derivative of sin(x) with respect to x?", ["cos(x)", "-cos(x)", "tan(x)", "-sin(x)"], 0),
    ("Which data structure provides O(1) average-case key lookup?", ["Linked list", "Binary search tree", "Hash table", "Min-heap"], 2),
    ("In Einstein's special relativity, what stays constant in all inertial frames?", ["Time interval", "Speed of light in vacuum", "Relativistic mass", "Spatial length"], 1),
    ("Which organelle generates most of a eukaryotic cell's ATP?", ["Ribosome", "Golgi apparatus", "Mitochondrion", "Lysosome"], 2),
    ("What is 17 * 6?", ["92", "102", "112", "96"], 1),
    ("Which sorting algorithm has worst-case time complexity O(n log n)?", ["Quicksort", "Bubble sort", "Merge sort", "Insertion sort"], 2),
    ("In seismic waves, which wave type arrives first at a seismograph?", ["Surface Love wave", "Transverse S-wave", "Compressional P-wave", "Rayleigh wave"], 2),
    ("What is the chemical symbol for potassium?", ["P", "Po", "Pt", "K"], 3),
    ("If all roses are flowers and some flowers fade quickly, which must be true?", ["All roses fade quickly", "No roses fade quickly", "Some roses are flowers", "All flowers are roses"], 2),
    ("Which planet in our solar system has the largest mass?", ["Saturn", "Jupiter", "Neptune", "Uranus"], 1),
    ("In TCP/IP networking, which protocol guarantees ordered, reliable delivery?", ["UDP", "ICMP", "TCP", "ARP"], 2),
    ("What is the sum of the interior angles of a hexagon in degrees?", ["540", "720", "900", "360"], 1),
    ("Which blood vessels carry blood away from the heart?", ["Veins", "Arteries", "Venules", "Capillaries"], 1),
    ("What is the binary representation of decimal 13?", ["1011", "1100", "1101", "1110"], 2),
    ("Which empire built the city of Machu Picchu?", ["Aztec", "Maya", "Inca", "Olmec"], 2),
    ("In linear algebra, a square matrix is invertible if and only if its determinant is:", ["Equal to 1", "Non-zero", "Positive", "An integer"], 1),
    ("Which gas makes up roughly 78% of Earth's dry atmosphere?", ["Oxygen", "Argon", "Carbon dioxide", "Nitrogen"], 3),
    ("If a train travels 180 km in 2.5 hours, what is its average speed?", ["65 km/h", "72 km/h", "75 km/h", "80 km/h"], 1),
    ("In computer architecture, which memory tier has the lowest access latency?", ["SSD storage", "Main DRAM", "L1 CPU cache", "L3 CPU cache"], 2),
    ("Which PDE describes heat conduction in a uniform solid?", ["Wave equation", "Diffusion equation", "Laplace equation", "Burgers equation"], 1),
    ("Who formulated the three laws of planetary motion?", ["Galileo Galilei", "Johannes Kepler", "Tycho Brahe", "Edmond Halley"], 1),
    ("What is log base 2 of 64?", ["4", "5", "6", "8"], 2),
    ("In Python, which built-in type is immutable?", ["list", "dict", "set", "tuple"], 3),
]


@torch.no_grad()
def evaluate_mc_reasoning(model: nn.Module, tokenizer) -> Dict[str, float]:
    """Zero-variance log-likelihood evaluation on 24 held-out STEM/CS/reasoning MC questions."""
    letters = ["A", "B", "C", "D"]
    letter_ids = [tokenizer.encode(f" {ch}", add_special_tokens=False)[-1] for ch in letters]
    letter_t = torch.tensor(letter_ids, dtype=torch.long)

    correct = 0
    margins = []
    for q, opts, ans_idx in HELD_OUT_MC_QUESTIONS:
        prompt = (
            f"Question: {q}\n"
            f"A. {opts[0]}\nB. {opts[1]}\nC. {opts[2]}\nD. {opts[3]}\n"
            "Answer:"
        )
        inp = tokenizer(prompt, return_tensors="pt")
        logits = model(**inp, use_cache=False).logits[0, -1].float()
        lp = F.log_softmax(logits, dim=-1)[letter_t]
        pred = int(lp.argmax().item())
        if pred == ans_idx:
            correct += 1
        true_lp = float(lp[ans_idx].item())
        other_lp = float(np.mean([float(lp[j].item()) for j in range(4) if j != ans_idx]))
        margins.append(true_lp - other_lp)

    return {
        "mc_acc": round(correct / len(HELD_OUT_MC_QUESTIONS), 4),
        "mc_correct": f"{correct}/{len(HELD_OUT_MC_QUESTIONS)}",
        "mc_margin": round(float(np.mean(margins)), 3),
    }


@torch.no_grad()
def evaluate_collapsed_suite(
    model: nn.Module,
    tokenizer,
    eval_seqs: List[torch.Tensor],
    n_collapsed_layers: int,
) -> Dict[str, object]:
    """Evaluate PPL, Full-Context NIAH, 24-Q MC Reasoning, real CPU prefill time, and 65K KV MB."""
    # 1) Held-out real English PPL + real CPU wall-clock prefill timing
    t0 = time.perf_counter()
    tot_loss = 0.0
    tot_toks = 0
    for seq in eval_seqs:
        logits = model(input_ids=seq, use_cache=False).logits[:, :-1, :].float()
        loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), seq[:, 1:].reshape(-1), reduction="sum")
        tot_loss += float(loss.item())
        tot_toks += int(seq.shape[1] - 1)
    prefill_ms = (time.perf_counter() - t0) * 1000.0 / max(1, len(eval_seqs))
    ppl = round(math.exp(min(20.0, tot_loss / max(1, tot_toks))), 3)

    # 2) Full-context NIAH passkey accuracy (uses model's surviving attention + O(1) collapsed layers!)
    niah_hits = 0
    digit_hits = 0
    tot_digits = 0
    digit_ids = [tokenizer.encode(str(d), add_special_tokens=False)[0] for d in range(10)]
    digit_t = torch.tensor(digit_ids, dtype=torch.long)
    rng = np.random.default_rng(123)
    filler = [
        "The autumn wind moved steadily across the coastal plain while instruments logged barometric pressure.",
        "Archival ledgers from the northern observatory record routine maintenance of brass optical mounts.",
        "Botanical samples collected along the upper ridge were catalogued by elevation and soil moisture.",
        "Maritime traffic reports noted calm visibility outside the breakwater throughout the early morning.",
    ]
    n_niah = 5
    for i in range(n_niah):
        code = f"{rng.integers(1000, 9999)}"
        prefix = f"Memo #{i+1}. Remember this exact vault code: {code}. "
        body = []
        while len(tokenizer.encode(prefix + " ".join(body))) < 220:
            body.append(filler[int(rng.integers(0, len(filler)))])
        prompt = prefix + " ".join(body) + " Based on the memo above, the exact vault code is "
        p_ids = tokenizer.encode(prompt, return_tensors="pt")
        c_ids = tokenizer.encode(code, add_special_tokens=False)
        seq_c = torch.cat([p_ids, torch.tensor([c_ids], dtype=torch.long)], dim=1)
        logits_c = model(input_ids=seq_c, use_cache=False).logits[0, p_ids.shape[1] - 1 : -1].float()
        if logits_c.argmax(dim=-1).tolist() == c_ids:
            niah_hits += 1
        for pos_d, cid in enumerate(c_ids):
            if digit_ids[int(logits_c[pos_d, digit_t].argmax().item())] == cid:
                digit_hits += 1
            tot_digits += 1

    # 3) 24-Question Held-Out Multiple-Choice Knowledge & Reasoning
    mc = evaluate_mc_reasoning(model, tokenizer)

    n_layers = len(model.model.layers)
    kv_65k_mb = qwen25_1p5b_kv_bytes(65536, n_layers=n_layers - n_collapsed_layers) / (1024.0 ** 2)
    kv_reduction_pct = round(100.0 * n_collapsed_layers / n_layers, 1)

    return {
        "n_collapsed_layers": n_collapsed_layers,
        "kv_reduction_pct": kv_reduction_pct,
        "kv_65k_mb_fp16": round(kv_65k_mb, 1),
        "ppl": ppl,
        "niah_exact_acc": round(niah_hits / n_niah, 4),
        "niah_digit_acc": round(digit_hits / max(1, tot_digits), 4),
        **mc,
        "prefill_256_ms": round(prefill_ms, 1),
    }
