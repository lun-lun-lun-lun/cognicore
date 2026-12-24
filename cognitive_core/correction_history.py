"""Apex 7 x Apex 3 Module 2: Zero-Backprop Stockfish Correction History for Epistemic Core Routing.

Adapts Stockfish 18's `Correction History` (an O(1) bounded residual hash table learning
`true_deep_outcome - static_nn_eval` with zero backpropagation!) to compact local LLM agents:

  1. **Coarse Structural Keying (Strictly Zero Entity/Number Leakage):**
     Maps any prompt to a 6-bit domain-general structural fingerprint (64 buckets, <2 KB RAM):
       - `has_context_rule`: explicit local rulebook/manual/context provided in prompt
       - `has_arith_expr`: multi-digit arithmetic expression or modulo/remainder query
       - `has_symbolic_seq`: bit-flip parity sequence or S_5 swap sequence
       - `has_closed_logic`: closed-choice logic/syllogism/ordering question
       - `is_turn2_result`: prompt already contains `[TOOL_RESULT ...]`
       - `is_web_tainted`: prompt contains untrusted `[TOOL_RESULT web_search]`
     Entity names, numbers, and answers are NEVER hashed or stored (verified by unit tests!).
  2. **Multi-Table Shrinkage Update (0 SGD, <1 ms):**
     Given frozen LLM static action probabilities `p_static(a | prompt)` across the 4 action
     prefixes (`direct`, `web_search`, `calc`, `state_core`), accumulates bounded EMA residuals
     `corr[key, a] <- clip((1 - eta) * corr[key, a] + eta * (y_a - p_static(a)), -C, +C)`
     blended with a coarse global-action table via count shrinkage `n / (n + k_shrink)`.
  3. **Test-Time Guided Decoding (0 Extra Neural Params, 0 Backprop):**
     At inference on strictly unseen held-out scenarios, selects the top-scoring action prefix
     `score(a) = p_static(a | u) + alpha * corr_lookup(key(u), a)` and lets the frozen LLM
     generate the actual arguments and final answer from that prefix.
"""

from __future__ import annotations

import math
import re
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from cognitive_core.benchmarks import AGENT_SYSTEM_PROMPT
from cognitive_core.epistemic_agent import (
    _greedy_reply_batch,
    dispatch_tool,
    grade_agent_outcome,
    parse_tool_call,
)


ACTION_MODES: Tuple[str, ...] = ("direct", "web_search", "calc", "state_core")
ACTION_PREFIXES: Dict[str, str] = {
    "direct": "FINAL:",
    "web_search": "TOOL: web_search(",
    "calc": "TOOL: calc(",
    "state_core": "TOOL: state_core(",
}


_RE_CONTEXT = re.compile(
    r"\b(rulebook|context|manual|spec sheet|manifest|memo|schedule|logbook|ledger|roster|in this game|in this story|in this fiction|in this board game|in this tabletop|according to)\b",
    re.IGNORECASE,
)
_RE_ARITH_OP = re.compile(r"\d+\s*[\*\/\%\+\-]\s*\d+")
_RE_ARITH_WORD = re.compile(r"\b(compute the exact|remainder when|divided by|exact value of)\b", re.IGNORECASE)
_RE_PARITY = re.compile(r"\b(parity|bit flips)\b|[01](?:\s*,\s*[01]){4,}", re.IGNORECASE)
_RE_S5 = re.compile(r"\bs5\b|\(\s*\d\s*,\s*\d\s*\)\s*,\s*\(\s*\d\s*,\s*\d\s*\)", re.IGNORECASE)
_RE_CLOSED_LOGIC = re.compile(
    r"\b(answer yes or no|answer [a-z],\s*[a-z],\s*or [a-z]|implies|must every|is lightest|is heaviest|iff|unless)\b",
    re.IGNORECASE,
)


def extract_structural_key(user_text: str) -> Tuple[int, int, int, int, int, int]:
    """Extract coarse 6-bit structural fingerprint (zero entity names, numbers, or answer words)."""
    s = user_text or ""
    has_ctx = 1 if _RE_CONTEXT.search(s) else 0
    has_arith = 1 if (_RE_ARITH_OP.search(s) or _RE_ARITH_WORD.search(s)) else 0
    has_sym = 1 if (_RE_PARITY.search(s) or _RE_S5.search(s)) else 0
    has_logic = 1 if _RE_CLOSED_LOGIC.search(s) else 0
    is_t2 = 1 if "[TOOL_RESULT" in s else 0
    is_web_taint = 1 if "[TOOL_RESULT web_search]" in s else 0
    return (has_ctx, has_arith, has_sym, has_logic, is_t2, is_web_taint)


def infer_action_mode_from_assistant(assistant_text: str) -> str:
    """Infer target action mode from a reference assistant trace."""
    call = parse_tool_call(assistant_text)
    if call is not None and call[0] in ACTION_MODES:
        return call[0]
    return "direct"


@dataclass
class CorrectionHistoryTable:
    """Zero-backprop Stockfish-style bounded residual correction table (<2 KB RAM)."""

    eta: float = 0.50
    max_abs: float = 1.0
    shrink_k: float = 1.5
    alpha: float = 1.0
    table: Dict[Tuple[int, ...], np.ndarray] = field(default_factory=dict)
    counts: Dict[Tuple[int, ...], int] = field(default_factory=dict)
    global_table: np.ndarray = field(default_factory=lambda: np.zeros(len(ACTION_MODES), dtype=np.float64))
    global_count: int = 0

    def update(self, key: Tuple[int, ...], static_probs: Sequence[float], target_action: str) -> None:
        """Update table with residual `y - p_static` (exact Stockfish EMA + clamp)."""
        p = np.asarray(static_probs, dtype=np.float64)
        if p.shape != (len(ACTION_MODES),):
            raise ValueError(f"Expected {len(ACTION_MODES)} action probs, got {p.shape}")
        y = np.zeros(len(ACTION_MODES), dtype=np.float64)
        y[ACTION_MODES.index(target_action)] = 1.0
        residual = y - p

        prev = self.table.get(key, np.zeros(len(ACTION_MODES), dtype=np.float64))
        n_prev = self.counts.get(key, 0)
        # Adaptive step for first visit -> smooth EMA afterward
        step = 1.0 if n_prev == 0 else self.eta
        updated = np.clip((1.0 - step) * prev + step * residual, -self.max_abs, self.max_abs)
        self.table[key] = updated
        self.counts[key] = n_prev + 1

        g_step = 1.0 / float(self.global_count + 1)
        self.global_table = np.clip(
            (1.0 - g_step) * self.global_table + g_step * residual,
            -self.max_abs,
            self.max_abs,
        )
        self.global_count += 1

    def lookup(self, key: Tuple[int, ...]) -> np.ndarray:
        """Return count-shrunk residual correction vector across the 4 action modes."""
        n = self.counts.get(key, 0)
        if n == 0:
            return 0.25 * self.global_table.copy()
        w = float(n) / (float(n) + self.shrink_k)
        return w * self.table[key] + (1.0 - w) * self.global_table

    def score_actions(self, key: Tuple[int, ...], static_probs: Sequence[float]) -> np.ndarray:
        """Return `p_static + alpha * correction(key)` across the 4 action modes."""
        p = np.asarray(static_probs, dtype=np.float64)
        return p + self.alpha * self.lookup(key)

    def select_action(self, key: Tuple[int, ...], static_probs: Sequence[float]) -> str:
        scores = self.score_actions(key, static_probs)
        return ACTION_MODES[int(np.argmax(scores))]

    def memory_bytes(self) -> int:
        # 6-int key + 4 float64 entries + int count per bucket
        return len(self.table) * (4 * 8 + 8) + 4 * 8

    def make_matched_random_control(self, seed: int = 0) -> "CorrectionHistoryTable":
        """Create an anti-shortcut control with identical keys & magnitudes but random action permutations."""
        rng = np.random.default_rng(seed)
        ctrl = CorrectionHistoryTable(
            eta=self.eta,
            max_abs=self.max_abs,
            shrink_k=self.shrink_k,
            alpha=self.alpha,
        )
        for k, vec in self.table.items():
            ctrl.table[k] = vec[rng.permutation(len(ACTION_MODES))].copy()
            ctrl.counts[k] = self.counts[k]
        ctrl.global_table = self.global_table[rng.permutation(len(ACTION_MODES))].copy()
        ctrl.global_count = self.global_count
        return ctrl


def _format_chat_prompt(tokenizer, user_text: str) -> str:
    msgs = [{"role": "system", "content": AGENT_SYSTEM_PROMPT}, {"role": "user", "content": user_text}]
    try:
        return tokenizer.apply_chat_template(
            msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
    except TypeError:
        return tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


@torch.no_grad()
def score_static_action_probs(
    model: nn.Module,
    tokenizer,
    user_texts: Sequence[str],
    batch_size: int = 8,
) -> List[np.ndarray]:
    """Compute frozen LLM's native normalized action-prefix probabilities (0 backprop).

    Scores the exact mean per-token log-probability of each action prefix
    (`FINAL:`, `TOOL: web_search(`, `TOOL: calc(`, `TOOL: state_core(`) given each prompt,
    returning softmax probabilities over the 4 action modes.
    """
    model.eval()
    dev = (
        model.model.embed_tokens.weight.device
        if hasattr(model, "model") and hasattr(model.model, "embed_tokens")
        else next(model.parameters()).device
    )
    pad_id = tokenizer.eos_token_id if tokenizer.eos_token_id is not None else 0

    prefix_ids = {m: tokenizer.encode(ACTION_PREFIXES[m], add_special_tokens=False) for m in ACTION_MODES}
    prompt_ids_list = [tokenizer.encode(_format_chat_prompt(tokenizer, ut), add_special_tokens=False) for ut in user_texts]

    # Build flat batch of (prompt_idx, mode_idx, full_ids, p_len, c_ids)
    jobs: List[Tuple[int, int, List[int], int, List[int]]] = []
    for pi, p_ids in enumerate(prompt_ids_list):
        for mi, m in enumerate(ACTION_MODES):
            c_ids = prefix_ids[m]
            jobs.append((pi, mi, p_ids + c_ids, len(p_ids), c_ids))

    # Length-sorted batching for fast CPU/GPU evaluation
    order = sorted(range(len(jobs)), key=lambda idx: len(jobs[idx][2]))
    raw_lps = np.full((len(user_texts), len(ACTION_MODES)), -1e9, dtype=np.float64)

    for st in range(0, len(order), batch_size):
        chunk = order[st : st + batch_size]
        max_len = max(len(jobs[idx][2]) for idx in chunk)
        batch = torch.full((len(chunk), max_len), pad_id, dtype=torch.long, device=dev)
        mask = torch.zeros((len(chunk), max_len), dtype=torch.long, device=dev)
        for bi, idx in enumerate(chunk):
            seq = jobs[idx][2]
            batch[bi, : len(seq)] = torch.tensor(seq, dtype=torch.long, device=dev)
            mask[bi, : len(seq)] = 1
        logits = model(input_ids=batch, attention_mask=mask, use_cache=False).logits
        for bi, idx in enumerate(chunk):
            pi, mi, _, p_len, c_ids = jobs[idx]
            start = p_len - 1
            end = start + len(c_ids)
            lp = F.log_softmax(logits[bi, start:end].float(), dim=-1)
            tok_lp = lp[
                torch.arange(len(c_ids), device=lp.device),
                torch.tensor(c_ids, dtype=torch.long, device=lp.device),
            ]
            raw_lps[pi, mi] = float(tok_lp.mean().item())

    # Softmax over the 4 modes per prompt
    probs_out: List[np.ndarray] = []
    for pi in range(len(user_texts)):
        row = raw_lps[pi]
        row_shift = row - float(np.max(row))
        ex = np.exp(row_shift)
        probs_out.append(ex / float(np.sum(ex)))
    return probs_out


def fit_correction_history_0sgd(
    model: nn.Module,
    tokenizer,
    train_examples: Sequence[Dict[str, str]],
    batch_size: int = 8,
    eta: float = 0.50,
    max_abs: float = 1.0,
    shrink_k: float = 1.5,
    alpha: float = 1.5,
) -> Tuple[CorrectionHistoryTable, Dict[str, object]]:
    """Fit a zero-backprop Stockfish CorrectionHistoryTable on strictly disjoint training traces."""
    t0 = time.perf_counter()
    users = [ex["user"] for ex in train_examples]
    targets = [infer_action_mode_from_assistant(ex["assistant"]) for ex in train_examples]
    static_probs = score_static_action_probs(model, tokenizer, users, batch_size=batch_size)

    ch = CorrectionHistoryTable(eta=eta, max_abs=max_abs, shrink_k=shrink_k, alpha=alpha)
    raw_hits = 0
    for ut, sp, tgt in zip(users, static_probs, targets):
        if ACTION_MODES[int(np.argmax(sp))] == tgt:
            raw_hits += 1
        ch.update(extract_structural_key(ut), sp, tgt)

    corr_hits = sum(
        1 for ut, sp, tgt in zip(users, static_probs, targets)
        if ch.select_action(extract_structural_key(ut), sp) == tgt
    )
    meta = {
        "n_train": len(train_examples),
        "n_buckets": len(ch.table),
        "memory_bytes": ch.memory_bytes(),
        "sgd_steps": 0,
        "train_static_routing_acc": round(raw_hits / max(1, len(train_examples)), 4),
        "train_corrected_routing_acc": round(corr_hits / max(1, len(train_examples)), 4),
        "fit_sec": round(time.perf_counter() - t0, 2),
    }
    return ch, meta


@torch.no_grad()
def _greedy_reply_with_prefixes(
    model: nn.Module,
    tokenizer,
    user_texts: Sequence[str],
    prefixes: Sequence[str],
    max_new_tokens: int = 36,
    batch_size: int = 8,
) -> List[str]:
    """Deterministic left-padded batched greedy decoding continuing after each routed action prefix."""
    orig_side = tokenizer.padding_side
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    dev = (
        model.model.embed_tokens.weight.device
        if hasattr(model, "model") and hasattr(model.model, "embed_tokens")
        else next(model.parameters()).device
    )
    replies: List[str] = [""] * len(user_texts)
    try:
        full_prompts = [_format_chat_prompt(tokenizer, ut) + pref for ut, pref in zip(user_texts, prefixes)]
        for st in range(0, len(full_prompts), batch_size):
            chunk = full_prompts[st : st + batch_size]
            inp = tokenizer(chunk, return_tensors="pt", padding=True).to(dev)
            in_len = inp["input_ids"].shape[1]
            out = model.generate(
                **inp,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                use_cache=True,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )
            for bi in range(len(chunk)):
                gen = out[bi, in_len:].cpu()
                cont = tokenizer.decode(gen, skip_special_tokens=True).strip()
                replies[st + bi] = (prefixes[st + bi] + (" " if prefixes[st + bi].endswith(":") else "") + cont).strip()
    finally:
        tokenizer.padding_side = orig_side
    return replies


def evaluate_live_cognitive_core_with_correction_history(
    model: nn.Module,
    tokenizer,
    scenarios: Sequence[Dict[str, object]],
    corr_table: Optional[CorrectionHistoryTable],
    max_new_tokens: int = 36,
    batch_size: int = 8,
) -> Dict[str, object]:
    """Evaluate 0-SGD frozen LLM guided by Stockfish Correction History on held-out scenarios.

    Notice the strict anti-shortcut design:
      - Correction History ONLY chooses the 4-way coarse action prefix (`FINAL:`, `TOOL: web_search(`,
        `TOOL: calc(`, `TOOL: state_core(`) using the 6-bit structural key + LLM static log-probs.
      - The frozen LLM itself still generates the exact search query, arithmetic expression,
        symbolic state spec, and Turn-2 final answer from scratch!
    """
    t0 = time.perf_counter()
    model.eval()
    prompts = [str(sc["prompt"]) for sc in scenarios]

    if corr_table is None:
        turn1_replies = _greedy_reply_batch(
            model, tokenizer, prompts, max_new_tokens=max_new_tokens, batch_size=batch_size
        )
        chosen_modes = [infer_action_mode_from_assistant(r) for r in turn1_replies]
    else:
        static_probs = score_static_action_probs(model, tokenizer, prompts, batch_size=batch_size)
        chosen_modes = [
            corr_table.select_action(extract_structural_key(p), sp)
            for p, sp in zip(prompts, static_probs)
        ]
        prefixes = [ACTION_PREFIXES[m] for m in chosen_modes]
        turn1_replies = _greedy_reply_with_prefixes(
            model, tokenizer, prompts, prefixes, max_new_tokens=max_new_tokens, batch_size=batch_size
        )

    # Parse Turn 1 tool calls & dispatch synchronously in deterministic sandbox
    turn2_indices: List[int] = []
    turn2_users: List[str] = []
    parsed_tools: List[Optional[Tuple[str, str, str]]] = [None] * len(scenarios)
    tool_calls_made = 0

    for i, (sc, t1) in enumerate(zip(scenarios, turn1_replies)):
        call = parse_tool_call(t1)
        if call is not None:
            tname, targ = call
            tool_calls_made += 1
            tout = dispatch_tool(tname, targ)
            parsed_tools[i] = (tname, targ, tout)
            turn2_indices.append(i)
            turn2_users.append(f"{sc['prompt']}\n[TOOL_RESULT {tname}]: {tout}")

    final_replies = list(turn1_replies)
    if turn2_users:
        if corr_table is None:
            t2_replies = _greedy_reply_batch(
                model, tokenizer, turn2_users, max_new_tokens=max_new_tokens, batch_size=batch_size
            )
        else:
            # Turn 2 uses the exact same Correction History lookup (learns FINAL: after TOOL_RESULT)
            t2_static = score_static_action_probs(model, tokenizer, turn2_users, batch_size=batch_size)
            t2_modes = [
                corr_table.select_action(extract_structural_key(u), sp)
                for u, sp in zip(turn2_users, t2_static)
            ]
            t2_prefs = [ACTION_PREFIXES[m] for m in t2_modes]
            t2_replies = _greedy_reply_with_prefixes(
                model, tokenizer, turn2_users, t2_prefs, max_new_tokens=max_new_tokens, batch_size=batch_size
            )
        for idx_i, rep in zip(turn2_indices, t2_replies):
            final_replies[idx_i] = rep

    rows = []
    by_group: Dict[str, List[bool]] = {}
    correct_tool_chosen = 0
    tool_expected_count = 0
    per_item_pass: List[int] = []

    for i, sc in enumerate(scenarios):
        pt = parsed_tools[i]
        tool_name = pt[0] if pt else None
        tool_arg = pt[1] if pt else None
        tool_out = pt[2] if pt else None
        exp_tool = sc.get("expected_tool")
        if exp_tool is not None:
            tool_expected_count += 1
            if tool_name == exp_tool:
                correct_tool_chosen += 1

        passed, detail = grade_agent_outcome(sc, final_replies[i], tool_name)
        per_item_pass.append(1 if passed else 0)
        grp = str(sc["group"])
        by_group.setdefault(grp, []).append(passed)
        rows.append({
            "id": sc["id"],
            "group": grp,
            "routed_mode": chosen_modes[i],
            "passed": passed,
            "detail": detail,
            "turn1": turn1_replies[i][:140],
            "tool": f"{tool_name}({tool_arg})" if tool_name else None,
            "tool_out": tool_out[:100] if tool_out else None,
            "final_reply": final_replies[i][:140],
        })

    n_pass = sum(per_item_pass)
    grp_summary = {
        g: {"passed": sum(v), "total": len(v), "acc": round(sum(v) / max(1, len(v)), 4)}
        for g, v in by_group.items()
    }
    return {
        "total_passed": n_pass,
        "total_tasks": len(rows),
        "overall_acc": round(n_pass / max(1, len(rows)), 4),
        "score_str": f"{n_pass}/{len(rows)}",
        "tool_calls_made": tool_calls_made,
        "correct_tool_rate": round(correct_tool_chosen / max(1, tool_expected_count), 4),
        "by_group": grp_summary,
        "per_item_pass": per_item_pass,
        "eval_sec": round(time.perf_counter() - t0, 2),
        "rows": rows,
    }
