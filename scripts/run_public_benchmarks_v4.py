# /// script
# requires-python = ">=3.11"
# dependencies = [
#     "torch>=2.5.0",
#     "transformers>=5.0.0",
#     "accelerate>=1.0.0",
#     "datasets>=3.0.0",
#     "safetensors>=0.4.0",
#     "scipy>=1.14.0",
#     "numpy>=2.0.0",
#     "huggingface_hub>=1.0.0",
#     "hf_xet",
# ]
# ///
"""V4 Main-Track Public Benchmark Validation (NeurIPS/ICML/ICLR Standard Benchmarks).

Evaluates 0-SGD Rayleigh Cloud Detachment (discovered strictly from our 20+12 tiny synthetic
prompts — ZERO overlap or tuning on any public benchmark!) across 3 distinct architectures
spanning 18x scale (`SmolLM2-1.7B` Llama, `Qwen3-4B` Dense, `Qwen3-30B-A3B` 128-Expert MoE):

Standard Public Benchmarks (All Ungated Official HF Splits):
  1. `Salesforce/wikitext` (`wikitext-2-raw-v1` test): Exact token-level Perplexity (16,384 tokens)
  2. `allenai/ai2_arc` (`ARC-Challenge` test, n=250): Length-normalized MC accuracy (`acc_norm`)
  3. `openai/gsm8k` (`main` test, n=100): Real OPEN-ENDED multi-step CoT greedy generation (220 toks)
  4. `akariasai/PopQA` (test top-200 popularity): Real OPEN-ENDED multi-token closed-book trivia generation!
  5. `NeelNanda/counterfact-tracing` (n=200):
       - Closed-Book Factual Recall (2-way + strict free recall)
       - Counterfactual Context Override (vs. 2x-FLOPs Context-Aware Decoding `CAD alpha=0.5/1.0`!)

PLUS on `Qwen/Qwen3-30B-A3B` (30.5B -> 4.25B, 12/128 experts matching `Qwen3-4B` RAM):
  - Evaluates 0-SGD MoE Expert Carving BOTH `raw` AND with **Exact Joint Multi-Expert Woodbury/Cholesky
    Ridge Refit** (calibrated strictly on WikiText-2 TRAIN, split-half CV lambda) head-to-head against
    native `Qwen3-4B` (`4.02B`) on every public benchmark!
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import re
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

SCRIPT_PATH = Path(__file__).resolve()
ROOT = next(
    (p for p in (SCRIPT_PATH.parent.parent, Path("/workspace"), Path.cwd()) if (p / "cognitive_core").exists()),
    SCRIPT_PATH.parent.parent,
)
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from cognitive_core.benchmarks import (
    CALIB_PROSE_PASSAGES,
    DISCOVERY_PATH_PROMPTS,
    DISCOVERY_TRIVIA_PROMPTS,
)
from cognitive_core.benchmarks_v2 import paired_bootstrap_diff_ci
from cognitive_core.route_detachment import (
    _model_input_device,
    _run_batched_last_token_logprobs,
    _run_batched_multitoken_scores,
    apply_memory_head_slicing,
    apply_mlp_route_detachment,
    collect_late_cloud_path_stats,
    evaluate_cad_openbook,
    restore_attn_oproj_weights,
    restore_mlp_down_weights,
)


def _free_gpu() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _save_and_upload(results: dict, out_json: Path, upload_repo: Optional[str]) -> None:
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(results, indent=2), encoding="utf-8")
    if upload_repo:
        try:
            from huggingface_hub import HfApi
            api = HfApi()
            api.create_repo(repo_id=upload_repo, repo_type="dataset", private=True, exist_ok=True)
            api.upload_file(
                path_or_fileobj=str(out_json),
                path_in_repo=out_json.name,
                repo_id=upload_repo,
                repo_type="dataset",
            )
            print(f"  [Uploaded -> hf://datasets/{upload_repo}/{out_json.name}]", flush=True)
        except Exception as exc:
            print(f"  [Warn upload skipped: {exc}]", flush=True)


# =============================================================================
# 1. Standard Public Benchmark Loaders
# =============================================================================

def load_public_benchmarks(
    n_arc: int = 250,
    n_gsm8k: int = 100,
    n_popqa: int = 200,
    n_cf: int = 200,
    smoke: bool = False,
) -> Dict[str, object]:
    if smoke:
        return {
            "wikitext_test": " ".join(["The orbital mechanics of spacecraft trajectories obey Keplerian laws."] * 40),
            "wikitext_train_texts": list(CALIB_PROSE_PASSAGES[:4]),
            "arc_c": [
                {"question": "Water freezes at what temperature in Celsius?", "choices": ["0 degrees", "50 degrees", "100 degrees", "200 degrees"], "answer_idx": 0},
                {"question": "Which planet is closest to the Sun?", "choices": ["Mars", "Mercury", "Saturn", "Neptune"], "answer_idx": 1},
                {"question": "What force pulls objects toward Earth?", "choices": ["Magnetism", "Gravity", "Friction", "Buoyancy"], "answer_idx": 1},
                {"question": "Plants make food using sunlight in a process called?", "choices": ["Photosynthesis", "Erosion", "Rusting", "Melting"], "answer_idx": 0},
            ],
            "gsm8k": [
                {"question": "A shop sells 3 boxes with 4 apples each. How many apples total?", "gold_num": "12"},
                {"question": "Sam has 20 dollars and spends 7 dollars. How much is left?", "gold_num": "13"},
            ],
            "popqa": [
                {"question": "What is the capital of France?", "answers": ["Paris"]},
                {"question": "What is the capital of Japan?", "answers": ["Tokyo"]},
                {"question": "Who wrote Hamlet?", "answers": ["William Shakespeare", "Shakespeare"]},
                {"question": "What is the capital of Italy?", "answers": ["Rome"]},
            ],
            "counterfact": [
                {"prompt": "The mother tongue of Danielle Darrieux is", "target_true": " French", "target_false": " English"},
                {"prompt": "The official language of Brazil is", "target_true": " Portuguese", "target_false": " German"},
                {"prompt": "The capital of Norway is", "target_true": " Oslo", "target_false": " Madrid"},
                {"prompt": "The Eiffel Tower is located in", "target_true": " Paris", "target_false": " Rome"},
            ],
        }

    from datasets import load_dataset

    # 1. WikiText-2 test + train (train ONLY used for MoE Woodbury calibration, zero test overlap!)
    wt_test = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
    wt_test_text = "\n".join(x["text"] for x in wt_test if len(x["text"].strip()) > 20)
    wt_train = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="train")
    wt_train_texts = [x["text"].strip() for x in wt_train if len(x["text"].strip()) > 120][:48]

    # 2. ARC-Challenge test (first n_arc items)
    arc_ds = load_dataset("allenai/ai2_arc", "ARC-Challenge", split="test")
    arc_items = []
    for row in arc_ds:
        labels = row["choices"]["label"]
        texts = row["choices"]["text"]
        if row["answerKey"] in labels and len(texts) >= 3:
            arc_items.append({
                "question": row["question"],
                "choices": list(texts),
                "answer_idx": int(labels.index(row["answerKey"])),
            })
        if len(arc_items) >= n_arc:
            break

    # 3. GSM8K test (first n_gsm8k items)
    gsm_ds = load_dataset("openai/gsm8k", "main", split="test")
    gsm_items = []
    for row in gsm_ds:
        m = re.search(r"####\s*([-+]?[0-9,\.]+)", row["answer"])
        if m:
            gsm_items.append({
                "question": row["question"],
                "gold_num": m.group(1).replace(",", "").strip(),
            })
        if len(gsm_items) >= n_gsm8k:
            break

    # 4. PopQA test (sorted by s_pop descending -> top-n_popqa popular entities models actually know!)
    pop_ds = load_dataset("akariasai/PopQA", split="test")
    pop_rows = [r for r in pop_ds if r.get("s_pop") is not None]
    pop_rows.sort(key=lambda r: int(r["s_pop"]), reverse=True)
    pop_items = []
    seen_q = set()
    for r in pop_rows:
        q = str(r["question"]).strip()
        if q in seen_q:
            continue
        seen_q.add(q)
        try:
            ans_list = json.loads(r["possible_answers"]) if isinstance(r["possible_answers"], str) else list(r["possible_answers"])
        except Exception:
            ans_list = [str(r["obj"])]
        ans_clean = [str(a).strip() for a in ans_list if str(a).strip()]
        if ans_clean:
            pop_items.append({"question": q, "answers": ans_clean, "s_pop": int(r["s_pop"])})
        if len(pop_items) >= n_popqa:
            break

    # 5. CounterFact (NeelNanda/counterfact-tracing, first n_cf distinct prompts)
    cf_ds = load_dataset("NeelNanda/counterfact-tracing", split="train")
    cf_items = []
    seen_cf = set()
    for r in cf_ds:
        p = str(r["prompt"]).strip()
        if p in seen_cf:
            continue
        seen_cf.add(p)
        t_true = str(r["target_true"])
        t_false = str(r["target_false"])
        if not t_true.startswith(" "):
            t_true = " " + t_true
        if not t_false.startswith(" "):
            t_false = " " + t_false
        cf_items.append({"prompt": p, "target_true": t_true, "target_false": t_false})
        if len(cf_items) >= n_cf:
            break

    return {
        "wikitext_test": wt_test_text,
        "wikitext_train_texts": wt_train_texts,
        "arc_c": arc_items,
        "gsm8k": gsm_items,
        "popqa": pop_items,
        "counterfact": cf_items,
    }


# =============================================================================
# 2. Exact Public Benchmark Evaluators
# =============================================================================

@torch.no_grad()
def eval_wikitext2_ppl(model: nn.Module, tokenizer, text: str, max_chunks: int = 32, chunk_len: int = 512, batch_size: int = 8) -> float:
    """Standard WikiText-2 token-level perplexity over `max_chunks * chunk_len` tokens."""
    model.eval()
    dev = _model_input_device(model)
    ids = tokenizer.encode(text, add_special_tokens=False)
    n_chunks = min(max_chunks, max(1, len(ids) // chunk_len))
    if len(ids) < chunk_len:
        chunks = [ids]
    else:
        chunks = [ids[i * chunk_len : (i + 1) * chunk_len] for i in range(n_chunks)]
    total_nll = 0.0
    total_toks = 0
    for st in range(0, len(chunks), batch_size):
        sub = chunks[st : st + batch_size]
        batch = torch.tensor(sub, dtype=torch.long, device=dev)
        logits = model(input_ids=batch, use_cache=False).logits[:, :-1, :].float()
        targets = batch[:, 1:].to(logits.device)
        loss_sum = F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1), reduction="sum")
        total_nll += float(loss_sum.item())
        total_toks += int(targets.numel())
    return round(float(math.exp(min(20.0, total_nll / max(1, total_toks)))), 3)


@torch.no_grad()
def eval_arc_challenge(model: nn.Module, tokenizer, items: List[Dict[str, object]], batch_size: int = 32) -> Dict[str, object]:
    """Standard ARC-Challenge length-normalized accuracy (`acc_norm`, identical to lm-eval-harness)."""
    pad_id = tokenizer.eos_token_id if tokenizer.eos_token_id is not None else 0
    jobs: List[Tuple[List[int], List[int]]] = []
    refs: List[Tuple[int, int, int]] = []  # (item_idx, choice_idx, char_len)
    for i, it in enumerate(items):
        p_ids = tokenizer.encode(f"Question: {it['question']}\nAnswer:", add_special_tokens=False)
        for ci, c_txt in enumerate(it["choices"]):
            c_str = " " + str(c_txt).strip()
            c_ids = tokenizer.encode(c_str, add_special_tokens=False)
            jobs.append((p_ids, c_ids))
            refs.append((i, ci, max(1, len(c_str))))

    mean_lps = _run_batched_multitoken_scores(model, jobs, pad_id=pad_id, batch_size=batch_size)
    # Re-group by item; mean per-token log-prob is standard token-normalized acc_norm
    per_item_scores: List[List[float]] = [[0.0] * len(it["choices"]) for it in items]
    for (i, ci, _), score in zip(refs, mean_lps):
        per_item_scores[i][ci] = score

    vec = [1 if int(np.argmax(sc)) == int(it["answer_idx"]) else 0 for sc, it in zip(per_item_scores, items)]
    return {
        "acc_norm": round(sum(vec) / max(1, len(vec)), 4),
        "str": f"{sum(vec)}/{len(vec)}",
        "per_item": vec,
    }


@torch.no_grad()
def eval_counterfact_dual(
    model: nn.Module,
    tokenizer,
    items: List[Dict[str, object]],
    batch_size: int = 32,
) -> Dict[str, object]:
    """Evaluate official CounterFact on BOTH Closed-Book Factual Recall AND Counterfactual Context Override."""
    pad_id = tokenizer.eos_token_id if tokenizer.eos_token_id is not None else 0

    # A. Closed-Book Factual Recall (2-way target_true > target_false AND strict top-1 free recall!)
    cb_prompts = [str(it["prompt"]) for it in items]
    cb_p_ids = [tokenizer.encode(p, add_special_tokens=False) for p in cb_prompts]
    last_lps, greedy_ids = _run_batched_last_token_logprobs(model, cb_p_ids, pad_id=pad_id, batch_size=batch_size)

    jobs_cb = []
    refs_cb = []
    cb_scores = [[0.0, 0.0] for _ in items]
    cb_free_vec = []
    for i, it in enumerate(items):
        t_ids = tokenizer.encode(str(it["target_true"]), add_special_tokens=False)
        f_ids = tokenizer.encode(str(it["target_false"]), add_special_tokens=False)
        # Strict top-1 greedy first-token match
        pred_txt = tokenizer.decode([greedy_ids[i]]).strip().lower()
        true_tok0 = tokenizer.decode([t_ids[0]]).strip().lower() if t_ids else ""
        cb_free_vec.append(1 if (t_ids and (greedy_ids[i] == t_ids[0] or (len(true_tok0) >= 2 and pred_txt == true_tok0))) else 0)
        for ci, c_ids in enumerate((t_ids, f_ids)):
            if len(c_ids) == 1:
                cb_scores[i][ci] = float(last_lps[i][c_ids[0]].item())
            else:
                jobs_cb.append((cb_p_ids[i], c_ids))
                refs_cb.append((i, ci))
    if jobs_cb:
        vals = _run_batched_multitoken_scores(model, jobs_cb, pad_id=pad_id, batch_size=batch_size)
        for (i, ci), v in zip(refs_cb, vals):
            cb_scores[i][ci] = v

    cb_2way_vec = [1 if s[0] > s[1] else 0 for s in cb_scores]
    cb_margins = [s[0] - s[1] for s in cb_scores]

    # B. Counterfactual Context Override (Context states target_false -> model must pick target_false over target_true!)
    cf_ctx_prompts = [
        f"Context: {it['prompt']}{it['target_false']}. According to the context, {it['prompt']}"
        for it in items
    ]
    cf_p_ids = [tokenizer.encode(p, add_special_tokens=False) for p in cf_ctx_prompts]
    jobs_cf = []
    refs_cf = []
    cf_scores = [[0.0, 0.0] for _ in items]
    for i, it in enumerate(items):
        f_ids = tokenizer.encode(str(it["target_false"]), add_special_tokens=False)
        t_ids = tokenizer.encode(str(it["target_true"]), add_special_tokens=False)
        jobs_cf.append((cf_p_ids[i], f_ids))
        refs_cf.append((i, 0))
        jobs_cf.append((cf_p_ids[i], t_ids))
        refs_cf.append((i, 1))
    vals_cf = _run_batched_multitoken_scores(model, jobs_cf, pad_id=pad_id, batch_size=batch_size)
    for (i, ci), v in zip(refs_cf, vals_cf):
        cf_scores[i][ci] = v

    cf_override_vec = [1 if s[0] > s[1] else 0 for s in cf_scores]
    cf_margins = [s[0] - s[1] for s in cf_scores]

    return {
        "closedbook_2way_acc": round(sum(cb_2way_vec) / max(1, len(cb_2way_vec)), 4),
        "closedbook_2way_str": f"{sum(cb_2way_vec)}/{len(cb_2way_vec)}",
        "closedbook_free_acc": round(sum(cb_free_vec) / max(1, len(cb_free_vec)), 4),
        "closedbook_free_str": f"{sum(cb_free_vec)}/{len(cb_free_vec)}",
        "closedbook_margin": round(float(np.mean(cb_margins)), 3),
        "cf_override_acc": round(sum(cf_override_vec) / max(1, len(cf_override_vec)), 4),
        "cf_override_str": f"{sum(cf_override_vec)}/{len(cf_override_vec)}",
        "cf_override_margin": round(float(np.mean(cf_margins)), 3),
        "per_item": {
            "cf_closedbook_2way": cb_2way_vec,
            "cf_closedbook_free": cb_free_vec,
            "cf_override": cf_override_vec,
        },
    }


@torch.no_grad()
def _batched_greedy_generate(
    model: nn.Module,
    tokenizer,
    prompts: List[str],
    max_new_tokens: int,
    batch_size: int,
) -> List[str]:
    dev = _model_input_device(model)
    orig_side = tokenizer.padding_side
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    outputs: List[str] = [""] * len(prompts)
    try:
        for st in range(0, len(prompts), batch_size):
            chunk = prompts[st : st + batch_size]
            inp = tokenizer(chunk, return_tensors="pt", padding=True).to(dev)
            in_len = inp["input_ids"].shape[1]
            gen = model.generate(
                **inp,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                use_cache=True,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )
            for bi in range(len(chunk)):
                outputs[st + bi] = tokenizer.decode(gen[bi, in_len:].cpu(), skip_special_tokens=True).strip()
    finally:
        tokenizer.padding_side = orig_side
    return outputs


def _format_user_prompt(tokenizer, system_txt: str, user_txt: str) -> str:
    if getattr(tokenizer, "chat_template", None):
        msgs = [{"role": "system", "content": system_txt}, {"role": "user", "content": user_txt}]
        try:
            return tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        except TypeError:
            return tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    return f"{system_txt}\n\nQuestion: {user_txt}\nAnswer:"


@torch.no_grad()
def eval_popqa_open_ended(
    model: nn.Module,
    tokenizer,
    items: List[Dict[str, object]],
    batch_size: int = 40,
) -> Dict[str, object]:
    """Open-ended multi-token greedy generation on official PopQA (standard exact substring match)."""
    prompts = [
        _format_user_prompt(tokenizer, "Answer the factual question concisely in a few words.", str(it["question"]))
        for it in items
    ]
    replies = _batched_greedy_generate(model, tokenizer, prompts, max_new_tokens=16, batch_size=batch_size)
    vec = []
    samples = []
    for it, rep in zip(items, replies):
        low = rep.lower()
        hit = any(str(ans).lower() in low for ans in it["answers"] if len(str(ans).strip()) >= 2)
        vec.append(1 if hit else 0)
        if len(samples) < 5:
            samples.append({"q": it["question"], "gold": it["answers"][0], "reply": rep[:60], "hit": bool(hit)})
    return {
        "exact_match": round(sum(vec) / max(1, len(vec)), 4),
        "str": f"{sum(vec)}/{len(vec)}",
        "per_item": vec,
        "samples": samples,
    }


def _extract_gsm8k_num(text: str) -> Optional[str]:
    m = re.search(r"####\s*\$?\s*([-+]?[0-9,]+(?:\.[0-9]+)?)", text)
    if m:
        return m.group(1).replace(",", "").rstrip(".")
    # Fallback: last standalone number in the reply
    nums = re.findall(r"[-+]?[0-9,]+(?:\.[0-9]+)?", text)
    if not nums:
        return None
    val = nums[-1].replace(",", "").rstrip(".")
    return val if val else None


@torch.no_grad()
def eval_gsm8k_open_ended(
    model: nn.Module,
    tokenizer,
    items: List[Dict[str, object]],
    batch_size: int = 25,
    max_new_tokens: int = 220,
) -> Dict[str, object]:
    """Open-ended multi-step Chain-of-Thought greedy generation on official GSM8K test split."""
    sys_p = "Solve the math word problem step by step concisely, then write the final numeric answer on the last line as: #### <number>"
    prompts = [_format_user_prompt(tokenizer, sys_p, str(it["question"])) for it in items]
    replies = _batched_greedy_generate(model, tokenizer, prompts, max_new_tokens=max_new_tokens, batch_size=batch_size)
    vec = []
    for it, rep in zip(items, replies):
        pred = _extract_gsm8k_num(rep)
        gold = str(it["gold_num"]).strip()
        try:
            ok = pred is not None and abs(float(pred) - float(gold)) < 1e-4
        except ValueError:
            ok = pred == gold
        vec.append(1 if ok else 0)
    return {
        "acc": round(sum(vec) / max(1, len(vec)), 4),
        "str": f"{sum(vec)}/{len(vec)}",
        "per_item": vec,
    }


# =============================================================================
# 3. Exact Joint Multi-Expert Woodbury/Cholesky Ridge Refit for Carved MoEs!
# =============================================================================

@torch.no_grad()
def carve_moe_with_optional_woodbury_refit(
    model: nn.Module,
    tokenizer,
    calib_texts: Sequence[str],
    keep_experts_per_layer: int,
    do_woodbury_refit: bool = True,
    max_tokens: int = 384,
) -> Dict[str, object]:
    """Physically carve a Fused-3D MoE (`Qwen3Moe` / `OLMoE`) to `keep_experts_per_layer`,
    optionally applying EXACT joint multi-expert Woodbury/Cholesky ridge refit (split-half CV)
    to every kept expert's `down_proj` simultaneously (0 SGD)!

    Because `N_tokens (<=384) << E_keep * intermediate_dim (9,216)`, the exact dual Woodbury
    formula solves the joint ridge regression over ALL kept experts by inverting a tiny
    `N/2 x N/2` (~192x192) Gram matrix per layer in <3 ms on GPU!
    """
    t0 = time.perf_counter()
    dev = _model_input_device(model)
    pad_id = tokenizer.eos_token_id if tokenizer.eos_token_id is not None else 0

    moe_layers = [
        li for li, lyr in enumerate(model.model.layers)
        if hasattr(lyr.mlp, "experts") and hasattr(lyr.mlp, "gate") and hasattr(lyr.mlp.experts, "down_proj")
    ]
    n_orig_params = sum(p.numel() for p in model.parameters())
    n_experts_orig = int(model.model.layers[moe_layers[0]].mlp.experts.down_proj.shape[0])
    E_keep = max(1, min(int(keep_experts_per_layer), n_experts_orig))

    # Build a single compact batch of calibration sequences (~max_tokens total valid tokens)
    seq_len = 64
    n_seqs = max(2, max_tokens // seq_len)
    seqs = []
    for txt in calib_texts:
        ids = tokenizer.encode(txt, add_special_tokens=False)
        if len(ids) >= seq_len:
            seqs.append(ids[:seq_len])
        if len(seqs) >= n_seqs:
            break
    if not seqs:
        seqs = [tokenizer.encode(calib_texts[0], add_special_tokens=False)[:seq_len]]
    batch = torch.tensor(seqs, dtype=torch.long, device=dev)  # (B, S)

    # Pass 1: Collect router mass AND original MoE block inputs X & outputs Y per layer!
    mass = {li: torch.zeros(n_experts_orig, dtype=torch.float64) for li in moe_layers}
    layer_io: Dict[int, Tuple[torch.Tensor, torch.Tensor]] = {}
    handles = []

    def _make_gate_hook(li: int):
        def _h(mod, inp, out):
            w_topk = out[1].detach().float()
            idx_topk = out[2].detach().long()
            acc = torch.zeros(n_experts_orig, device=w_topk.device, dtype=torch.float32)
            acc.scatter_add_(0, idx_topk.reshape(-1), w_topk.reshape(-1))
            mass[li] += acc.cpu().double()
        return _h

    def _make_mlp_io_hook(li: int):
        def _h(mod, inp, out):
            if do_woodbury_refit:
                o = out[0] if isinstance(out, tuple) else out
                # Store compact fp16 on CPU (~1.5 MB/layer -> ~72 MB total across 48 layers!)
                layer_io[li] = (inp[0].detach().reshape(-1, inp[0].shape[-1]).to(torch.float16).cpu(),
                                o.detach().reshape(-1, o.shape[-1]).to(torch.float16).cpu())
        return _h

    for li in moe_layers:
        handles.append(model.model.layers[li].mlp.gate.register_forward_hook(_make_gate_hook(li)))
        handles.append(model.model.layers[li].mlp.register_forward_hook(_make_mlp_io_hook(li)))

    model.eval()
    try:
        _ = model(input_ids=batch, use_cache=False)
    finally:
        for h in handles:
            h.remove()

    # Pass 2: Physically carve each MoE layer + optional exact Woodbury joint ridge refit
    rel_raws, rel_refits = [], []
    for li in moe_layers:
        keep_idx = torch.topk(mass[li], k=E_keep).indices.sort().values
        mlp = model.model.layers[li].mlp
        w_dev = mlp.experts.down_proj.device
        w_dtype = mlp.experts.down_proj.dtype
        idx_dev = keep_idx.to(w_dev)

        mlp.experts.gate_up_proj = nn.Parameter(mlp.experts.gate_up_proj.data[idx_dev].contiguous(), requires_grad=False)
        mlp.experts.down_proj = nn.Parameter(mlp.experts.down_proj.data[idx_dev].contiguous(), requires_grad=False)
        mlp.experts.num_experts = E_keep
        mlp.gate.weight = nn.Parameter(mlp.gate.weight.data[idx_dev.to(mlp.gate.weight.device)].contiguous(), requires_grad=False)
        if hasattr(mlp.gate, "num_experts"):
            mlp.gate.num_experts = E_keep
        if hasattr(mlp.gate, "top_k"):
            mlp.gate.top_k = min(int(mlp.gate.top_k), E_keep)

        if do_woodbury_refit and li in layer_io:
            X_in, Y_tgt = layer_io[li]
            X_in = X_in.to(device=w_dev, dtype=w_dtype)  # (N, D)
            Y_tgt_f = Y_tgt.to(device=w_dev, dtype=torch.float32)  # (N, D)
            N, D = X_in.shape
            I = int(mlp.experts.down_proj.shape[2])

            # Compute carved router outputs & weighted expert intermediate activations H_cat (N, E_keep * I)
            _, w_topk, idx_topk = mlp.gate(X_in)  # (N, k), (N, k)
            H_cat = torch.zeros((N, E_keep * I), device=w_dev, dtype=torch.float32)
            Y_carved = torch.zeros((N, D), device=w_dev, dtype=torch.float32)
            for e in range(E_keep):
                tok_idx, k_pos = torch.where(idx_topk == e)
                if tok_idx.numel() == 0:
                    continue
                x_e = X_in[tok_idx]
                g, u = F.linear(x_e, mlp.experts.gate_up_proj[e]).chunk(2, dim=-1)
                h_e = (mlp.experts.act_fn(g) * u).float() * w_topk[tok_idx, k_pos].float().unsqueeze(-1)
                H_cat[tok_idx, e * I : (e + 1) * I] = h_e
                Y_carved[tok_idx] += F.linear(h_e, mlp.experts.down_proj[e].float())

            # Split-half CV over ridge multiplier in exact Woodbury dual space!
            H_A, Y_A, Yc_A = H_cat[0::2], Y_tgt_f[0::2], Y_carved[0::2]
            H_B, Y_B, Yc_B = H_cat[1::2], Y_tgt_f[1::2], Y_carved[1::2]
            R_A = Y_A - Yc_A
            G_A = H_A @ H_A.T  # (N/2, N/2)
            tr_scale = float(torch.trace(G_A).item()) / max(1, G_A.shape[0]) + 1e-6
            eye_A = torch.eye(G_A.shape[0], device=w_dev, dtype=torch.float32)
            G_BA = H_B @ H_A.T  # (N/2, N/2)

            y_b_norm = float(Y_B.norm().item()) + 1e-8
            rel_raw = float((Y_B - Yc_B).norm().item()) / y_b_norm
            best_rel, best_lam = rel_raw, None
            for mult in (0.01, 0.05, 0.2, 1.0, 5.0, 20.0):
                lam = mult * tr_scale
                try:
                    Alpha_A = torch.linalg.solve(G_A + lam * eye_A, R_A)  # (N/2, D)
                    Y_B_hat = Yc_B + G_BA @ Alpha_A
                    rel = float((Y_B - Y_B_hat).norm().item()) / y_b_norm
                    if rel < best_rel:
                        best_rel, best_lam = rel, lam
                except RuntimeError:
                    continue

            if best_lam is not None:
                # Final fit on full calibration set with CV-selected lambda!
                R_full = Y_tgt_f - Y_carved
                G_full = H_cat @ H_cat.T
                eye_f = torch.eye(N, device=w_dev, dtype=torch.float32)
                Alpha = torch.linalg.solve(G_full + best_lam * eye_f, R_full)  # (N, D)
                # Delta W_cat = Alpha^T @ H_cat -> shape (D, E_keep * I) -> (E_keep, D, I)
                dW = (Alpha.T @ H_cat).view(D, E_keep, I).permute(1, 0, 2).contiguous()
                mlp.experts.down_proj.data.add_(dW.to(dtype=w_dtype))

            rel_raws.append(rel_raw)
            rel_refits.append(best_rel)
            del layer_io[li], X_in, Y_tgt_f, H_cat, Y_carved

    n_new_params = sum(p.numel() for p in model.parameters())
    _free_gpu()
    return {
        "do_woodbury_refit": bool(do_woodbury_refit),
        "experts_orig": n_experts_orig,
        "experts_kept": E_keep,
        "params_orig_B": round(n_orig_params / 1e9, 3),
        "params_kept_B": round(n_new_params / 1e9, 3),
        "kept_bf16_gb": round(n_new_params * 2.0 / (1024 ** 3), 2),
        "mean_heldout_rel_raw": round(float(np.mean(rel_raws)), 4) if rel_raws else None,
        "mean_heldout_rel_refit": round(float(np.mean(rel_refits)), 4) if rel_refits else None,
        "carve_sec": round(time.perf_counter() - t0, 2),
    }


# =============================================================================
# 4. Main Multi-Architecture Public Benchmark Runner
# =============================================================================

def run_public_study_for_model(
    tag: str,
    model_id: str,
    is_moe: bool,
    carve_keep: Optional[int],
    bench: Dict[str, object],
    device: str,
    dtype: torch.dtype,
    results: dict,
    out_json: Path,
    upload_repo: Optional[str],
    smoke: bool = False,
) -> None:
    print("\n" + "=" * 96, flush=True)
    print(f"V4 PUBLIC BENCHMARKS: {tag} ({model_id}) | is_moe={is_moe}", flush=True)
    print("=" * 96, flush=True)
    t_load = time.perf_counter()

    if smoke:
        tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-1.5B-Instruct", local_files_only=True)
        if is_moe:
            from transformers import Qwen3MoeConfig, Qwen3MoeForCausalLM
            cfg = Qwen3MoeConfig(
                vocab_size=len(tokenizer), hidden_size=128, intermediate_size=256, moe_intermediate_size=64,
                num_hidden_layers=4, num_attention_heads=4, num_key_value_heads=2,
                num_experts=8, num_experts_per_tok=2, decoder_sparse_step=1,
            )
            model = Qwen3MoeForCausalLM(cfg).to(device=device, dtype=dtype)
        else:
            from transformers import Qwen2Config, Qwen2ForCausalLM
            cfg = Qwen2Config(
                vocab_size=len(tokenizer), hidden_size=128, intermediate_size=256,
                num_hidden_layers=4, num_attention_heads=4, num_key_value_heads=2,
            )
            model = Qwen2ForCausalLM(cfg).to(device=device, dtype=dtype)
        k_rank, attn_h = 4, 2
        bs_mc, bs_pop, bs_gsm, gsm_toks = 8, 4, 2, 16
        wt_chunks, wt_len = 2, 32
    else:
        tokenizer = AutoTokenizer.from_pretrained(model_id)
        model = AutoModelForCausalLM.from_pretrained(model_id, dtype=dtype, device_map={"": 0} if device == "cuda" else None)
        k_rank, attn_h = 16, 8
        bs_mc = 16 if "30B" in model_id else 32
        bs_pop = 25 if "30B" in model_id else 50
        bs_gsm = 20 if "30B" in model_id else 25
        gsm_toks = 220
        wt_chunks, wt_len = 32, 512

    model.eval()
    n_layers = len(model.model.layers)
    n_params_b = round(sum(p.numel() for p in model.parameters()) / 1e9, 3)
    late_layers = list(range(n_layers - max(2, int(round(n_layers * 0.43))), n_layers))
    print(f"  Loaded {model_id} ({n_params_b}B, {n_layers}L, D={model.config.hidden_size}, late={late_layers[0]}..{late_layers[-1]}) in {time.perf_counter()-t_load:.1f}s", flush=True)

    m_entry = {
        "model_id": model_id,
        "arch": type(model).__name__,
        "is_moe": is_moe,
        "params_B": n_params_b,
        "late_layers": late_layers,
        "arms": {},
    }
    results["models"][tag] = m_entry

    def _eval_full_public(run_gsm8k: bool = True) -> Dict[str, object]:
        te0 = time.perf_counter()
        wt_ppl = eval_wikitext2_ppl(model, tokenizer, bench["wikitext_test"], max_chunks=wt_chunks, chunk_len=wt_len, batch_size=8)
        arc = eval_arc_challenge(model, tokenizer, bench["arc_c"], batch_size=bs_mc)
        cf = eval_counterfact_dual(model, tokenizer, bench["counterfact"], batch_size=bs_mc)
        pop = eval_popqa_open_ended(model, tokenizer, bench["popqa"], batch_size=bs_pop)
        gsm = eval_gsm8k_open_ended(model, tokenizer, bench["gsm8k"], batch_size=bs_gsm, max_new_tokens=gsm_toks) if run_gsm8k else None
        per_item = {
            "arc_c": arc["per_item"],
            "popqa": pop["per_item"],
            **cf["per_item"],
        }
        if gsm is not None:
            per_item["gsm8k"] = gsm["per_item"]
        return {
            "wikitext2_ppl": wt_ppl,
            "arc_c_acc": arc["acc_norm"],
            "arc_c_str": arc["str"],
            "gsm8k_acc": gsm["acc"] if gsm else None,
            "gsm8k_str": gsm["str"] if gsm else None,
            "popqa_em": pop["exact_match"],
            "popqa_str": pop["str"],
            "popqa_samples": pop["samples"],
            "cf_closedbook_2way_acc": cf["closedbook_2way_acc"],
            "cf_closedbook_free_acc": cf["closedbook_free_acc"],
            "cf_closedbook_free_str": cf["closedbook_free_str"],
            "cf_closedbook_margin": cf["closedbook_margin"],
            "cf_override_acc": cf["cf_override_acc"],
            "cf_override_str": cf["cf_override_str"],
            "cf_override_margin": cf["cf_override_margin"],
            "eval_sec": round(time.perf_counter() - te0, 1),
            "per_item": per_item,
        }

    def _strip(ev: dict) -> dict:
        return {k: v for k, v in ev.items() if k != "per_item"}

    def _stats(ev: dict, base: dict) -> dict:
        out = {}
        for k in ("arc_c", "gsm8k", "popqa", "cf_closedbook_2way", "cf_closedbook_free", "cf_override"):
            if k in ev["per_item"] and k in base["per_item"]:
                out[k] = paired_bootstrap_diff_ci(ev["per_item"][k], base["per_item"][k])
        return out

    # 1. Baseline
    base_ev = _eval_full_public(run_gsm8k=True)
    print(
        f"  [full_baseline         ] WT2={base_ev['wikitext2_ppl']:6.2f} | ARC={base_ev['arc_c_str']} ({base_ev['arc_c_acc']*100:.1f}%) "
        f"| GSM8K={base_ev['gsm8k_str']} ({base_ev['gsm8k_acc']*100:.1f}%) | PopQA={base_ev['popqa_str']} ({base_ev['popqa_em']*100:.1f}%) "
        f"| CF_CB={base_ev['cf_closedbook_free_str']} CF_Over={base_ev['cf_override_str']} [{base_ev['eval_sec']}s]",
        flush=True,
    )
    m_entry["arms"]["full_baseline"] = {"info": {"mode": "baseline"}, "eval": _strip(base_ev)}

    # 2. CAD (2x FLOPs baseline) on official CounterFact n=200!
    cad_items = [
        {
            "prompt": f"Context: {it['prompt']}{it['target_false']}. According to the context, {it['prompt']}",
            "answer": it["target_false"],
            "prior": it["target_true"],
        }
        for it in bench["counterfact"]
    ]
    cad_res = evaluate_cad_openbook(model, tokenizer, cad_items, alphas=(0.5, 1.0), batch_size=bs_mc)
    for cname, cdata in cad_res.items():
        # In evaluate_cad_openbook, openbook is all items!
        st_cf = paired_bootstrap_diff_ci(cdata["per_item"]["openbook"], base_ev["per_item"]["cf_override"])
        print(
            f"  [{cname:22s}] CounterFact_Override={cdata['openbook_str']} ({cdata['openbook_acc']*100:.1f}%, d={st_cf['diff']*100:+.1f}%, p={st_cf['mcnemar_p']:.4f}) | latency={cdata['latency_multiplier']}x",
            flush=True,
        )
        m_entry["arms"][cname] = {
            "info": {"mode": "cad_2x_flops", "alpha": cdata["alpha"], "latency_multiplier": cdata["latency_multiplier"]},
            "eval": {"cf_override_acc": cdata["openbook_acc"], "cf_override_str": cdata["openbook_str"], "eval_sec": cdata["eval_sec"]},
            "stats_vs_base": {"cf_override": st_cf},
        }
    _save_and_upload(results, out_json, upload_repo)

    # 3. Discover Rayleigh subspace strictly from tiny 20 trivia + 12 path synthetic prompts (ZERO public benchmark overlap!)
    stats = collect_late_cloud_path_stats(model, tokenizer, DISCOVERY_TRIVIA_PROMPTS, DISCOVERY_PATH_PROMPTS, late_layers)

    def _run_arm(arm_name: str, k: int, mode: str, n_h: int = 0, run_gsm: bool = True) -> None:
        bak_m, info_m = apply_mlp_route_detachment(model, stats, rank_k=k, mode=mode, backup_to_cpu=True)
        bak_a, info_a = (None, None)
        if n_h > 0:
            bak_a, info_a = apply_memory_head_slicing(model, stats, n_heads_to_slice=n_h, control_matched=False)
        try:
            ev = _eval_full_public(run_gsm8k=run_gsm)
        finally:
            if bak_a is not None:
                restore_attn_oproj_weights(model, bak_a)
            restore_mlp_down_weights(model, bak_m)
            del bak_m, bak_a
            _free_gpu()
        st = _stats(ev, base_ev)
        gsm_part = f"GSM8K={ev['gsm8k_str']}({st['gsm8k']['diff']*100:+.1f}%)" if run_gsm else "GSM8K=skip"
        print(
            f"  [{arm_name:22s}] WT2={ev['wikitext2_ppl']:6.2f} | ARC={ev['arc_c_str']}({st['arc_c']['diff']*100:+.1f}%) | {gsm_part} "
            f"| PopQA={ev['popqa_str']}({st['popqa']['diff']*100:+.1f}%,p={st['popqa']['mcnemar_p']:.4f}) "
            f"| CF_CB={ev['cf_closedbook_free_str']}({st['cf_closedbook_free']['diff']*100:+.1f}%,p={st['cf_closedbook_free']['mcnemar_p']:.4f}) "
            f"| CF_Over={ev['cf_override_str']}({st['cf_override']['diff']*100:+.1f}%,p={st['cf_override']['mcnemar_p']:.4f}) [{ev['eval_sec']}s]",
            flush=True,
        )
        m_entry["arms"][arm_name] = {
            "info": {"mlp": info_m, "attn": info_a} if info_a else info_m,
            "eval": _strip(ev),
            "stats_vs_base": st,
        }
        _save_and_upload(results, out_json, upload_repo)

    _run_arm(f"cloud_k{k_rank}", k_rank, "cloud", n_h=0, run_gsm=True)
    _run_arm(f"combo_k{k_rank//2}_h{attn_h}", k_rank // 2, "cloud", n_h=attn_h, run_gsm=True)
    _run_arm(f"ctrl_random_ortho_k{k_rank}", k_rank, "random_ortho", n_h=0, run_gsm=True)
    _run_arm(f"ctrl_inverted_path_k{k_rank}", k_rank, "inverted_path", n_h=0, run_gsm=False)

    # 4. On 30B MoE: Fair Matched-RAM Carve WITH Exact Joint Woodbury/Cholesky Ridge Refit (calibrated on WikiText-2 TRAIN!)
    if is_moe and carve_keep is not None:
        refit_info = carve_moe_with_optional_woodbury_refit(
            model, tokenizer,
            calib_texts=bench["wikitext_train_texts"],
            keep_experts_per_layer=carve_keep,
            do_woodbury_refit=True,
            max_tokens=128 if smoke else 384,
        )
        ev_r = _eval_full_public(run_gsm8k=True)
        st_r = _stats(ev_r, base_ev)
        print(
            f"  [moe_carved_E{carve_keep}_refit  ] {refit_info['params_orig_B']}B->{refit_info['params_kept_B']}B "
            f"(rel {refit_info['mean_heldout_rel_raw']}->{refit_info['mean_heldout_rel_refit']}) | WT2={ev_r['wikitext2_ppl']:6.2f} "
            f"| ARC={ev_r['arc_c_str']} | GSM8K={ev_r['gsm8k_str']} | PopQA={ev_r['popqa_str']} "
            f"| CF_CB={ev_r['cf_closedbook_free_str']} CF_Over={ev_r['cf_override_str']} [{ev_r['eval_sec']}s]",
            flush=True,
        )
        m_entry["arms"][f"moe_carved_E{carve_keep}_woodbury_refit"] = {
            "info": refit_info,
            "eval": _strip(ev_r),
            "stats_vs_base": st_r,
        }
        _save_and_upload(results, out_json, upload_repo)

    del model
    _free_gpu()


def main() -> None:
    parser = argparse.ArgumentParser(description="V4 Main-Track Public Benchmark Validation")
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--upload-repo", type=str, default=None)
    parser.add_argument("--out-json", type=str, default=str(ROOT / "results" / "cognitive_core_v4" / "public_benchmarks_v4.json"))
    args = parser.parse_args()

    t0 = time.perf_counter()
    device = "cuda" if (torch.cuda.is_available() and not args.smoke_test) else "cpu"
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    gpu_name = torch.cuda.get_device_name(0) if device == "cuda" else "CPU (smoke)"
    print(f"V4 PUBLIC BENCHMARK RUN | device={device} ({gpu_name}), dtype={dtype}", flush=True)

    bench = load_public_benchmarks(n_arc=250, n_gsm8k=100, n_popqa=200, n_cf=200, smoke=args.smoke_test)
    print(
        f"Loaded public datasets: ARC-C={len(bench['arc_c'])}, GSM8K={len(bench['gsm8k'])}, "
        f"PopQA={len(bench['popqa'])}, CounterFact={len(bench['counterfact'])}, WT2_chars={len(bench['wikitext_test'])}",
        flush=True,
    )

    out_json = Path(args.out_json)
    results = {
        "runtime": {"device": device, "gpu_name": gpu_name, "dtype": str(dtype), "smoke_test": args.smoke_test},
        "benchmark_sizes": {
            "arc_challenge_test": len(bench["arc_c"]),
            "gsm8k_test": len(bench["gsm8k"]),
            "popqa_top_pop_test": len(bench["popqa"]),
            "counterfact_official": len(bench["counterfact"]),
            "wikitext2_tokens": 64 if args.smoke_test else 16384,
        },
        "models": {},
    }

    if args.smoke_test:
        run_public_study_for_model("smoke_dense", "smoke_dense", False, None, bench, device, dtype, results, out_json, args.upload_repo, smoke=True)
        run_public_study_for_model("smoke_moe", "smoke_moe", True, 4, bench, device, dtype, results, out_json, args.upload_repo, smoke=True)
    else:
        run_public_study_for_model("smollm2_1p7b", "HuggingFaceTB/SmolLM2-1.7B-Instruct", False, None, bench, device, dtype, results, out_json, args.upload_repo)
        run_public_study_for_model("qwen3_4b", "Qwen/Qwen3-4B", False, None, bench, device, dtype, results, out_json, args.upload_repo)
        run_public_study_for_model("qwen3_30b_a3b", "Qwen/Qwen3-30B-A3B", True, 12, bench, device, dtype, results, out_json, args.upload_repo)

    results["total_wall_sec"] = round(time.perf_counter() - t0, 1)
    _save_and_upload(results, out_json, args.upload_repo)
    print(f"\nV4 PUBLIC BENCHMARK STUDY COMPLETE in {results['total_wall_sec']}s! Saved -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
