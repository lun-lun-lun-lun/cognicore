"""Step 5: Closing the Track 6 (`qwen_zerobulk`) Open Question on Free Autoregressive Decoding.

Tests whether KL-distilled Merged LoRA Healing (`heal_collapsed_model_with_merged_lora`, 0 extra params)
cures the greedy token repetition loops observed in unhealed `-25%` O(1) KV-layer collapse during
`model.generate(use_cache=True)`, and maps the exact lossless free-generation threshold (`-10.7%` 3L vs `-25.0%` 7L):

  1. `full_baseline` (0% KV collapsed)
  2. `kv_3L_11pct_zs` (3 safest Dual-Probe layers collapsed zero-shot)
  3. `kv_3L_11pct_healed` (3 layers + 24-step KL Merged LoRA on `o_proj`, 0 extra params)
  4. `kv_7L_25pct_zs` (7 safest Dual-Probe layers collapsed zero-shot)
  5. `kv_7L_25pct_healed` (7 layers + 32-step KL Merged LoRA on `o_proj`, 0 extra params)

Measures on every arm:
  - Held-out natural English PPL (8 passages)
  - Full-Context NIAH exact passkey retrieval
  - Live 16-Task Multi-Turn Agent score (`max_new_tokens=48`, greedy `use_cache=True`)
  - Exact 4-gram repetition rate (`rep4`) across all 16 live generations!
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from cognitive_core.benchmarks import (
    CALIB_PROSE_PASSAGES,
    HELDOUT_AGENT_SCENARIOS,
)
from cognitive_core.benchmarks_v2 import EVAL_PROSE_V2
from cognitive_core.epistemic_agent import evaluate_live_cognitive_core
from cognitive_core.route_detachment import evaluate_heldout_ppl
from cognitive_core.compat.layer_surgery import (
    apply_whole_layer_collapse,
    audit_whole_layers_o1,
    heal_collapsed_model_with_merged_lora,
    restore_layers,
    undo_healed_collapse,
)

OUT_DIR = ROOT / "results" / "cognitive_core_v2"
OUT_DIR.mkdir(parents=True, exist_ok=True)
OUT_JSON = OUT_DIR / "kv_free_decode_healing.json"


@torch.no_grad()
def _eval_full_context_niah(model, tokenizer, n_trials: int = 6, target_len: int = 192) -> dict:
    """Direct full-context NIAH passkey retrieval (works natively with ZeroBulkO1SinkWaveAttention layers)."""
    rng = np.random.default_rng(123)
    filler_sentences = [
        "The autumn wind moved steadily across the coastal plain while instruments logged barometric pressure.",
        "Archival ledgers from the northern observatory record routine maintenance of brass optical mounts.",
        "Botanical samples collected along the upper ridge were catalogued by elevation and soil moisture.",
        "Maritime traffic reports noted calm visibility outside the breakwater throughout the early morning.",
        "Geological core logs showed alternating bands of fine sandstone and compressed dark shale.",
        "Municipal railway schedules adjusted departure intervals during seasonal track inspection work.",
    ]
    exact_hits = 0
    digit_hits = 0
    total_digits = 0
    for i in range(n_trials):
        code = f"{rng.integers(1000, 9999)}"
        prefix = f"Memo #{i+1}. Remember this exact vault code: {code}. "
        body_parts = []
        while len(tokenizer.encode(prefix + " ".join(body_parts))) < target_len - 18:
            body_parts.append(filler_sentences[int(rng.integers(0, len(filler_sentences)))])
        prompt = prefix + " ".join(body_parts) + " Based on the memo above, the exact vault code is "
        p_ids = tokenizer.encode(prompt, return_tensors="pt")
        c_ids = tokenizer.encode(code, add_special_tokens=False)
        seq_c = torch.cat([p_ids, torch.tensor([c_ids], dtype=torch.long)], dim=1)
        logits = model(input_ids=seq_c, use_cache=False).logits
        preds = logits[0, p_ids.shape[1] - 1 : -1].argmax(dim=-1).tolist()
        if preds == c_ids:
            exact_hits += 1
        for p, c in zip(preds, c_ids):
            if p == c:
                digit_hits += 1
            total_digits += 1
    return {
        "exact_match_acc": round(exact_hits / max(1, n_trials), 4),
        "digit_acc": round(digit_hits / max(1, total_digits), 4),
    }


def _compute_rep4(texts: list[str]) -> float:
    """Mean 4-gram repetition fraction across generated replies (0.0 = zero loops, >0.3 = severe loop)."""
    rates = []
    for txt in texts:
        toks = txt.lower().split()
        if len(toks) < 6:
            # Check character-level 4-gram repetition for no-space loops like 'FinalFinalFinal'
            chars = list(txt.lower())
            if len(chars) < 8:
                rates.append(0.0)
                continue
            ng = [tuple(chars[i : i + 4]) for i in range(len(chars) - 3)]
        else:
            ng = [tuple(toks[i : i + 4]) for i in range(len(toks) - 3)]
        rates.append(1.0 - len(set(ng)) / max(1, len(ng)))
    return round(float(np.mean(rates)), 4)


def main() -> None:
    torch.set_num_threads(6)
    t0 = time.perf_counter()
    print("=" * 92, flush=True)
    print("STEP 5: HEALED O(1) KV-LAYER COLLAPSE FREE-GENERATION THRESHOLD AUDIT", flush=True)
    print("=" * 92, flush=True)

    model_id = "Qwen/Qwen2.5-1.5B-Instruct"
    tokenizer = AutoTokenizer.from_pretrained(model_id, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(model_id, local_files_only=True, dtype=torch.float32)
    model.eval()

    calib_natural = [torch.tensor([tokenizer.encode(t, add_special_tokens=False)[:72]], dtype=torch.long) for t in CALIB_PROSE_PASSAGES[:4]]
    # Add 2 disjoint chat-template calibration prompts (pure teacher-student KL self-distillation, zero eval overlap!)
    chat_calib_pairs = [
        ("Summarize the logistics scheduling approach concisely.", CALIB_PROSE_PASSAGES[4]),
        ("Explain how seismic reflection surveys cancel ambient noise.", CALIB_PROSE_PASSAGES[5]),
    ]
    calib_chat = []
    for u_q, a_txt in chat_calib_pairs:
        msgs = [
            {"role": "system", "content": "Answer clearly and concisely."},
            {"role": "user", "content": u_q},
            {"role": "assistant", "content": a_txt},
        ]
        toks = tokenizer.apply_chat_template(msgs, tokenize=True, add_generation_prompt=False)
        if not isinstance(toks, list):
            toks = list(toks["input_ids"])
        calib_chat.append(torch.tensor([toks[:88]], dtype=torch.long))
    distill_mix = calib_natural + calib_chat
    eval_seqs = [torch.tensor([tokenizer.encode(t, add_special_tokens=False)[:96]], dtype=torch.long) for t in EVAL_PROSE_V2]

    # Dual-Probe Audit (Prose + Retrieval Probes, protecting L0 & L27)
    kv_prose = [s[:, :54].contiguous() for s in calib_natural[:2]]
    retr_txts = [
        "Archive log A: serial tag XK942 corresponds to turbine bay 7. Routine inspection confirmed normal lubricant viscosity across all secondary bearings, coolant manifolds, and pressure relief valves throughout autumn. Repeat the serial tag from Archive log A: XK942.",
        "Directory entry B: badge identifier QM518 belongs to supervisor Elena Vance. Building security checklists documented standard access card verification at the north gate and emergency stairwell alarms during night shifts. Repeat the badge identifier from Directory entry B: QM518.",
    ]
    kv_retr = [torch.tensor([tokenizer.encode(t, add_special_tokens=False)[:54]], dtype=torch.long) for t in retr_txts]
    aud_p = audit_whole_layers_o1(model, kv_prose)
    aud_r = audit_whole_layers_o1(model, kv_retr)
    p_by = {r["layer"]: r for r in aud_p["layers_sorted"]}
    r_by = {r["layer"]: r for r in aud_r["layers_sorted"]}
    ranked = sorted(
        [(min(p_by[l]["mean_o1_sink_ema_r2"], r_by[l]["mean_o1_sink_ema_r2"]) + 0.6 * r_by[l]["min_head_o1_r2"], l)
         for l in range(1, 27)],
        reverse=True,
    )
    ranked_ids = [l for _, l in ranked]
    print(f"  Dual-Probe Global Safest Layers: {ranked_ids[:10]}", flush=True)

    results = {"model_id": model_id, "ranked_dual_layers": ranked_ids, "arms": {}}

    def _eval_arm(tag: str, collapsed_ids: list[int], extra: dict | None = None) -> dict:
        ppl = round(evaluate_heldout_ppl(model, eval_seqs), 3)
        niah = _eval_full_context_niah(model, tokenizer, n_trials=6, target_len=192)
        ag = evaluate_live_cognitive_core(model, tokenizer, HELDOUT_AGENT_SCENARIOS, max_new_tokens=48, batch_size=8)
        rep4 = _compute_rep4([r["final_reply"] for r in ag["rows"]])
        n_loops = sum(1 for r in ag["rows"] if _compute_rep4([r["final_reply"]]) > 0.35)
        entry = {
            "n_collapsed_layers": len(collapsed_ids),
            "kv_reduction_pct": round(100.0 * len(collapsed_ids) / 28.0, 1),
            "collapsed_layers": collapsed_ids,
            "ppl": ppl,
            "niah_exact": niah["exact_match_acc"],
            "niah_digit": niah["digit_acc"],
            "agent_score": ag["score_str"],
            "agent_acc": ag["overall_acc"],
            "tool_calls": ag["tool_calls_made"],
            "mean_rep4": rep4,
            "n_looping_tasks": n_loops,
            "by_group": ag["by_group"],
            "sample_replies": [
                {"id": r["id"], "passed": r["passed"], "reply": r["final_reply"][:90]}
                for r in ag["rows"][:6]
            ],
        }
        if extra:
            entry["heal_meta"] = extra
        print(
            f"  [{tag:24s}] -{entry['kv_reduction_pct']:4.1f}% KV | PPL={ppl:6.2f} | NIAH={niah['exact_match_acc']*100:5.1f}% "
            f"| Agent={ag['score_str']:5s} ({ag['overall_acc']*100:5.1f}%) | Tools={ag['tool_calls_made']:2d} "
            f"| rep4={rep4:.3f} (loops={n_loops}/16)",
            flush=True,
        )
        results["arms"][tag] = entry
        with open(OUT_JSON, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2)
        return entry

    # 1. Baseline (0% KV collapsed)
    _eval_arm("full_baseline", [])

    # 2 & 3. -10.7% KV (3 safest layers): Zero-Shot vs. KL Merged LoRA Healed
    c3 = ranked_ids[:3]
    orig3 = apply_whole_layer_collapse(model, c3, aud_p["layer_weights"])
    _eval_arm("kv_3L_11pct_zs", c3)
    restore_layers(model, orig3)

    heal3 = heal_collapsed_model_with_merged_lora(
        model, c3, aud_p["layer_weights"], distill_seqs=distill_mix, rank=8, steps=24, lr=1.5e-3,
    )
    _eval_arm("kv_3L_11pct_healed", c3, extra={k: heal3[k] for k in ("loss_start", "loss_end", "heal_sec")})
    undo_healed_collapse(model, heal3)

    # 4 & 5. -25.0% KV (7 safest layers): Zero-Shot vs. KL Merged LoRA Healed
    c7 = ranked_ids[:7]
    orig7 = apply_whole_layer_collapse(model, c7, aud_p["layer_weights"])
    _eval_arm("kv_7L_25pct_zs", c7)
    restore_layers(model, orig7)

    heal7 = heal_collapsed_model_with_merged_lora(
        model, c7, aud_p["layer_weights"], distill_seqs=distill_mix, rank=8, steps=30, lr=1.5e-3,
    )
    _eval_arm("kv_7L_25pct_healed", c7, extra={k: heal7[k] for k in ("loss_start", "loss_end", "heal_sec")})
    undo_healed_collapse(model, heal7)

    results["total_wall_sec"] = round(time.perf_counter() - t0, 1)
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\nSTEP 5 COMPLETE in {results['total_wall_sec']}s! Saved -> {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
