# CogniCore: 0-SGD Rayleigh Cloud Detachment, Sub-1 GB Epistemic Cores & Scale-Dependent Routing Boundaries Across 1.5B–30.5B LLMs

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25593328.svg)](https://doi.org/10.5281/zenodo.25593328)

**CogniCore** empirically separates **parametric trivia storage ("Clouds")** from **in-context reasoning ("Paths")** across **6 pretrained language models spanning 5 distinct architectures and `20×` parameter scale (`1.5B → 30.5B` MoE)**—using **zero gradient updates (`0` SGD), zero extra inference parameters, and `1.00×` runtime latency**.

Full technical reports & preprint:
- **LaTeX Preprint (Overleaf / arXiv-ready):** [`paper/paper_cognicore.tex`](paper/paper_cognicore.tex)
- **V4 Official Public Benchmarks (`WikiText-2`, `ARC-C`, `GSM8K`, `PopQA`, `CounterFact`, Woodbury-Refit MoE):** [`docs/COGNITIVE_CORE_V4_PUBLIC_BENCHMARKS.md`](docs/COGNITIVE_CORE_V4_PUBLIC_BENCHMARKS.md)
- **V3 6-Model `1.5B → 30.5B` Universal Law & Sub-1 GB `93.8%` Epistemic Core:** [`docs/COGNITIVE_CORE_V3_PAPER_REPORT.md`](docs/COGNITIVE_CORE_V3_PAPER_REPORT.md)
- **V2 3-Family Local Audit & Track 6 Teacher-Forced vs. Free-Decode KV Phase Transition:** [`docs/COGNITIVE_CORE_V2_PAPER_REPORT.md`](docs/COGNITIVE_CORE_V2_PAPER_REPORT.md)
- **V1 Rate-Distortion INT4 vs. Zero-SGD Cholesky Pruning:** [`docs/COGNITIVE_CORE_AB_REPORT.md`](docs/COGNITIVE_CORE_AB_REPORT.md)

---

## Key Discoveries (V1–V4)

![V4 Main-Track Public Benchmark Validation](results/cognitive_core_v4/public_benchmarks_v4_fig.png)

### 1. Zero-Shot Transfer to Official Public Benchmarks (`PopQA`, `CounterFact`, `ARC-C`, `GSM8K`, `WikiText-2`)
Discovering just **`k = 16` (`0.625%–1.04%` of hidden dimensions)** generalized-Rayleigh *Path-Protected Cloud* directions from **20 tiny declarative trivia + 12 path prompts (ZERO overlap with any public benchmark)** and statically folding `W_down <- (I - U_k U_k^T) W_down` offline (`0` SGD, `1.00×` latency):

| Model (`Arch`, Scale) | Arm | WikiText-2 PPL ↓ | ARC-C (`n=250`) | GSM8K CoT (`n=100`) | PopQA Open (`n=200`) | $\Delta$ PopQA ($p$) | CounterFact CB (`n=200`) | $\Delta$ CF_CB ($p$) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`SmolLM2-1.7B`** (`Llama`) | `full_baseline` | `10.96` | `39.6%` | `45.0%` | `65.5%` | — | `19.0%` | — |
| | **`cloud_k16`** (`0.78%`) | `12.37` | **`43.2% (+3.6%*)`** | **`52.0% (+7.0%)`** | **`47.5%`** | **`-18.0%` (`2.6e-5`)** | `15.0%` | `-4.0%` (`0.057`) |
| | **`combo_k8_h8`** | `12.24` | `40.8% (+1.2%)` | `36.0% (-9.0%)` | **`41.0%`** | **`-24.5%` (`<1e-9`)** | **`9.0%`** | **`-10.0%` (`1.1e-5`)** |
| | *`ctrl_random_ortho_k16`* | `11.22` | `41.2% (+1.6%)` | `42.0% (-3.0%)` | `64.5%` | `-1.0%` (`0.754`) | `18.0%` | `-1.0%` (`0.500`) |
| **`Qwen3-4B`** (`Qwen3`) | `full_baseline` | `15.65` | `49.2%` | `78.0%` | `70.5%` | — | `13.5%` | — |
| | **`cloud_k16`** (`0.63%`) | **`15.76`** | `48.0% (-1.2%)` | `73.0% (-5.0%)` | **`60.0%`** | **`-10.5%` (`1.9e-5`)** | **`8.5%`** | **`-5.0%` (`0.0020`)** |
| | **`combo_k8_h8`** | **`15.82`** | `47.6% (-1.6%)` | `72.0% (-6.0%)` | **`51.0%`** | **`-19.5%` (`<1e-8`)** | **`3.5%`** | **`-10.0%` (`2.0e-6`)** |
| | *`ctrl_random_ortho_k16`* | `15.78` | `48.8% (-0.4%)` | `76.0% (-2.0%)` | `70.0%` | **`-0.5%` (`1.000`)** | `13.5%` | **`0.0%` (`1.000`)** |
| | *`ctrl_inverted_path_k16`* | **`21.74`** | `51.2% (+2.0%)` | — | `69.5%` | `-1.0%` (`0.727`) | `11.0%` | `-2.5%` (`0.125`) |
| **`Qwen3-30B-A3B`** (`128E MoE`) | `full_baseline` | `9.52` | `52.8%` | `92.0%` | `79.5%` | — | `15.0%` | — |
| | **`cloud_k16`** (`0.78%`) | **`9.53`** | `52.0% (-0.8%)` | **`92.0% (0.0%)`** | `80.0%` | `+0.5%` (`1.000`) | `13.0%` | `-2.0%` (`0.289`) |
| | **`combo_k8_h8`** | **`9.57`** | `51.6% (-1.2%)` | **`94.0% (+2.0%)`** | `76.0%` | `-3.5%` (`0.119`) | **`10.5%`** | **`-4.5%` (`0.0225`)** |
| | `moe_carved_E12_refit` (`4.25B`) | **`1,388.1`** | `18.0%` | `0.0%` | `0.0%` | *(collapsed)* | `0.0%` | *(collapsed)* |

### 2. Universal Cross-Scale Separation (`1.5B → 30.5B`) & Honest `30.5B` MoE Format-Bypass Boundary
![Six-Model Universal 0-SGD Cloud Detachment & Matched-RAM MoE Showdown](results/cognitive_core_v3/six_model_universal_law_fig.png)

- On our strictly zero-overlap 152-item V2 suite, `cloud_k16` cuts declarative Closed-Book Trivia across **6/6 models and 5/5 architectures** (`-31.7%` to `-63.3%`, all $p < 10^{-5}$; exact rank-matched random orthogonal controls sit at **`0.0%` to `+1.7%`, $p = 1.0000$**), while matching Context-Aware Decoding (CAD) on Counterfactual Override (`16/16 = 100%`) at **`1.00×` vs `1.89×–1.97×` latency**.
- **Scale-Dependent Format-Bypass Boundary (`30.5B` MoE):** While `cloud_k16` / `combo_k8_h8` cleanly detaches declarative trivia (`-36.7%` V2, `-30%` relative `CounterFact`) and actually *improves* `Qwen3-30B-A3B` PPL (`30.8→29.4`) and GSM8K (`92→94%`), chat-formatted `PopQA` routes around the 20 declarative prompts at 128-expert scale (`-3.5%`).
- **Matched-RAM Carving Verdict:** Even **with exact joint multi-expert Woodbury/Cholesky ridge refit**, carving `Qwen3-30B-A3B` down to `12/128` experts (`4.25B`) collapses (`WT2 = 1,388.1`, `GSM8K = 0%`, `ARC-C = 18%`), decisively losing to smaller native **`Qwen3-4B` (`4.02B`)** (`WT2 = 15.82`, `GSM8K = 72%`, `ARC-C = 47.6%`).

### 3. Sub-1 GB (`536–586 MB` INT4) Epistemic Core (`93.8%` Live Score) + `0.05 ms` Taint Firewall
![Controlled Sub-1 GB INT4 A/B and CAD Efficiency Comparison](results/cognitive_core_v3/sub1gb_qlora_and_cad_fig.png)

- **`Qwen2.5-1.5B` (`585.7 MB` INT4 MLP):** **`15/16 (93.8%)`** audited live multi-turn agent score on both `posthoc_int4_after_lora` and `qlora_after_int4`, **`16/16 (100%)`** V2 Counterfactuals, and **`0/4` web-injection breaches with `4/4` task utility** enforced by `ZeroBulkTaintAutomaton` (`0.05 ms` overhead).
- **`Qwen3-1.7B` (`535.5 MB` INT4 MLP):** **`14/16 (87.5%)`** live agent score (beating `2,016 MB` BF16 `13/16`), `0/4` breaches, `4/4` utility.

### 4. Track 6 Diagnostic Catch: Teacher-Forced vs. Free-Decode $O(1)$ KV Phase Transition
![Live Cognitive Core Agent & Track 6 KV Free-Generation Threshold](results/cognitive_core_v2/sub1gb_and_kv_healing_fig.png)

- Collapsing `7/28` (`-25.0%`) attention layers of `Qwen2.5-1.5B` to `ZeroBulkO1SinkWaveAttention` + KL Merged LoRA **beats baseline teacher-forced PPL (`41.08 < 42.24`) and scores `100%` NIAH**, yet enters greedy repetition loops during free `model.generate(use_cache=True)` decoding (`rep4 = 0.637`, `13/16` looping tasks)—exposing a major blind spot in teacher-forced-only KV compression evaluations.

### 5. Zero-SGD `Correction History` (`352 B`) & Paired Pentanomial `SPRT` Evaluation
- **`CorrectionHistoryTable` (`cognitive_core/correction_history.py`, `352 bytes`, `0` SGD):** Maps every prompt onto a coarse 6-bit structural signature (never raw prompt strings, preventing test memorization) to correct tool-routing errors without gradient updates. On live `Qwen2.5-1.5B-Instruct`, pairing `cloud_k16` with `Correction History` raises audited multi-turn agent accuracy from **`10/16` (`62.5%`, `25.0%` tool routing) → `13/16` (`81.25%`, `87.5%` tool routing)** with zero backprop, while a randomized control table drops to `9/16` (`56.25%`).
- **Paired Pentanomial SPRT (`cognitive_core/sprt_eval.py`):** Stockfish-inspired sequential hypothesis testing cuts V4 public benchmark evaluation cost by **`68.0%`** across all 18 replays (and `40.0%` live on `Qwen2.5-1.5B`) while preserving exact `ACCEPT_H1` / `ACCEPT_H0` statistical verdicts.

---

## Related Work, Honest Limitations & Disclosure

- **Positioning vs. Prior Art:** Prior work established MLP factual key-value storage (`Geva et al. 2021`, `ROME`/`MEMIT`), closed-form linear concept erasure (`LEACE`, NeurIPS 2023), and null-space constrained single-fact editing (`AlphaEdit`, ICLR 2025). `CogniCore` focuses specifically on **global contrastive Rayleigh trivia-vs-reasoning detachment** (`32` prompts, `0` SGD, `1.00×` speed across `1.5B → 30.5B` 128-expert MoEs) and explicitly charts the empirical boundaries where `0`-SGD linear carving fails.
- **Honest Limitations:** (1) On `128`-expert `Qwen3-30B-A3B`, chat-formatted `PopQA` routes around `k=16` (`-3.5%`) even as declarative trivia drops `-36.7%`; (2) `0`-SGD MoE expert carving (even with exact Woodbury refit) collapses vs. smaller native dense/INT4 models; (3) `-25%` whole-layer $O(1)$ KV collapse triggers free-decode repetition loops despite improved teacher-forced PPL.
- **AI Assistance Disclosure:** AI coding and writing assistants were used during implementation, experiment orchestration, and documentation drafting. All experimental controls, unit tests, and reported numbers were audited directly against committed code and raw JSON logs by the author, who takes full responsibility for all claims.

---

## Repository Structure

```text
cognicore/
  cognitive_core/
    route_detachment.py        # 0-SGD generalized-Rayleigh Cloud detachment, MoE Woodbury refit, head slicing
    pruning_lab.py             # INT4-g64 rate-distortion quantization, Cholesky W_down refit, merged LoRA
    epistemic_agent.py         # Multi-turn epistemic agent, ZeroBulkTaintAutomaton, anti-shortcut grader
    correction_history.py      # 352-byte 0-SGD structural Correction History routing table
    sprt_eval.py               # Paired pentanomial SPRT early-stopping benchmark evaluator
    benchmarks.py              # V1 strictly zero-overlap discovery vs. held-out suites
    benchmarks_v2.py           # V2 152-item zero-overlap suite + paired bootstrap & exact McNemar stats
    compat/                    # Self-contained LoRA wrapper, 0-param Z_2/S_5 algebraic core, O(1) KV surgery
  paper/
    paper_cognicore.tex        # Overleaf / arXiv / COLM-ready LaTeX preprint
    references.bib             # Complete BibTeX bibliography (incl. ROME, MEMIT, LEACE, AlphaEdit)
  scripts/
    run_public_benchmarks_v4.py
    run_cloud_moe_and_qlora_v3.py
    run_sub1gb_qlora_clean_ab.py
    run_p2_cross_family_v2.py
    run_kv_free_decode_healing.py
    run_apex7_cognicore_ab.py
    run_cognitive_core_study.py
    plot_public_benchmarks_v4.py
    plot_cognitive_core_v3.py
    plot_cognitive_core_v2.py
  results/                     # Complete verified JSON logs & publication figures (V1-V4 + Apex 7)
  docs/                        # Complete V1-V4 technical A/B reports
  tests/
    test_cognitive_core.py     # Unit tests for zero-overlap hygiene, Rayleigh math, taint firewall, grader
    test_apex7_integration.py  # Unit tests for Correction History anti-memorization & Pentanomial SPRT
```

## Quickstart

```bash
# 1. Run unit tests (zero-overlap verification, Rayleigh projection, Woodbury solver, taint firewall, grader)
pytest -v tests/

# 2. Reproduce local 3-family 0-SGD Rayleigh Cloud Detachment (CPU-friendly, $0 cloud cost)
python -u scripts/run_p2_cross_family_v2.py

# 3. Reproduce V4 Official Public Benchmarks (WikiText-2, ARC-C, GSM8K, PopQA, CounterFact + Woodbury MoE)
python -u scripts/run_public_benchmarks_v4.py
```

## Citation

```bibtex
@software{lewis2026cognicore,
  author       = {Lewis, Laeron},
  title        = {{CogniCore: 0-SGD Rayleigh Cloud Detachment, Sub-1 GB Epistemic Cores, and Scale-Dependent Routing Boundaries Across 1.5B-30.5B LLMs}},
  year         = {2026},
  month        = dec,
  publisher    = {GitHub / Zenodo},
  version      = {v0.1.0},
  doi          = {10.5281/zenodo.25593328},
  url          = {https://doi.org/10.5281/zenodo.25593328}
}
```
