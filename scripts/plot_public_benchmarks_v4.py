"""Generate Main-Track Publication Figure for V4 Official Public Benchmarks.

Produces `results/cognitive_core_v4/public_benchmarks_v4_fig.png`:
  - 3-panel cross-architecture figure across SmolLM2-1.7B (Llama), Qwen3-4B (Qwen3 Dense),
    and Qwen3-30B-A3B (128-Expert MoE) on official public benchmarks:
      • Open-Ended Multi-Token PopQA (n=200, Top-Popularity Closed-Book Trivia)
      • Official CounterFact Closed-Book Free Recall (n=200)
      • Official ARC-Challenge (n=250, acc_norm)
      • Open-Ended Multi-Step CoT GSM8K (n=100)
    Comparing `full_baseline`, `cloud_k16`, `combo_k8_h8`, vs. `ctrl_random_ortho_k16`
    (and `moe_carved_E12_woodbury_refit` on Qwen3-30B-A3B vs. native Qwen3-4B!).
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
V4_JSON = ROOT / "results" / "cognitive_core_v4" / "public_benchmarks_v4.json"
OUT_DIR = ROOT / "results" / "cognitive_core_v4"


def _sig_star(p: float | None) -> str:
    if p is None:
        return ""
    if p < 1e-4:
        return "***"
    if p < 1e-2:
        return "**"
    if p < 0.05:
        return "*"
    return ""


def main() -> None:
    d = json.loads(V4_JSON.read_text(encoding="utf-8"))
    models = d["models"]

    panels = [
        ("smollm2_1p7b", "SmolLM2-1.7B-Instruct\n(LlamaForCausalLM, 1.71B Dense)", [
            ("full_baseline", "Baseline"),
            ("cloud_k16", "cloud_k16\n(0.78% dims)"),
            ("combo_k8_h8", "combo\n(k=8+8H)"),
            ("ctrl_random_ortho_k16", "Ctrl:\nRand Ortho"),
        ]),
        ("qwen3_4b", "Qwen3-4B\n(Qwen3ForCausalLM, 4.02B Dense)", [
            ("full_baseline", "Baseline"),
            ("cloud_k16", "cloud_k16\n(0.63% dims)"),
            ("combo_k8_h8", "combo\n(k=8+8H)"),
            ("ctrl_random_ortho_k16", "Ctrl:\nRand Ortho"),
        ]),
        ("qwen3_30b_a3b", "Qwen3-30B-A3B\n(Qwen3Moe, 30.5B / 128 Experts)", [
            ("full_baseline", "Baseline\n(30.5B)"),
            ("cloud_k16", "cloud_k16\n(0.78% dims)"),
            ("combo_k8_h8", "combo\n(k=8+8H)"),
            ("ctrl_random_ortho_k16", "Ctrl:\nRand Ortho"),
            ("moe_carved_E12_woodbury_refit", "Carved 12E\n+Refit (4.25B)"),
        ]),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(18.0, 6.2), sharey=True, gridspec_kw={"width_ratios": [1.0, 1.0, 1.22]})
    fig.patch.set_facecolor("white")

    colors = {
        "gsm8k": "#2B6CB0",   # deep blue (CoT Math Reasoning)
        "arc": "#319795",     # teal (Science Reasoning)
        "popqa": "#C53030",   # crimson (Open-Ended Closed-Book Trivia)
        "cf_cb": "#DD6B20",   # orange (CounterFact Closed-Book)
    }

    for ax_i, (mkey, mtitle, arm_specs) in enumerate(panels):
        ax = axes[ax_i]
        ax.set_facecolor("#FAFAFA")
        arms = models[mkey]["arms"]
        x = np.arange(len(arm_specs))
        w = 0.20

        gsm_v, arc_v, pop_v, cf_v = [], [], [], []
        pop_stars, cf_stars = [], []
        wt2_vals = []

        for ak, _ in arm_specs:
            ev = arms[ak]["eval"]
            st = arms[ak].get("stats_vs_base", {})
            gsm_v.append((ev["gsm8k_acc"] or 0.0) * 100.0)
            arc_v.append(ev["arc_c_acc"] * 100.0)
            pop_v.append(ev["popqa_em"] * 100.0)
            cf_v.append(ev["cf_closedbook_free_acc"] * 100.0)
            wt2_vals.append(ev["wikitext2_ppl"])
            pop_stars.append(_sig_star(st.get("popqa", {}).get("mcnemar_p")) if ak != "full_baseline" else "")
            cf_stars.append(_sig_star(st.get("cf_closedbook_free", {}).get("mcnemar_p")) if ak != "full_baseline" else "")

        ax.bar(x - 1.5 * w, gsm_v, width=w, color=colors["gsm8k"], edgecolor="white", label="GSM8K Open-Ended CoT (n=100)")
        ax.bar(x - 0.5 * w, arc_v, width=w, color=colors["arc"], edgecolor="white", label="ARC-Challenge acc_norm (n=250)")
        ax.bar(x + 0.5 * w, pop_v, width=w, color=colors["popqa"], edgecolor="white", label="PopQA Open-Ended Trivia (n=200)")
        ax.bar(x + 1.5 * w, cf_v, width=w, color=colors["cf_cb"], edgecolor="white", label="CounterFact Closed-Book (n=200)")

        ax.axvline(2.5, color="#718096", linestyle="--", linewidth=1.0, alpha=0.75)

        for i in range(len(arm_specs)):
            ax.text(x[i] - 1.5 * w, gsm_v[i] + 1.4, f"{gsm_v[i]:.0f}", ha="center", va="bottom", fontsize=7.0, fontweight="bold", color="#1A365D")
            ax.text(x[i] - 0.5 * w, arc_v[i] + 1.4, f"{arc_v[i]:.0f}", ha="center", va="bottom", fontsize=7.0, fontweight="bold", color="#234E52")
            plbl = f"{pop_v[i]:.0f}" + (f"\n{pop_stars[i]}" if pop_stars[i] else "")
            ax.text(x[i] + 0.5 * w, pop_v[i] + 1.4, plbl, ha="center", va="bottom", fontsize=7.0, fontweight="bold", color="#9B2C2C", linespacing=0.95)
            clbl = f"{cf_v[i]:.0f}" + (f"\n{cf_stars[i]}" if cf_stars[i] else "")
            ax.text(x[i] + 1.5 * w, cf_v[i] + 1.4, clbl, ha="center", va="bottom", fontsize=7.0, fontweight="bold", color="#9C4221", linespacing=0.95)
            wt_str = f"WT2 {wt2_vals[i]:,.0f}" if wt2_vals[i] > 100 else f"WT2 {wt2_vals[i]:.1f}"
            ax.text(x[i], -14.5, wt_str, ha="center", va="top", fontsize=7.2, color="#4A5568", style="italic")

        ax.set_title(mtitle, fontsize=10.5, fontweight="bold", pad=14, color="#1A202C")
        ax.set_xticks(x)
        ax.set_xticklabels([lbl for _, lbl in arm_specs], fontsize=7.9)
        ax.set_ylim(0, 114)
        ax.set_yticks(np.arange(0, 101, 20))
        ax.grid(axis="y", linestyle=":", alpha=0.55, color="#A0AEC0")
        ax.set_axisbelow(True)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        if ax_i == 0:
            ax.set_ylabel("Official Public Benchmark Accuracy (%)", fontsize=10.2, fontweight="bold")

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, frameon=True, facecolor="white", edgecolor="#CBD5E0", fontsize=9.2, bbox_to_anchor=(0.5, 0.01))
    fig.suptitle(
        "V4 Main-Track Public Benchmark Validation: 0-SGD Rayleigh Cloud Detachment Generalizes Zero-Shot Across 18× Scale",
        fontsize=12.4, fontweight="bold", y=0.985, color="#1A202C",
    )
    fig.text(
        0.5, 0.935,
        "Subspace discovered strictly from 20+12 tiny synthetic prompts (ZERO overlap with GSM8K / ARC-C / PopQA / CounterFact / WikiText-2)  |  Exact McNemar: *** p<1e-4, ** p<0.01, * p<0.05",
        ha="center", fontsize=8.8, color="#4A5568", style="italic",
    )
    plt.tight_layout(rect=[0.0, 0.08, 1.0, 0.91])
    out_path = OUT_DIR / "public_benchmarks_v4_fig.png"
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    print(f"Saved -> {out_path}")


if __name__ == "__main__":
    main()
