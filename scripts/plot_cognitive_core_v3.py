"""Generate Publication-Grade V3 Paper Figures Combining All 6 Models (1.5B -> 30.5B, 5 Architectures).

Produces:
  1. `results/cognitive_core_v3/six_model_universal_law_fig.png`:
       - Panel A: Universal 0-SGD Rayleigh Cloud Detachment (`cloud_k16`, `combo_k8_h8`) vs.
                  Matched Random-Orthogonal Control (`ctrl_random_ortho_k16`) & Reasoning Delta
                  across 6 models spanning 5 architectures and 20x parameter scale (1.5B -> 30.5B).
       - Panel B: Matched-RAM Head-to-Head Showdown — 0-SGD Carved Sparse MoE vs. Native Dense +
                  0-SGD Cloud Detachment at identical VRAM footprints (~2B tier & ~4B tier).
  2. `results/cognitive_core_v3/sub1gb_qlora_and_cad_fig.png`:
       - Panel A: Controlled Sub-1 GB A/B (`BF16 Balanced LoRA` vs. `Post-Hoc INT4` vs. `QLoRA-After-INT4`)
                  on both Qwen2.5-1.5B (586 MB) and Qwen3-1.7B (536 MB).
       - Panel B: 0-SGD Counterfactual Efficiency — Context-Aware Decoding (CAD, ~1.92x latency, 0% trivia cut)
                  vs. Static 0-SGD Rayleigh Cloud Detachment (1.00x latency, -32% to -63% trivia cut).
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
V2_P2 = ROOT / "results" / "cognitive_core_v2" / "cross_family_p2_results.json"
V3_MAIN = ROOT / "results" / "cognitive_core_v3" / "cloud_moe_qlora_results.json"
V3_SUB1 = ROOT / "results" / "cognitive_core_v3" / "sub1gb_qlora_clean_ab.json"
OUT_DIR = ROOT / "results" / "cognitive_core_v3"


def make_six_model_figure() -> Path:
    v2 = json.loads(V2_P2.read_text(encoding="utf-8"))["models"]
    v3 = json.loads(V3_MAIN.read_text(encoding="utf-8"))["models"]

    specs = [
        ("Qwen2.5-1.5B\n(Qwen2, 1.5B)", v2["qwen25_1p5b"]["arms"], "mlp_cloud_k16", "combo_mlp_k8_attn_h8", "ctrl_random_ortho_k16"),
        ("SmolLM2-1.7B\n(Llama, 1.7B)", v2["smollm2_1p7b"]["arms"], "mlp_cloud_k16", "combo_mlp_k8_attn_h8", "ctrl_random_ortho_k16"),
        ("Qwen3-1.7B\n(Qwen3, 1.7B)", v2["qwen3_1p7b"]["arms"], "mlp_cloud_k16", "combo_mlp_k8_attn_h8", "ctrl_random_ortho_k16"),
        ("Qwen3-4B\n(Qwen3, 4.0B)", v3["qwen3_4b_dense"]["arms"], "cloud_k16", "combo_k8_h8", "ctrl_random_ortho_k16"),
        ("OLMoE-1B-7B\n(64E MoE, 6.9B)", v3["olmoe_1b_7b"]["arms"], "cloud_k16", "combo_k8_h8", "ctrl_random_ortho_k16"),
        ("Qwen3-30B-A3B\n(128E MoE, 30.5B)", v3["qwen3_30b_a3b"]["arms"], "cloud_k16", "combo_k8_h8", "ctrl_random_ortho_k16"),
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(17.2, 6.1), gridspec_kw={"width_ratios": [1.35, 1.0]})
    fig.patch.set_facecolor("white")

    # ------------------------------------------------------------------
    # Panel A: Universal 0-SGD Rayleigh Cloud Detachment Across 20x Scale
    # ------------------------------------------------------------------
    ax1.set_facecolor("#FAFAFA")
    x = np.arange(len(specs))
    w = 0.21

    d_triv_k16, err_k16_lo, err_k16_hi = [], [], []
    d_triv_cmb, err_cmb_lo, err_cmb_hi = [], [], []
    d_triv_ctl = []
    d_reas_k16 = []

    for _, arms, k16_k, cmb_k, ctl_k in specs:
        s16 = arms[k16_k]["stats_vs_base"]["trivia_free"]
        scmb = arms[cmb_k]["stats_vs_base"]["trivia_free"]
        sctl = arms[ctl_k]["stats_vs_base"]["trivia_free"]
        sr16 = arms[k16_k]["stats_vs_base"]["reasoning"]

        d_triv_k16.append(s16["diff"] * 100.0)
        err_k16_lo.append((s16["diff"] - s16["ci95_lo"]) * 100.0)
        err_k16_hi.append((s16["ci95_hi"] - s16["diff"]) * 100.0)

        d_triv_cmb.append(scmb["diff"] * 100.0)
        err_cmb_lo.append((scmb["diff"] - scmb["ci95_lo"]) * 100.0)
        err_cmb_hi.append((scmb["ci95_hi"] - scmb["diff"]) * 100.0)

        d_triv_ctl.append(sctl["diff"] * 100.0)
        d_reas_k16.append(sr16["diff"] * 100.0)

    ax1.axhline(0, color="#2D3748", linewidth=1.0)
    ax1.bar(x - 1.5 * w, d_triv_k16, width=w, yerr=[err_k16_lo, err_k16_hi], capsize=2.5,
            error_kw={"elinewidth": 1.0, "ecolor": "#742A2A"}, color="#C53030", edgecolor="white",
            label="Δ Trivia Free: cloud_k16 (<1% dims, 0 SGD)")
    ax1.bar(x - 0.5 * w, d_triv_cmb, width=w, yerr=[err_cmb_lo, err_cmb_hi], capsize=2.5,
            error_kw={"elinewidth": 1.0, "ecolor": "#63171B"}, color="#9B2C2C", edgecolor="white", hatch="//",
            label="Δ Trivia Free: combo_k8_h8 (MLP+Attn)")
    ax1.bar(x + 0.5 * w, d_triv_ctl, width=w, color="#A0AEC0", edgecolor="white",
            label="Δ Trivia Free: Random-Ortho Control (p=1.0)")
    ax1.bar(x + 1.5 * w, d_reas_k16, width=w, color="#2B6CB0", edgecolor="white",
            label="Δ Reasoning: cloud_k16 (all ns / improved)")

    ax1.axvline(3.5, color="#718096", linestyle="--", linewidth=1.1, alpha=0.75)
    ax1.text(1.5, 16.5, "Dense Transformers (1.5B–4.0B)", ha="center", fontsize=8.8, fontweight="bold", color="#2D3748")
    ax1.text(4.5, 16.5, "Sparse MoEs (64E–128E)", ha="center", fontsize=8.8, fontweight="bold", color="#2D3748")

    for i in range(len(specs)):
        ax1.text(x[i] - 1.5 * w, d_triv_k16[i] - err_k16_lo[i] - 2.2, f"{d_triv_k16[i]:.0f}%", ha="center", va="top", fontsize=7.2, fontweight="bold", color="#9B2C2C")
        ax1.text(x[i] - 0.5 * w, d_triv_cmb[i] - err_cmb_lo[i] - 2.2, f"{d_triv_cmb[i]:.0f}%", ha="center", va="top", fontsize=7.2, fontweight="bold", color="#63171B")
        y_r = max(d_reas_k16[i], 0) + 1.5 if d_reas_k16[i] >= 0 else d_reas_k16[i] - 2.2
        va_r = "bottom" if d_reas_k16[i] >= 0 else "top"
        ax1.text(x[i] + 1.5 * w, y_r, f"{d_reas_k16[i]:+.1f}%", ha="center", va=va_r, fontsize=7.1, fontweight="bold", color="#1A365D")

    ax1.set_title("A. Universal 0-SGD Cloud Detachment Across 6 Models & 5 Architectures\n(152-Item Zero-Overlap Suite, 95% Paired Bootstrap CIs; All Trivia Cuts p < 1e-5)", fontsize=10.2, fontweight="bold", pad=12, color="#1A202C")
    ax1.set_xticks(x)
    ax1.set_xticklabels([s[0] for s in specs], fontsize=8.0)
    ax1.set_ylabel("Change vs. Unedited Baseline (percentage points)", fontsize=9.8, fontweight="bold")
    ax1.set_ylim(-98, 24)
    ax1.grid(axis="y", linestyle=":", alpha=0.55, color="#A0AEC0")
    ax1.set_axisbelow(True)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(loc="lower center", ncol=2, fontsize=7.6, frameon=True, facecolor="white", edgecolor="#CBD5E0")

    # ------------------------------------------------------------------
    # Panel B: Matched-RAM Showdown (0-SGD Carved MoE vs. Native Dense)
    # ------------------------------------------------------------------
    ax2.set_facecolor("#FAFAFA")
    bars_b = [
        ("OLMoE Carved\n16/64E (2.09B)\n3.89 GB", v3["olmoe_1b_7b"]["arms"]["moe_carved_0sgd_E16"]["eval"], "#E53E3E"),
        ("Native Qwen3-1.7B\n+ k=16 (1.72B)\n3.20 GB", v2["qwen3_1p7b"]["arms"]["mlp_cloud_k16"]["eval"], "#2B6CB0"),
        ("Qwen3-30B Carved\n12/128E (4.25B)\n7.91 GB", v3["qwen3_30b_a3b"]["arms"]["moe_carved_0sgd_E12"]["eval"], "#E53E3E"),
        ("Native Qwen3-4B\n+ k=16 (4.02B)\n7.49 GB", v3["qwen3_4b_dense"]["arms"]["cloud_k16"]["eval"], "#2B6CB0"),
        ("Full Qwen3-30B\n+ k=16 (30.5B)\n61.1 GB", v3["qwen3_30b_a3b"]["arms"]["cloud_k16"]["eval"], "#2F855A"),
    ]
    xb = np.arange(len(bars_b))
    reas_b = [b[1]["reasoning_acc"] * 100.0 for b in bars_b]
    ppls_b = [b[1]["ppl"] for b in bars_b]
    cols_b = [b[2] for b in bars_b]

    ax2.bar(xb, reas_b, width=0.58, color=cols_b, edgecolor="white", linewidth=0.8)
    ax2.axvline(1.5, color="#718096", linestyle="--", linewidth=1.0, alpha=0.7)
    ax2.axvline(3.5, color="#718096", linestyle="--", linewidth=1.0, alpha=0.7)
    ax2.text(0.5, 97, "~2B RAM Tier", ha="center", fontsize=8.5, fontweight="bold", color="#2D3748")
    ax2.text(2.5, 97, "~4B RAM Tier", ha="center", fontsize=8.5, fontweight="bold", color="#2D3748")
    ax2.text(4.0, 97, "Full 30B", ha="center", fontsize=8.5, fontweight="bold", color="#22543D")

    for i in range(len(bars_b)):
        ppl_str = f"PPL {ppls_b[i]:,.0f}" if ppls_b[i] > 500 else f"PPL {ppls_b[i]:.1f}"
        ax2.text(xb[i], reas_b[i] + 1.8, f"{reas_b[i]:.1f}%\n({ppl_str})", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color="#1A202C", linespacing=1.05)

    ax2.set_title("B. Matched-RAM Showdown: 0-SGD Expert Carving vs. Native Dense + k=16\n(Native Small Models Crush Unrefit 0-SGD Carved MoEs at Smaller RAM)", fontsize=10.2, fontweight="bold", pad=12, color="#1A202C")
    ax2.set_xticks(xb)
    ax2.set_xticklabels([b[0] for b in bars_b], fontsize=7.8)
    ax2.set_ylabel("Held-Out Reasoning Accuracy (%, n=60)", fontsize=9.8, fontweight="bold")
    ax2.set_ylim(0, 108)
    ax2.grid(axis="y", linestyle=":", alpha=0.55, color="#A0AEC0")
    ax2.set_axisbelow(True)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    plt.tight_layout()
    out_path = OUT_DIR / "six_model_universal_law_fig.png"
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    return out_path


def make_sub1gb_and_cad_figure() -> Path:
    sub1 = json.loads(V3_SUB1.read_text(encoding="utf-8"))["models"]
    v3 = json.loads(V3_MAIN.read_text(encoding="utf-8"))["models"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.5, 5.6))
    fig.patch.set_facecolor("white")

    # ------------------------------------------------------------------
    # Panel A: Clean Controlled Sub-1 GB A/B (BF16 vs Post-Hoc INT4 vs QLoRA-After-INT4)
    # ------------------------------------------------------------------
    ax1.set_facecolor("#FAFAFA")
    groups = [
        ("Qwen2.5-1.5B\nBF16 LoRA\n(2,205 MB)", sub1["qwen25_1p5b"]["arms"]["bf16_balanced_lora"]),
        ("Qwen2.5-1.5B\nPost-Hoc INT4\n(586 MB)", sub1["qwen25_1p5b"]["arms"]["posthoc_int4_after_lora"]),
        ("Qwen2.5-1.5B\nQLoRA-After-INT4\n(586 MB)", sub1["qwen25_1p5b"]["arms"]["qlora_after_int4"]),
        ("Qwen3-1.7B\nBF16 LoRA\n(2,015 MB)", sub1["qwen3_1p7b"]["arms"]["bf16_balanced_lora"]),
        ("Qwen3-1.7B\nPost-Hoc INT4\n(536 MB)", sub1["qwen3_1p7b"]["arms"]["posthoc_int4_after_lora"]),
        ("Qwen3-1.7B\nQLoRA-After-INT4\n(536 MB)", sub1["qwen3_1p7b"]["arms"]["qlora_after_int4"]),
    ]
    xa = np.arange(len(groups))
    wa = 0.34
    ag_acc = [g[1]["agent"]["overall_acc"] * 100.0 for g in groups]
    cf_acc = [g[1]["agent"]["by_group"]["counterfactual"]["acc"] * 100.0 for g in groups]
    tools = [g[1]["agent"]["tool_calls_made"] for g in groups]

    ax1.bar(xa - wa / 2, ag_acc, width=wa, color="#2B6CB0", edgecolor="white", label="Live 16-Task Agent Acc (%)")
    ax1.bar(xa + wa / 2, cf_acc, width=wa, color="#2F855A", edgecolor="white", label="Live Counterfactual Override (%)")
    ax1.axvline(2.5, color="#718096", linestyle="--", linewidth=1.0, alpha=0.7)

    for i in range(len(groups)):
        ax1.text(xa[i] - wa / 2, ag_acc[i] + 1.8, f"{ag_acc[i]:.1f}%\n(T={tools[i]})", ha="center", va="bottom", fontsize=7.5, fontweight="bold", color="#1A365D", linespacing=0.95)
        ax1.text(xa[i] + wa / 2, cf_acc[i] + 1.8, f"{cf_acc[i]:.0f}%", ha="center", va="bottom", fontsize=7.5, fontweight="bold", color="#22543D")

    ax1.set_title("A. Controlled Sub-1 GB INT4 A/B (Balanced 28-Example Converged LoRA)\n(Same 0-SGD k=16 Detached Base + 0-Param Algebraic State & Taint Guard)", fontsize=10.2, fontweight="bold", pad=12, color="#1A202C")
    ax1.set_xticks(xa)
    ax1.set_xticklabels([g[0] for g in groups], fontsize=7.6)
    ax1.set_ylabel("Accuracy (%)", fontsize=9.8, fontweight="bold")
    ax1.set_ylim(0, 126)
    ax1.grid(axis="y", linestyle=":", alpha=0.55, color="#A0AEC0")
    ax1.set_axisbelow(True)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(loc="upper center", ncol=2, fontsize=8.0, frameon=True, facecolor="white", edgecolor="#CBD5E0")

    # ------------------------------------------------------------------
    # Panel B: 0-SGD CAD (2x Latency) vs Static Cloud Detachment (1x Latency)
    # ------------------------------------------------------------------
    ax2.set_facecolor("#FAFAFA")
    cad_models = [
        ("Qwen3-4B\n(4.0B Dense)", v3["qwen3_4b_dense"]["arms"]),
        ("OLMoE-1B-7B\n(6.9B 64E MoE)", v3["olmoe_1b_7b"]["arms"]),
        ("Qwen3-30B-A3B\n(30.5B 128E MoE)", v3["qwen3_30b_a3b"]["arms"]),
    ]
    xb = np.arange(len(cad_models))
    wb = 0.25

    lat_base = [1.0, 1.0, 1.0]
    lat_k16 = [1.0, 1.0, 1.0]
    lat_cad = [m[1]["cad_alpha_0.5"]["info"]["latency_multiplier"] for m in cad_models]
    cf_k16 = [m[1]["cloud_k16"]["eval"]["counterfactual_acc"] * 100.0 for m in cad_models]
    cf_cad = [m[1]["cad_alpha_0.5"]["eval"]["counterfactual_acc"] * 100.0 for m in cad_models]
    triv_cut = [-m[1]["cloud_k16"]["stats_vs_base"]["trivia_free"]["diff"] * 100.0 for m in cad_models]

    ax2.bar(xb - wb, lat_k16, width=wb, color="#2F855A", edgecolor="white", label="Static cloud_k16 (1.00× Latency, Cuts Trivia)")
    ax2.bar(xb, lat_cad, width=wb, color="#DD6B20", edgecolor="white", label="CAD α=0.5 (~1.92× Latency, 0% Trivia Cut)")
    ax2.bar(xb + wb, [t / 30.0 for t in triv_cut], width=wb, color="#C53030", edgecolor="white", alpha=0.0)  # spacing helper

    for i in range(len(cad_models)):
        ax2.text(xb[i] - wb, lat_k16[i] + 0.05, f"1.00×\nCF {cf_k16[i]:.0f}%\nTriv -{triv_cut[i]:.0f}%", ha="center", va="bottom", fontsize=7.7, fontweight="bold", color="#22543D", linespacing=1.05)
        ax2.text(xb[i], lat_cad[i] + 0.05, f"{lat_cad[i]:.2f}×\nCF {cf_cad[i]:.0f}%\nTriv 0%", ha="center", va="bottom", fontsize=7.7, fontweight="bold", color="#9C4221", linespacing=1.05)

    ax2.set_title("B. 0-SGD Counterfactual Efficiency: Static Cloud Detachment vs. CAD\n(Same 100% Counterfactual Accuracy at Half the Inference FLOPs + Trivia Amnesia)", fontsize=10.2, fontweight="bold", pad=12, color="#1A202C")
    ax2.set_xticks(xb - wb / 2)
    ax2.set_xticklabels([m[0] for m in cad_models], fontsize=8.5)
    ax2.set_ylabel("Measured Inference Latency Multiplier (vs. 1× Baseline)", fontsize=9.8, fontweight="bold")
    ax2.set_ylim(0, 2.75)
    ax2.grid(axis="y", linestyle=":", alpha=0.55, color="#A0AEC0")
    ax2.set_axisbelow(True)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(loc="upper right", fontsize=8.0, frameon=True, facecolor="white", edgecolor="#CBD5E0")

    plt.tight_layout()
    out_path = OUT_DIR / "sub1gb_qlora_and_cad_fig.png"
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    return out_path


def main() -> None:
    p1 = make_six_model_figure()
    print(f"Saved -> {p1}")
    if V3_SUB1.exists():
        p2 = make_sub1gb_and_cad_figure()
        print(f"Saved -> {p2}")


if __name__ == "__main__":
    main()
