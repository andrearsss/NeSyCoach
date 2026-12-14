"""
Analysis: Detection Performance Across Model Complexity Levels
==========================================================================
Reads detection_average metrics from results_lite, results_full, results_heavy
and produces plots for analysis.
"""

import json
import os
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches
from matplotlib.ticker import MultipleLocator, FormatStrFormatter
from matplotlib.colors import LinearSegmentedColormap
import warnings
warnings.filterwarnings("ignore")

#  Font scale
FS_BASE      = 20   # axis labels, tick labels, legend
FS_TITLE     = 17   # subplot titles
FS_ANNOT     = 15   # bar/point annotations
FS_SMALL     = 19   # secondary labels (rotated x-ticks, radar labels, etc.)

import matplotlib as mpl
mpl.rcParams.update({
    "font.size":        FS_BASE,
    "axes.titlesize":   FS_TITLE,
    "axes.labelsize":   FS_BASE,
    "xtick.labelsize":  FS_BASE,
    "ytick.labelsize":  FS_BASE,
    "legend.fontsize":  FS_BASE,
})

# ── Configuration ────────────────────────────────────────────────────────────

RESULTS_DIR  = "results"
DEFAULT_WINDOW = "6s"   # matching window used by the model-variant figures (fig1, fig3)
FOLDERS      = [os.path.join(RESULTS_DIR, f, f"window_{DEFAULT_WINDOW}")
                for f in ["results_lite", "results_full", "results_heavy"]]
LEVELS       = ["Lite", "Full", "Heavy"]

# Window sensitivity (fig4): every model across every matching window
WINDOWS      = ["3s", "6s", "9s"]
WS_MODELS    = {"Lite": "lite", "Full": "full", "Heavy": "heavy", "StreamVLM": "streamvlm"}
WS_MARKERS   = {"Lite": "o", "Full": "s", "Heavy": "^", "StreamVLM": "D"}
SIM_METRICS  = [("rouge", "f1", "ROUGE-L F1"), ("meteor", None, "METEOR"), ("bertscore", "f1", "BERTScore F1")]
# LLM-as-judge accuracy (llm_acc.py output), plotted next to the similarity metrics
LLM_ACC_JSON = os.path.join(RESULTS_DIR, "llm_acc_results_sensitivity.json")
LLM_ACC_TEMPERATURE = "0.7"   # judge temperature to plot ("0.0" or "0.7")
LLM_ACC_KEY, LLM_ACC_LABEL = "llm_acc", "LLM Accuracy (1-5)"
EXERCISES    = ["squat", "ttouchers", "gmornings", "ajrope", "bsquat", "hknees", "sgators"]
EX_LABELS    = {"squat": "Squat", "ttouchers": "T-Touchers", "gmornings": "Good Mornings",
                "ajrope": "Air Jump Rope", "bsquat": "Boxer Squat", "hknees": "High Knees",
                "sgators": "Shoulder Gators"}
METRICS      = ["precision", "recall", "f1"]
METRIC_LABELS = {"precision": "Precision", "recall": "Recall", "f1": "F1-Score"}
Y_OFFSET     = 0.2   # y-axis upper limit = max plotted value + Y_OFFSET

# Colour palette
PALETTE = {
    "Lite":   "#4C72B0",   # muted blue
    "Full":   "#DD8452",   # warm orange
    "Heavy":  "#55A868",   # muted green
    "StreamVLM": "#8172B3",  # muted purple
}
EX_COLORS = {
    "squat":      "#4878CF",
    "ttouchers":  "#D65F5F",
    "gmornings":  "#6ACC65",
    "ajrope":     "#B47CC7",
    "bsquat":     "#C4AD66",
    "hknees":     "#77BEDB",
    "sgators":    "#E377C2",
}
METRIC_COLORS = {
    "precision": "#1b6ca8",
    "recall":    "#c0392b",
    "f1":        "#27ae60",
}

# ── Helpers ───────────────────────────────────────────────────────────────────

def load_detection(folder: str) -> dict:
    """Load all detection_average blocks for a given results folder."""
    data = {}

    # Exercise-specific files
    for ex in EXERCISES:
        path = os.path.join(folder, f"{ex}_results.json")
        with open(path) as f:
            raw = json.load(f)
        data[ex] = raw["exercise_average"]["detection_average"]

    # Global file
    with open(os.path.join(folder, "global_results.json")) as f:
        raw = json.load(f)
    data["global"] = raw["detection_average"]

    return data


def collect_all() -> dict:
    """Return nested dict: level → source → metric."""
    return {level: load_detection(folder)
            for level, folder in zip(LEVELS, FOLDERS)}


# ── Plot helpers ──────────────────────────────────────────────────────────────

def style_ax(ax, xlabel="", ylabel="", title="", ylim=(0, 1)):
    ax.set_xlabel(xlabel, fontsize=FS_BASE)
    ax.set_ylabel(ylabel, fontsize=FS_BASE)
    ax.set_title(title, fontsize=FS_TITLE, fontweight="bold", pad=6)
    ax.set_ylim(ylim)
    ax.yaxis.set_minor_locator(MultipleLocator(0.05))
    ax.grid(axis="y", which="major", linestyle="--", linewidth=0.6, alpha=0.55)
    ax.grid(axis="y", which="minor", linestyle=":",  linewidth=0.4, alpha=0.35)
    ax.spines[["top", "right"]].set_visible(False)


def annotate_bars(ax, bars, fmt="{:.3f}", fontsize=FS_ANNOT, offset=0.012):
    for bar in bars:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2,
                h + offset, fmt.format(h),
                ha="center", va="bottom", fontsize=fontsize, fontweight="bold")


# ── Figure 1 · Global sensitivity – all metrics, all levels ──────────────────

def fig_global_sensitivity(all_data: dict, out_dir: str):
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.5))
    x = np.arange(len(LEVELS))
    width = 0.55
    # Shared y-axis: max over all subplots
    y_top = max(all_data[lv]["global"][m] for lv in LEVELS for m in METRICS) + Y_OFFSET

    for ax, metric, m_label in zip(axes, METRICS, [METRIC_LABELS[m] for m in METRICS]):
        values = [all_data[lv]["global"][metric] for lv in LEVELS]
        colors = [PALETTE[lv] for lv in LEVELS]
        bars = ax.bar(x, values, width=width, color=colors,
                      edgecolor="white", linewidth=0.8, zorder=3)
        annotate_bars(ax, bars)
        style_ax(ax, xlabel="Model Complexity", ylabel=m_label,
                 ylim=(0, y_top))
        ax.set_xticks(x)
        ax.set_xticklabels(LEVELS, fontsize=FS_BASE)

        # White lines at major ticks over the bars (invisible on the white background)
        major_step = 0.2
        ax.yaxis.set_major_locator(MultipleLocator(major_step))
        for y in np.arange(major_step, y_top, major_step):
            ax.axhline(y, color="white", linewidth=1.2, alpha=0.8, zorder=3.5)

        # Trend line
        ax.plot(x, values, "o--", color="#333333", linewidth=1.2,
                markersize=5, zorder=4, alpha=0.75)

    handles = [mpatches.Patch(color=PALETTE[lv], label=lv) for lv in LEVELS]
    fig.legend(handles=handles, loc="lower center", ncol=3,
               bbox_to_anchor=(0.5, -0.08), frameon=False, fontsize=FS_BASE)

    fig.tight_layout()
    path = os.path.join(out_dir, "fig1_global_sensitivity.pdf")
    fig.savefig(path, bbox_inches="tight", dpi=300)
    fig.savefig(path.replace(".pdf", ".png"), bbox_inches="tight", dpi=200)
    print(f"  Saved: {path}")
    plt.close(fig)


# ── Figure 2 · Per-exercise sensitivity – grouped bars ───────────────────────

def fig_per_exercise_sensitivity(all_data: dict, out_dir: str):
    fig, axes = plt.subplots(1, 3, figsize=(14, 5), sharey=True)
    n_ex   = len(EXERCISES)
    n_lev  = len(LEVELS)
    group_w = 0.72
    bar_w  = group_w / n_lev
    x      = np.arange(n_ex)

    for ax, metric in zip(axes, METRICS):
        for i, (level, lv) in enumerate(zip(LEVELS, LEVELS)):
            offsets = x - group_w / 2 + bar_w * i + bar_w / 2
            values  = [all_data[lv][ex][metric] for ex in EXERCISES]
            bars = ax.bar(offsets, values, width=bar_w * 0.92,
                          color=PALETTE[lv], edgecolor="white", linewidth=0.6,
                          label=lv, zorder=3)
            annotate_bars(ax, bars, fontsize=FS_ANNOT, offset=0.008)

        style_ax(ax, xlabel="Exercise",
                 ylabel=METRIC_LABELS[metric] if ax == axes[0] else "",
                 title=METRIC_LABELS[metric], ylim=(0, 1.1))
        ax.set_xticks(x)
        ax.set_xticklabels([EX_LABELS[e] for e in EXERCISES], fontsize=FS_SMALL)

    handles = [mpatches.Patch(color=PALETTE[lv], label=lv) for lv in LEVELS]
    fig.legend(handles=handles, loc="lower center", ncol=3,
               bbox_to_anchor=(0.5, -0.08), frameon=False, fontsize=FS_BASE)

    fig.tight_layout()
    path = os.path.join(out_dir, "fig2_per_exercise_sensitivity.pdf")
    fig.savefig(path, bbox_inches="tight", dpi=300)
    fig.savefig(path.replace(".pdf", ".png"), bbox_inches="tight", dpi=200)
    print(f"  Saved: {path}")
    plt.close(fig)


# ── Figure 3 · Line plots – metric trajectories across levels ────────────────

def fig_metric_trajectories(all_data: dict, out_dir: str):
    sources  = EXERCISES + ["global"]
    s_labels = {**EX_LABELS, "global": "Average"}
    markers  = ["o", "s", "^", "D", "v", "P", "X", "*"]

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    x = np.arange(len(LEVELS))

    # Shared y-axis: max over all subplots
    y_top = max(all_data[lv][src][m] for lv in LEVELS for src in sources for m in METRICS) + Y_OFFSET

    for ax, metric in zip(axes, METRICS):
        for src, mk in zip(sources, markers):
            vals = [all_data[lv][src][metric] for lv in LEVELS]
            color = EX_COLORS.get(src, "#555555")
            ax.plot(x, vals, marker=mk, linewidth=2.4, markersize=10,
                    color=color, label=s_labels[src], zorder=3)

        style_ax(ax, xlabel="Model Complexity",
                 ylabel=METRIC_LABELS[metric],
                 ylim=(0.2, y_top))
        ax.set_xticks(x)
        ax.set_xticklabels(LEVELS, fontsize=FS_BASE+2)

    handles = [plt.Line2D([0], [0], marker=mk, color=EX_COLORS.get(src, "#555555"),
                          linewidth=2.4, markersize=10, label=s_labels[src])
               for src, mk in zip(sources, markers)]
    fig.legend(handles=handles, loc="lower center", ncol=4,
               bbox_to_anchor=(0.5, -0.12), frameon=False, fontsize=FS_SMALL,
               columnspacing=1.2, handletextpad=0.6)

    fig.tight_layout()
    fig.subplots_adjust(bottom=0.24)
    
    path = os.path.join(out_dir, "fig3_metric_trajectories.pdf")
    fig.savefig(path, bbox_inches="tight", dpi=300)
    fig.savefig(path.replace(".pdf", ".png"), bbox_inches="tight", dpi=200)
    print(f"  Saved: {path}")
    plt.close(fig)


# ── Figure 6 · Delta analysis – gain from Lite → Heavy ───────────────────────

def fig_delta(all_data: dict, out_dir: str):
    sources  = EXERCISES + ["global"]
    s_labels = [EX_LABELS.get(s, "Global") for s in sources]

    fig, axes = plt.subplots(1, 3, figsize=(13, 5))

    x     = np.arange(len(sources))
    width = 0.35

    for ax, metric in zip(axes, METRICS):
        d_full  = [all_data["Full"][s][metric]  - all_data["Lite"][s][metric] for s in sources]
        d_heavy = [all_data["Heavy"][s][metric] - all_data["Lite"][s][metric] for s in sources]

        bars1 = ax.bar(x - width / 2, d_full,  width, label="Lite → Full",
                       color=PALETTE["Full"],  edgecolor="white", linewidth=0.7, zorder=3)
        bars2 = ax.bar(x + width / 2, d_heavy, width, label="Lite → Heavy",
                       color=PALETTE["Heavy"], edgecolor="white", linewidth=0.7, zorder=3)

        for bars in (bars1, bars2):
            for bar in bars:
                h = bar.get_height()
                sign = "+" if h >= 0 else ""
                ax.text(bar.get_x() + bar.get_width() / 2,
                        h + (0.007 if h >= 0 else -0.025),
                        f"{sign}{h:.3f}", ha="center", va="bottom",
                        fontsize=FS_ANNOT, fontweight="bold")

        ax.axhline(0, color="black", linewidth=0.8)
        yabs = max(abs(v) for v in d_full + d_heavy) + 0.07
        style_ax(ax, xlabel="Source",
                 ylabel="Δ " + METRIC_LABELS[metric] if ax == axes[0] else "",
                 title=f"Δ {METRIC_LABELS[metric]}", ylim=(-yabs, yabs))
        ax.set_xticks(x)
        ax.set_xticklabels(s_labels, fontsize=FS_SMALL, rotation=15, ha="right")

    handles = [mpatches.Patch(color=PALETTE["Full"],  label="Lite → Full"),
               mpatches.Patch(color=PALETTE["Heavy"], label="Lite → Heavy")]
    fig.legend(handles=handles, loc="lower center", ncol=2,
               bbox_to_anchor=(0.5, -0.10), frameon=False, fontsize=FS_BASE)

    fig.tight_layout()
    path = os.path.join(out_dir, "fig6_delta_analysis.pdf")
    fig.savefig(path, bbox_inches="tight", dpi=300)
    fig.savefig(path.replace(".pdf", ".png"), bbox_inches="tight", dpi=200)
    print(f"  Saved: {path}")
    plt.close(fig)


# ── Figure 4 · Window sensitivity – detection / similarity vs matching window ─
# Writes two figures: fig4_window_sensitivity_detection and fig4_window_sensitivity_similarity

def load_global(model: str, window: str) -> dict | None:
    """Global detection/similarity averages of one model at one window, or None if not evaluated."""
    path = os.path.join(RESULTS_DIR, f"results_{model}", f"window_{window}", "global_results.json")
    if not os.path.exists(path):
        print(f"  Warning: {path} not found, skipping")
        return None
    with open(path) as f:
        raw = json.load(f)
    det, sim = raw["detection_average"], raw["similarity_average"]
    values = {m: det[m] for m in METRICS}
    for key, sub, _ in SIM_METRICS:
        values[key] = sim[key][sub] if sub else sim[key]
    return values


def load_llm_acc() -> dict | None:
    """{window: {model: mean LLM score}} at LLM_ACC_TEMPERATURE, or None if llm_acc.py has not run."""
    if not os.path.exists(LLM_ACC_JSON):
        print(f"  Warning: {LLM_ACC_JSON} not found, LLM accuracy panel skipped")
        return None
    with open(LLM_ACC_JSON) as f:
        raw = json.load(f)
    return {w: {m: r["llm_accuracy"] for m, r in by_t.get(LLM_ACC_TEMPERATURE, {}).items()}
            for w, by_t in raw.items()}


def fig_window_sensitivity(out_dir: str):
    panels = [(m, METRIC_LABELS[m]) for m in METRICS] + [(k, lbl) for k, _, lbl in SIM_METRICS]
    win_secs = [float(w.rstrip("s")) for w in WINDOWS]

    # model → list of per-window value dicts (None where missing)
    data = {name: [load_global(folder, w) for w in WINDOWS] for name, folder in WS_MODELS.items()}
    data = {name: vals for name, vals in data.items() if any(v is not None for v in vals)}

    llm_acc = load_llm_acc()
    if llm_acc is not None:
        panels.append((LLM_ACC_KEY, LLM_ACC_LABEL))
        for name, vals in data.items():
            for w, v in zip(WINDOWS, vals):
                if v is not None:
                    v[LLM_ACC_KEY] = llm_acc.get(w, {}).get(WS_MODELS[name], np.nan)

    # Text summary
    print("\n── Window Sensitivity ─────────────────────────────────────────────")
    print(f"  {'Model':10s} {'Win':>4s} " + " ".join(f"{lbl:>13s}" for _, lbl in panels))
    for name, vals in data.items():
        for w, v in zip(WINDOWS, vals):
            if v is not None:
                print(f"  {name:10s} {w:>4s} " + " ".join(f"{v[k]:13.4f}" for k, _ in panels))

    def panel_vals(key):
        return [v[key] for vals in data.values() for v in vals
                if v is not None and not np.isnan(v[key])]

    handles = [plt.Line2D([0], [0], marker=WS_MARKERS[n], color=PALETTE[n],
                          linewidth=2.4, markersize=10, label=n) for n in data]

    # One figure per metric family
    for suffix, fig_panels in [("detection", panels[:3]), ("similarity", panels[3:])]:
        fig, axes = plt.subplots(1, len(fig_panels), figsize=(6 * len(fig_panels), 5.5))

        # Detection: shared 0-based y-range. Similarity metrics live on very different
        # scales (ROUGE ~0.17 vs BERTScore ~0.86), so each panel is zoomed on its own values.
        det_top = max(x for k, _ in fig_panels for x in panel_vals(k)) + Y_OFFSET

        for ax, (key, label) in zip(axes, fig_panels):
            if suffix == "detection":
                ylim = (0, det_top)
            elif key == LLM_ACC_KEY:
                # 1-5 judge score: zoom on the values, clamped to the score range
                pad = 0.25
                ylim = (max(1, min(panel_vals(key)) - pad), min(5, max(panel_vals(key)) + pad))
            else:
                pad = 0.10
                ylim = (max(0, min(panel_vals(key)) - pad), min(1, max(panel_vals(key)) + pad))
            for name, vals in data.items():
                pts = [(x, v[key]) for x, v in zip(win_secs, vals) if v is not None]
                ax.plot([p[0] for p in pts], [p[1] for p in pts],
                        marker=WS_MARKERS[name], linewidth=2.4, markersize=10,
                        color=PALETTE[name], label=name, zorder=3)
            style_ax(ax, xlabel="Matching Window (s)", ylabel=label, ylim=ylim)
            ax.set_xticks(win_secs)
            ax.set_xticklabels([f"{x:g}" for x in win_secs])
            ax.set_xlim(win_secs[0] - 0.6, win_secs[-1] + 0.6)
            if key == LLM_ACC_KEY:
                ax.yaxis.set_major_locator(MultipleLocator(0.2))
                ax.yaxis.set_major_formatter(FormatStrFormatter("%.1f"))
                ax.yaxis.set_minor_locator(MultipleLocator(0.1))
            elif suffix == "similarity":
                ax.yaxis.set_major_locator(MultipleLocator(0.05))
                ax.yaxis.set_major_formatter(FormatStrFormatter("%.2f"))
                ax.yaxis.set_minor_locator(MultipleLocator(0.01))

        fig.legend(handles=handles, loc="lower center", ncol=len(handles),
                   bbox_to_anchor=(0.5, -0.08), frameon=False, fontsize=FS_BASE)

        fig.tight_layout()
        fig.subplots_adjust(bottom=0.22)

        path = os.path.join(out_dir, f"fig4_window_sensitivity_{suffix}.pdf")
        fig.savefig(path, bbox_inches="tight", dpi=300)
        fig.savefig(path.replace(".pdf", ".png"), bbox_inches="tight", dpi=200)
        print(f"  Saved: {path}")
        plt.close(fig)


# ── Main ─────────────────────────────────────────────────────────────────────

def main():
    out_dir = "plots/results_plots"
    os.makedirs(out_dir, exist_ok=True)

    print("Loading detection data …")
    all_data = collect_all()

    # Quick textual summary
    print("\n── Detection Summary ──────────────────────────────────────────────")
    for lv in LEVELS:
        g = all_data[lv]["global"]
        print(f"  {lv:6s} | P={g['precision']:.4f}  R={g['recall']:.4f}  F1={g['f1']:.4f}")

    print("\nGenerating figures …")
    fig_global_sensitivity(all_data, out_dir)
    #fig_per_exercise_sensitivity(all_data, out_dir)
    fig_metric_trajectories(all_data, out_dir)
    #fig_delta(all_data, out_dir)
    fig_window_sensitivity(out_dir)

    print(f"\n✓ All figures written to './{out_dir}/'  (PDF + PNG per figure)")


if __name__ == "__main__":
    main()