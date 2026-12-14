"""
Profiling Analysis: Runtime and Memory Characteristics Across Model Variants
============================================================================
Reads aggregate profiling statistics from profiling_* folders and produces figures in both PDF and PNG formats.
"""

from __future__ import annotations

import csv
import json
import os
import re
from typing import Dict, List

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.ticker import MultipleLocator


# Font scale
FS_BASE = 18
FS_TITLE = 15
FS_ANNOT = 13
FS_SMALL = 15

mpl.rcParams.update(
    {
        "font.size": FS_BASE,
        "axes.titlesize": FS_TITLE,
        "axes.labelsize": FS_BASE,
        "xtick.labelsize": FS_BASE,
        "ytick.labelsize": FS_BASE,
        "legend.fontsize": FS_BASE,
    }
)


VARIANT_ORDER = ["Lite", "Full", "Heavy"]
RESULTS_DIR = "results"
DEFAULT_WINDOW = "window_6s"  # matching window of the results shown next to profiling
RESULTS_FOLDERS = {
    "Lite": os.path.join(RESULTS_DIR, "results_lite", DEFAULT_WINDOW),
    "Full": os.path.join(RESULTS_DIR, "results_full", DEFAULT_WINDOW),
    "Heavy": os.path.join(RESULTS_DIR, "results_heavy", DEFAULT_WINDOW),
}
VARIANT_FOLDERS = {
    "Lite": "profiling_lite",
    "Full": "profiling_full",
    "Heavy": "profiling_heavy",
}
MOBILE_VARIANT_FOLDERS = {
    "Lite": "mobile_profiling_lite",
    "Full": "mobile_profiling_full",
    "Heavy": "mobile_profiling_heavy",
}
LAPTOP_PROFILING_DIR = os.path.join("profiling", "laptop")
MOBILE_PROFILING_DIR = os.path.join("profiling", "mobile")

VARIANT_PALETTE = {
    "Lite": "#4C72B0",
    "Full": "#DD8452",
    "Heavy": "#55A868",
}

LATENCY_STAGE_METRICS = [
    "latency_frame_preparation_ms",
    "latency_pose_inference_ms",
    "latency_smoothing_ms",
    "latency_graph_query_ms",
    "latency_geometric_analysis_ms",
    "latency_correction_logic_ms",
]

LATENCY_TOTAL_METRICS = ["latency_end_to_end_ms", "throughput_fps"]
MEMORY_METRICS = [
    "memory_baseline_mb",
    "memory_mean_frame_peak_mb",
    "memory_peak_mb",
    "memory_delta_mb",
]

DISPLAY_NAMES = {
    "latency_frame_preparation_ms": "Frame Preparation",
    "latency_pose_inference_ms": "Pose Inference",
    "latency_smoothing_ms": "Temporal Smoothing",
    "latency_graph_query_ms": "Graph Query",
    "latency_geometric_analysis_ms": "Biomechanical Analysis",
    "latency_correction_logic_ms": "Reasoner",
    "latency_end_to_end_ms": "End-to-End Latency",
    "throughput_fps": "Throughput",
    "memory_baseline_mb": "Baseline Memory",
    "memory_mean_frame_peak_mb": "Mean Frame Peak",
    "memory_peak_mb": "Peak Memory",
    "memory_delta_mb": "Memory Delta",
}

UNITS = {
    "latency_frame_preparation_ms": "ms",
    "latency_pose_inference_ms": "ms",
    "latency_smoothing_ms": "ms",
    "latency_graph_query_ms": "ms",
    "latency_geometric_analysis_ms": "ms",
    "latency_correction_logic_ms": "ms",
    "latency_end_to_end_ms": "ms",
    "throughput_fps": "FPS",
    "memory_baseline_mb": "MB",
    "memory_mean_frame_peak_mb": "MB",
    "memory_peak_mb": "MB",
    "memory_delta_mb": "MB",
}


def variant_sort_key(name: str) -> tuple[int, str]:
    if name in VARIANT_ORDER:
        return (VARIANT_ORDER.index(name), name)
    return (len(VARIANT_ORDER), name)


def infer_variant_name(folder_name: str) -> str:
    suffix = folder_name.replace("profiling_", "").strip().lower()
    if suffix == "lite":
        return "Lite"
    if suffix == "full":
        return "Full"
    if suffix == "heavy":
        return "Heavy"
    return suffix.capitalize() if suffix else folder_name


def discover_variant_folders() -> Dict[str, List[str]]:
    """Return {variant_name: [folder, ...]} grouping repetition folders per variant."""
    available: Dict[str, List[str]] = {}
    base = LAPTOP_PROFILING_DIR
    for entry in os.listdir(base):
        full = os.path.join(base, entry)
        if not os.path.isdir(full) or not entry.startswith("profiling_"):
            continue
        if entry.startswith("profiling_mobile_"):
            continue
        csv_path = os.path.join(full, "aggregate_profiling_summary.csv")
        if not os.path.exists(csv_path):
            continue
        suffix = entry[len("profiling_"):]
        m = re.match(r"^([a-zA-Z]+)\d*$", suffix)
        if m:
            variant_name = infer_variant_name("profiling_" + m.group(1))
            available.setdefault(variant_name, []).append(full)
    return dict(sorted(available.items(), key=lambda item: variant_sort_key(item[0])))


def discover_mobile_variant_folders() -> Dict[str, List[str]]:
    """Return {variant_name: [folder, ...]} for mobile repetition folders."""
    available: Dict[str, List[str]] = {}
    base = MOBILE_PROFILING_DIR
    for entry in os.listdir(base):
        full = os.path.join(base, entry)
        if not os.path.isdir(full):
            continue
        if entry.startswith("mobile_profiling_"):
            suffix = entry[len("mobile_profiling_"):]
        elif entry.startswith("profiling_mobile_"):
            suffix = entry[len("profiling_mobile_"):]
        else:
            continue
        csv_path = os.path.join(full, "aggregate_profiling_summary.csv")
        if not os.path.exists(csv_path):
            continue
        m = re.match(r"^([a-zA-Z]+)\d*$", suffix)
        if m:
            variant_name = infer_variant_name("profiling_" + m.group(1))
            available.setdefault(variant_name, []).append(full)
    return dict(sorted(available.items(), key=lambda item: variant_sort_key(item[0])))


def aggregate_repetitions(
    rep_data_list: List[Dict[str, Dict[str, float]]]
) -> Dict[str, Dict[str, float]]:
    """Combine per-repetition aggregate stats into a single aggregate."""
    if len(rep_data_list) == 1:
        return rep_data_list[0]
    all_metrics: set = set()
    for d in rep_data_list:
        all_metrics.update(d.keys())
    result: Dict[str, Dict[str, float]] = {}
    for metric in all_metrics:
        entries = [d[metric] for d in rep_data_list if metric in d]
        means = np.array([e["mean"] for e in entries])
        stds = np.array([e["std"] for e in entries])
        medians = np.array([e["median"] for e in entries])
        result[metric] = {
            "mean":   float(means.mean()),
            "median": float(medians.mean()),
            "std":    float(np.sqrt((stds ** 2).mean() + means.var())),
        }
    return result


def load_aggregate_csv(csv_path: str) -> Dict[str, Dict[str, float]]:
    data: Dict[str, Dict[str, float]] = {}
    with open(csv_path, newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            metric = row["metric"].strip()
            data[metric] = {
                "mean":   float(row["mean"]),
                "median": float(row["median"]),
                "std":    float(row["std"]),
            }

    cap = data.pop("latency_capture_ms", None)
    pre = data.pop("latency_preprocessing_ms", None)
    if cap is not None and pre is not None:
        data["latency_frame_preparation_ms"] = {
            "mean":   cap["mean"]   + pre["mean"],
            "median": cap["median"] + pre["median"],
            "std":    (cap["std"] ** 2 + pre["std"] ** 2) ** 0.5,
        }

    return data


def collect_all_profiling_data() -> Dict[str, Dict[str, Dict[str, float]]]:
    folders_map = discover_variant_folders()
    if not folders_map:
        raise FileNotFoundError(
            "No profiling_* folder containing aggregate_profiling_summary.csv was found."
        )
    result: Dict[str, Dict[str, Dict[str, float]]] = {}
    for variant, folders in folders_map.items():
        rep_data = [
            load_aggregate_csv(os.path.join(f, "aggregate_profiling_summary.csv"))
            for f in sorted(folders)
        ]
        result[variant] = aggregate_repetitions(rep_data)
        if len(folders) > 1:
            print(f"  {variant}: aggregated {len(folders)} repetitions ({', '.join(sorted(folders))})")
    return result


def collect_mobile_profiling_data() -> Dict[str, Dict[str, Dict[str, float]]]:
    folders_map = discover_mobile_variant_folders()
    if not folders_map:
        raise FileNotFoundError(
            "No mobile_profiling_* or profiling_mobile_* folder containing aggregate_profiling_summary.csv was found."
        )
    result: Dict[str, Dict[str, Dict[str, float]]] = {}
    for variant, folders in folders_map.items():
        rep_data = [
            load_aggregate_csv(os.path.join(f, "aggregate_profiling_summary.csv"))
            for f in sorted(folders)
        ]
        result[variant] = aggregate_repetitions(rep_data)
        if len(folders) > 1:
            print(f"  {variant}: aggregated {len(folders)} repetitions ({', '.join(sorted(folders))})")
    return result


def style_ax(ax, xlabel: str = "", ylabel: str = "", title: str = "") -> None:
    ax.set_xlabel(xlabel, fontsize=FS_BASE)
    ax.set_ylabel(ylabel, fontsize=FS_BASE)
    #ax.set_title(title, fontsize=FS_TITLE, fontweight="bold", pad=8)
    ax.grid(axis="y", which="major", linestyle="--", linewidth=0.6, alpha=0.55)
    ax.grid(axis="y", which="minor", linestyle=":", linewidth=0.4, alpha=0.35)
    ax.spines[["top", "right"]].set_visible(False)


def save_figure(fig, out_dir: str, filename: str) -> None:
    pdf_path = os.path.join(out_dir, f"{filename}.pdf")
    png_path = os.path.join(out_dir, f"{filename}.png")
    fig.savefig(pdf_path, bbox_inches="tight", dpi=300)
    fig.savefig(png_path, bbox_inches="tight", dpi=200)
    print(f"  Saved: {pdf_path}")
    plt.close(fig)


def metric_value(
    all_data: Dict[str, Dict[str, Dict[str, float]]],
    variant: str,
    metric: str,
    stat: str = "mean",
) -> float:
    return all_data[variant][metric][stat]


def fig_latency_breakdown(
    all_data: Dict[str, Dict[str, Dict[str, float]]], variants: List[str], out_dir: str
) -> None:
    plot_metrics = [m for m in LATENCY_STAGE_METRICS if m != "latency_frame_preparation_ms"]

    fig, ax = plt.subplots(figsize=(18, 8))
    x = np.arange(len(plot_metrics)) * 1.5
    n_variants = len(variants)
    group_w = 1.40
    bar_w = group_w / max(n_variants, 1)

    for idx, variant in enumerate(variants):
        offset = (idx - (n_variants - 1) / 2.0) * bar_w
        means = []
        stds = []
        for metric in plot_metrics:
            m_mean = metric_value(all_data, variant, metric, "mean")
            m_std  = metric_value(all_data, variant, metric, "std")
            if metric == "latency_pose_inference_ms":
                fp_mean = metric_value(all_data, variant, "latency_frame_preparation_ms", "mean")
                fp_std  = metric_value(all_data, variant, "latency_frame_preparation_ms", "std")
                m_mean += fp_mean
                m_std   = (m_std ** 2 + fp_std ** 2) ** 0.5
            means.append(m_mean)
            stds.append(m_std)
        total_latency = metric_value(all_data, variant, "latency_end_to_end_ms", "mean")

        bars = ax.bar(
            x + offset,
            means,
            yerr=stds,
            width=bar_w * 1.0,
            color=VARIANT_PALETTE.get(variant, "#7F8C8D"),
            edgecolor="white",
            linewidth=0.7,
            label=variant,
            zorder=3,
            error_kw={"elinewidth": 1.0, "capsize": 3, "capthick": 1.0},
        )

        for bar, mean, std in zip(bars, means, stds):
            share = 100.0 * mean / total_latency if total_latency > 0 else 0.0
            cx = bar.get_x() + bar.get_width() / 2
            # ms value inside the bar (only when bar is tall enough)
            if bar.get_height() >= 15:
                ax.text(
                    cx,
                    bar.get_height() / 2,
                    f"{mean:.2f}",
                    va="center",
                    ha="center",
                    fontsize=FS_BASE - 2,
                    color="white",
                    fontweight="bold",
                    rotation=90,
                )
            # percentage above the bar
            ax.text(
                cx,
                bar.get_height() + std + 0.5,
                f"{share:.1f}%",
                va="bottom",
                ha="center",
                fontsize=FS_BASE + 2,
                color=VARIANT_PALETTE.get(variant, "#333333"),
            )

    ax.set_xticks(x)
    ax.set_xticklabels(
        [DISPLAY_NAMES[m] for m in plot_metrics],
        fontsize=FS_BASE + 4,
        rotation=30,
        ha="right",
    )
    ax.yaxis.set_minor_locator(MultipleLocator(5))
    ax.grid(axis="y", which="major", linestyle="--", linewidth=0.6, alpha=0.55)
    ax.grid(axis="y", which="minor", linestyle=":", linewidth=0.4, alpha=0.30)
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_ylabel("Mean Latency (ms)", fontsize=FS_BASE + 4)
    #ax.set_title("Latency Breakdown by Pipeline Stage", fontsize=FS_TITLE, fontweight="bold", pad=10)

    for variant in variants:
        e2e = metric_value(all_data, variant, "latency_end_to_end_ms", "mean")
        color = VARIANT_PALETTE.get(variant, "#555555")
        ax.axhline(e2e, color=color, linewidth=1.2, linestyle="--", zorder=4, alpha=0.85)
        y_offset = -0.5 if variant == "Lite" else 0.5
        v_align = "top" if variant == "Lite" else "bottom"
        ax.text(
            0.85, e2e + y_offset,
            f"{e2e:.1f} ms",
            va=v_align, ha="right", fontsize=FS_BASE, color=color, style="italic",
            transform=ax.get_yaxis_transform(),
        )

    max_total = max(metric_value(all_data, variant, "latency_end_to_end_ms", "mean") for variant in variants)
    ax.set_ylim(0, min(max_total * 1.45, 300))

    existing_handles, existing_labels = ax.get_legend_handles_labels()
    e2e_handle = Line2D([0], [0], color="#555555", linewidth=1.2, linestyle="--", label="End-to-end")
    ax.legend(handles=existing_handles + [e2e_handle], frameon=False, loc="upper right")

    fig.tight_layout()
    save_figure(fig, out_dir, "fig1_latency_breakdown")


def fig_core_kpis(
    all_data: Dict[str, Dict[str, Dict[str, float]]], variants: List[str], out_dir: str
) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(15, 5.2))
    metrics = ["latency_end_to_end_ms", "throughput_fps", "memory_peak_mb"]
    ylabels = ["Latency (ms)", "Throughput (FPS)", "Memory (MB)"]
    x = np.arange(len(variants))

    for ax, metric, ylabel in zip(axes, metrics, ylabels):
        means = [metric_value(all_data, variant, metric, "mean") for variant in variants]
        stds = [metric_value(all_data, variant, metric, "std") for variant in variants]
        colors = [VARIANT_PALETTE.get(variant, "#7F8C8D") for variant in variants]

        bars = ax.bar(
            x,
            means,
            yerr=stds,
            color=colors,
            edgecolor="white",
            linewidth=0.8,
            zorder=3,
            error_kw={"elinewidth": 1.1, "capsize": 4, "capthick": 1.1},
        )

        for bar, mean, std in zip(bars, means, stds):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                mean + max(stds) * 0.55 + max(means) * 0.03,
                f"{mean:.2f}\n±{std:.2f}",
                ha="center",
                va="bottom",
                fontsize=FS_BASE,
                fontweight="bold",
            )

        style_ax(ax, xlabel="Model Variant", ylabel=ylabel, title=DISPLAY_NAMES[metric])
        ax.set_xticks(x)
        ax.set_xticklabels(variants)
        if metric == "throughput_fps":
            ax.yaxis.set_minor_locator(MultipleLocator(1))
        else:
            ax.yaxis.set_minor_locator(MultipleLocator(max(max(means) / 10.0, 1.0)))
        ax.set_ylim(0, max(means) * 1.45)

    fig.tight_layout()
    save_figure(fig, out_dir, "fig2_core_kpis")


def fig_memory_profile(
    all_data: Dict[str, Dict[str, Dict[str, float]]], variants: List[str], out_dir: str
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.5))
    x = np.arange(len(variants))

    left_metrics = [
        "memory_baseline_mb",
        "memory_mean_frame_peak_mb",
        "memory_peak_mb",
    ]
    width = 0.27

    for idx, metric in enumerate(left_metrics):
        means = [metric_value(all_data, variant, metric, "mean") for variant in variants]
        stds = [metric_value(all_data, variant, metric, "std") for variant in variants]
        offset = (idx - 1) * width
        bars = axes[0].bar(
            x + offset,
            means,
            width=width * 0.92,
            yerr=stds,
            label=DISPLAY_NAMES[metric],
            color=["#8DA0CB", "#66C2A5", "#FC8D62"][idx],
            edgecolor="white",
            linewidth=0.7,
            zorder=3,
            error_kw={"elinewidth": 1.0, "capsize": 3, "capthick": 1.0},
        )
        for bar, mean in zip(bars, means):
            axes[0].text(
                bar.get_x() + bar.get_width() / 2,
                mean / 2,
                f"{mean:.0f}",
                ha="center",
                va="center",
                rotation=90,
                fontsize=FS_BASE,
                color="white",
                fontweight="bold",
            )

    style_ax(
        axes[0],
        xlabel="Model Variant",
        ylabel="Memory (MB)",
        title="Steady-State and Peak Memory",
    )
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(variants)
    axes[0].legend(frameon=False, loc="upper center",
                   bbox_to_anchor=(0.5, -0.18), ncol=3, fontsize=FS_SMALL)
    axes[0].yaxis.set_minor_locator(MultipleLocator(10))

    delta_means = [metric_value(all_data, variant, "memory_delta_mb", "mean") for variant in variants]
    delta_stds = [metric_value(all_data, variant, "memory_delta_mb", "std") for variant in variants]
    colors = [VARIANT_PALETTE.get(variant, "#7F8C8D") for variant in variants]
    bars = axes[1].bar(
        x,
        delta_means,
        yerr=delta_stds,
        color=colors,
        edgecolor="white",
        linewidth=0.8,
        zorder=3,
        error_kw={"elinewidth": 1.1, "capsize": 4, "capthick": 1.1},
    )
    for bar, mean, std in zip(bars, delta_means, delta_stds):
        axes[1].text(
            bar.get_x() + bar.get_width() / 2,
            mean + std + 1.0,
            f"{mean:.2f}\n±{std:.2f}",
            ha="center",
            va="bottom",
            fontsize=FS_ANNOT,
            fontweight="bold",
        )

    style_ax(
        axes[1],
        xlabel="Model Variant",
        ylabel="Memory Increase (MB)",
        title="Incremental Memory Footprint",
    )
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(variants)
    axes[1].yaxis.set_minor_locator(MultipleLocator(2))
    axes[1].set_ylim(0, max(delta_means) + max(delta_stds) * 2.5)

    fig.tight_layout()
    save_figure(fig, out_dir, "fig3_memory_profile")



def load_detection_metrics() -> Dict[str, Dict[str, float]]:
    result: Dict[str, Dict[str, float]] = {}
    for variant, folder in RESULTS_FOLDERS.items():
        path = os.path.join(folder, "global_results.json")
        if not os.path.exists(path):
            continue
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        det = data["detection_average"]
        result[variant] = {
            "precision": det["precision"],
            "recall": det["recall"],
            "f1": det["f1"],
        }
    return result


def fig_efficiency_scatter(
    all_data: Dict[str, Dict[str, Dict[str, float]]],
    det_metrics: Dict[str, Dict[str, float]],
    variants: List[str],
    out_dir: str,
) -> None:
    """FPS vs. F1 scatter: one annotated point per variant with real-time threshold."""
    variants = [v for v in variants if v in det_metrics]
    if not variants:
        return

    fig, ax = plt.subplots(figsize=(8, 5.5))

    fps_vals = [metric_value(all_data, v, "throughput_fps", "mean") for v in variants]
    f1_vals = [det_metrics[v]["f1"] for v in variants]

    for v, fps, f1 in zip(variants, fps_vals, f1_vals):
        color = VARIANT_PALETTE.get(v, "#7F8C8D")
        ax.scatter(fps, f1, color=color, s=200, zorder=5, edgecolors="white", linewidths=1.5)
        ax.annotate(
            v,
            xy=(fps, f1),
            xytext=(6, 6),
            textcoords="offset points",
            fontsize=FS_BASE,
            color=color,
            fontweight="bold",
        )

    ax.axvline(5, color="#DF4747", linewidth=1.3, linestyle="--", zorder=3, alpha=0.8)
    ax.set_xlabel("Throughput (FPS)")
    ax.set_ylabel("F1-score")
    # Enforce a minimum y-span so tiny F1 differences don't look like large gaps.
    F1_MIN_HALF_SPAN = 0.05
    f1_lo, f1_hi = min(f1_vals), max(f1_vals)
    f1_mid = (f1_lo + f1_hi) / 2
    f1_half = max((f1_hi - f1_lo) * 1.5, F1_MIN_HALF_SPAN)
    y_lo = max(0.0, f1_mid - f1_half)
    y_hi = min(1.0, f1_mid + f1_half)

    ax.text(
        5.5, y_hi - (y_hi - y_lo) * 0.03,
        "Reference\n(5 FPS)",
        color="#DF4747",
        fontsize=FS_ANNOT,
        va="top",
    )
    ax.set_xlim(0, max(fps_vals) * 1.25)
    ax.set_ylim(y_lo, y_hi)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(which="major", linestyle="--", linewidth=0.6, alpha=0.55)
    ax.grid(which="minor", linestyle=":", linewidth=0.4, alpha=0.35)

    fig.tight_layout()
    save_figure(fig, out_dir, "fig5_efficiency_scatter")




def print_summary(all_data: Dict[str, Dict[str, Dict[str, float]]], variants: List[str]) -> None:
    print("\nProfiling summary")
    print("-" * 72)
    for variant in variants:
        latency = metric_value(all_data, variant, "latency_end_to_end_ms", "mean")
        fps = metric_value(all_data, variant, "throughput_fps", "mean")
        peak_mem = metric_value(all_data, variant, "memory_peak_mb", "mean")
        print(
            f"{variant:>6s} | "
            f"latency={latency:7.3f} ms | "
            f"throughput={fps:6.3f} FPS | "
            f"peak_memory={peak_mem:7.3f} MB"
        )


def main() -> None:
    out_dir = os.path.join("plots", "profiling_plots")
    os.makedirs(out_dir, exist_ok=True)

    print("Loading profiling aggregates ...")
    all_data = collect_all_profiling_data()
    variants = list(all_data.keys())

    print_summary(all_data, variants)

    print("\nLoading detection metrics ...")
    det_metrics = load_detection_metrics()
    if det_metrics:
        print("  Found:", ", ".join(f"{v} (F1={m['f1']:.3f})" for v, m in det_metrics.items()))
    else:
        print("  No results_* folders found; skipping efficiency figures.")

    print("\nGenerating figures ...")
    fig_latency_breakdown(all_data, variants, out_dir)
    fig_core_kpis(all_data, variants, out_dir)
    fig_memory_profile(all_data, variants, out_dir)
    if det_metrics:
        fig_efficiency_scatter(all_data, det_metrics, variants, out_dir)

    print(f"\nAll figures written to './{out_dir}/' (PDF + PNG per figure)")


def main_mobile() -> None:
    out_dir = os.path.join("plots", "profiling_mobile_plots")
    os.makedirs(out_dir, exist_ok=True)

    print("\n" + "=" * 72)
    print("Mobile profiling")
    print("=" * 72)

    print("Loading mobile profiling aggregates ...")
    try:
        all_data = collect_mobile_profiling_data()
    except FileNotFoundError as exc:
        print(f"  Skipped: {exc}")
        return

    variants = list(all_data.keys())
    print_summary(all_data, variants)

    print("\nLoading detection metrics for mobile efficiency figure ...")
    det_metrics = load_detection_metrics()
    if det_metrics:
        print("  Found:", ", ".join(f"{v} (F1={m['f1']:.3f})" for v, m in det_metrics.items()))
    else:
        print("  No results_* folders found; skipping efficiency scatter.")

    print("\nGenerating mobile figures ...")
    fig_latency_breakdown(all_data, variants, out_dir)
    fig_core_kpis(all_data, variants, out_dir)
    fig_memory_profile(all_data, variants, out_dir)
    if det_metrics:
        fig_efficiency_scatter(all_data, det_metrics, variants, out_dir)

    print(f"\nAll mobile figures written to './{out_dir}/' (PDF + PNG per figure)")


if __name__ == "__main__":
    main()
    main_mobile()
