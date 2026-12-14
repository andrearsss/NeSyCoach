import csv
import json
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev

ROOT = Path(__file__).resolve().parent.parent

# The LLM judge scores the matched pairs of every evaluation window
# (results/all_models_matched_pairs_{W}s.jsonl) at several sampling temperatures.
# All runs are collected in one CSV: window,temperature,tech,gt,pred,score (score 1-5).
INPUT_CSV = ROOT / "results" / "llm_acc_output_sensitivity.csv"
OUTPUT_JSON = ROOT / "results" / "llm_acc_results_sensitivity.json"


def _window_key(tag):
    """Sort '3s', '6s', '9s' numerically."""
    return float(tag.rstrip("s"))


def _stats(s):
    return {
        "llm_accuracy": mean(s),
        "std": stdev(s) if len(s) > 1 else 0.0,
        "n_pairs": len(s),
        "score_distribution": {str(k): s.count(k) for k in range(1, 6)},
    }


def compute_llm_accuracy(csv_path):
    """Return {window: {temperature: {model: stats}}}, windows and temperatures sorted."""
    scores = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    with open(csv_path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            temperature = f"{float(row['temperature']):.1f}"
            scores[row["window"]][temperature][row["tech"]].append(int(row["score"]))

    results = {}
    for window in sorted(scores, key=_window_key):
        results[window] = {}
        for temperature in sorted(scores[window], key=float):
            results[window][temperature] = {
                model: _stats(s) for model, s in scores[window][temperature].items()
            }
    return results


if __name__ == "__main__":
    if not INPUT_CSV.exists():
        sys.exit(
            f"Missing {INPUT_CSV}: run the LLM judge on "
            f"results/all_models_matched_pairs_{{W}}s.jsonl first."
        )
    results = compute_llm_accuracy(INPUT_CSV)
    with open(OUTPUT_JSON, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=4)
    for window, by_temp in results.items():
        for temperature, by_model in by_temp.items():
            print(f"window={window} T={temperature}")
            for model, r in by_model.items():
                print(f"  {model:10s} {r['llm_accuracy']:.3f} ± {r['std']:.3f} (n={r['n_pairs']})")
