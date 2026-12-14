"""
Evaluate StreamVLM predictions with the same matching and metrics used for our pipeline.

The input JSON is a list of per-clip records with ground-truth and predicted feedbacks
and their timestamps. Any metric already stored in the JSON (matched, tf_counts, rougeL,
meteor, bertscore_f1) is ignored: matching and scoring are recomputed with
`utils.evaluation_utils`, so the results are directly comparable with `evaluation.py`.
"""
import os
import json
from collections import defaultdict
from datetime import datetime
from typing import Dict, List

import jsonlines

from utils.evaluation_utils import (
    compare_subtitles,
    generate_comparison_report,
    aggregate_similarity_metrics,
    aggregate_detection_metrics,
    aggregate_global_average,
    save_results_to_json,
    merge_jsonl_files,
    export_all_models_matched_pairs,
    window_results_dir,
    WINDOWS,
)
from utils.subtitle import Subtitle


BASE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')

# FitCoach starts each clip TIMESTAMP_EPS (0.125s) before frame 0 so its strict `>` slicing keeps
# frame 0, but also measures GT from that start: GT ends up 0.125s late vs our SRTs and the preds.
GT_TIMESTAMP_OFFSET = 0.125


def to_subtitles(texts: List[str], timestamps: List[float]) -> List[Subtitle]:
    """
    Build Subtitle objects from feedback texts and their timestamps.
    Matching only uses the start time, so each feedback is a point event (start == end).
    Texts are kept as-is (not stripped), as FitCoach scores them.
    """
    if len(texts) != len(timestamps):
        raise ValueError(f"Mismatched lengths: {len(texts)} texts vs {len(timestamps)} timestamps")
    return [
        Subtitle(index=i + 1, start_time=float(t), end_time=float(t), text=text)
        for i, (text, t) in enumerate(zip(texts, timestamps))
    ]


def load_clips_by_exercise(json_path: str) -> Dict[str, Dict[str, dict]]:
    """
    Group the JSON records by exercise, inferred from the clip name ({ID}-{exercise}).
    """
    with open(json_path, 'r', encoding='utf-8') as f:
        records = json.load(f)

    by_exercise = defaultdict(dict)
    for rec in records:
        clip = rec['clip']
        exercise = clip.split('-', 1)[1]
        if clip in by_exercise[exercise]:
            print(f"Warning: duplicate clip {clip}, keeping the first occurrence")
            continue
        by_exercise[exercise][clip] = rec
    return by_exercise


def write_matched_pairs_jsonl(results: dict, output_path: str):
    """
    Same format as `export_matched_pairs_to_jsonl`, built from the already matched pairs.
    """
    with jsonlines.open(output_path, mode='w') as writer:
        for clip in sorted(results['clips']):
            for pair in results['clips'][clip]['scores']:
                if not pair['gt_text'].strip() or not pair['pred_text'].strip():
                    print(f"Warning: Discarded pair with empty feedback in {clip}")
                    continue
                writer.write({'ground-truth': pair['gt_text'], 'prediction': pair['pred_text']})
    print(f"Matched pairs saved to: {output_path}")


if __name__ == "__main__":

    input_json = os.path.join(BASE_DIR, 'results', 'streamvlm_responses_srt_clips_seed42_per_clip.json')
    results_root = os.path.join(BASE_DIR, 'results')

    metrics = ['rouge', 'meteor', 'bertscore']#, 'bleu']
    exercises = ['gmornings', 'ttouchers', 'squat', 'ajrope', 'bsquat', 'hknees', 'sgators']

    print("Starting at ", datetime.now().strftime("%H:%M:%S"))
    clips_by_exercise = load_clips_by_exercise(input_json)

    unknown = set(clips_by_exercise) - set(exercises)
    if unknown:
        print(f"Warning: skipping clips of unexpected exercises: {sorted(unknown)}")

    for window in WINDOWS:
        results_path = window_results_dir(results_root, 'streamvlm', window)
        all_exercise_results = {}
        matched_pairs_paths = []

        for exercise in exercises:
            clips = clips_by_exercise.get(exercise, {})

            print(f"{'='*50}")
            print(f"Starting evaluation for exercise: {exercise}")
            print(f"{'='*50}")
            print(f"Input JSON: {input_json}")
            print(f"Clips: {len(clips)}")
            print(f"Time Window: {window} seconds")
            print(f"Metrics: {', '.join(metrics)}\n")

            if not clips:
                print(f"Warning: no clips found for {exercise}, skipping")
                continue

            results = {'clips': {}}
            for clip, rec in sorted(clips.items()):
                print(f"Comparing {clip}...")
                results['clips'][clip] = compare_subtitles(
                    to_subtitles(rec['gt_feedbacks'], [t - GT_TIMESTAMP_OFFSET for t in rec['gt_timestamps']]),
                    to_subtitles(rec['pred_feedbacks'], rec['pred_timestamps']),
                    window,
                    metrics
                )

            matched_pairs_path = os.path.join(results_path, f"{exercise}_matched_pairs.jsonl")
            write_matched_pairs_jsonl(results, matched_pairs_path)
            matched_pairs_paths.append(matched_pairs_path)

            report = generate_comparison_report(results, exercise, False)
            print(report)

            # Aggregate per-exercise across all clips (pooled)
            results['exercise_average'] = {
                'similarity_average': aggregate_similarity_metrics(list(results['clips'].values())),
                'detection_average': aggregate_detection_metrics(results['clips'])
            }

            save_results_to_json(results, os.path.join(results_path, f"{exercise}_results.json"))
            all_exercise_results[exercise] = results

        # Pool all clips of all exercises
        global_results = aggregate_global_average(all_exercise_results)
        print(f'\nGlobal Results (window {window}s):\n')
        print(json.dumps(global_results, indent=4))
        save_results_to_json(global_results, os.path.join(results_path, "global_results.json"))
        merge_jsonl_files(matched_pairs_paths, os.path.join(results_path, "global_matched_pairs.jsonl"))

        # Merge the matched pairs of all models (those already evaluated) into one file, tagged by model
        export_all_models_matched_pairs(results_root, window)

    print(datetime.now().strftime("%H:%M:%S"))
