import cv2
import os
import json
import concurrent.futures
import multiprocessing as mp_proc
import csv
import statistics
import gc
from collections import defaultdict
from typing import List
from utils.evaluation_utils import *
from datetime import datetime



# ── Configuration ─────────────────────────────────────────────────────────────
BASE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')

N4J_URI = 'bolt://localhost:7687'
N4J_USER = 'neo4j'
N4J_PWD = '12345678'
N4J_DB = 'test'


# Worker 
def process_video(task: dict) -> tuple[str, bool, str | None]:
    """
    Runs the full pipeline for a single video
    """
    import mediapipe as mp
    from mediapipe.tasks.python import vision
    from core.analyzer import GeometricAnalyzer
    from core.preprocessing import LandmarkSmoother
    from core.graph import Neo4jCoach
    from core.reasoner import CorrectionSystem
    from video_inference import run_inference

    input_file      = task['input_file']
    exercise        = task['exercise']
    output_dir      = task['output_dir']
    _model_path     = task['model_path']
    n4j_uri         = task['n4j_uri']
    n4j_user        = task['n4j_user']
    n4j_pwd         = task['n4j_pwd']
    n4j_db          = task['n4j_db']
    model_variant   = task['model_variant']
    profiling       = task['profiling']
    profiling_run   = task.get('profiling_run')

    try:
        analyzer = GeometricAnalyzer()
        coach = Neo4jCoach(n4j_uri, n4j_user, n4j_pwd, n4j_db)
        correction_sys = CorrectionSystem(display_duration=5.0)
        world_smoother = LandmarkSmoother(min_cutoff=0.1, beta=20)
        image_smoother = LandmarkSmoother(min_cutoff=0.1, beta=20)

        BaseOptions = mp.tasks.BaseOptions
        PoseLandmarkerOptions = mp.tasks.vision.PoseLandmarkerOptions
        VisionRunningMode = mp.tasks.vision.RunningMode

        options = PoseLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=_model_path),
            running_mode=VisionRunningMode.VIDEO,
            num_poses=1
        )

        enable_out_video = False #####

        print(f"[Worker {os.getpid()}] Processing: {os.path.basename(input_file)}")
        with vision.PoseLandmarker.create_from_options(options) as landmarker:
            run_inference(
                input_file, exercise, output_dir,
                landmarker, analyzer, coach, correction_sys,
                world_smoother, image_smoother, enable_out_video, model_variant, profiling,
                profiling_run=profiling_run
            )

        return (input_file, True, None)

    except Exception as e:
        return (input_file, False, str(e))

# Orchestrator
def start_parallel_inference(exercises: List[str], max_workers: int = 4, model_variant: str = 'heavy', profiling: bool = False, profiling_run: int | None = None):
    """
    Builds the task list, fans out to a process pool, collects results
    """
    model_path = os.path.join(BASE_DIR, 'model', f"pose_landmarker_{model_variant}.task")
    tasks = []
    for exercise in exercises:
        folder = os.path.join(
            BASE_DIR, 'data', 'QEVD', 'downloads',
            'QEVD-FIT-COACH-Benchmark', 'processed', exercise
        )
        output_folder = os.path.join(folder, f'predictions_{model_variant}')
        os.makedirs(output_folder, exist_ok=True)

        for f in os.listdir(folder):
            if not f.endswith('.mp4'):
                continue

            tasks.append({
                'input_file':       os.path.join(folder, f),
                'exercise':         exercise,
                'output_dir':       output_folder,
                'model_path':       model_path,
                'n4j_uri':          N4J_URI,
                'n4j_user':         N4J_USER,
                'n4j_pwd':          N4J_PWD,
                'n4j_db':           N4J_DB,
                'model_variant':    model_variant,
                'profiling':        profiling,
                'profiling_run':    profiling_run,
            })

    print(f"Queued {len(tasks)} videos | workers={max_workers if max_workers else os.cpu_count()} | model_variant={model_variant}")
    if profiling:
        print('Profiling activated.')

    ctx = mp_proc.get_context('spawn')
    with concurrent.futures.ProcessPoolExecutor(max_workers=max_workers, mp_context=ctx) as pool:
        futures = {pool.submit(process_video, t): t for t in tasks}
        for future in concurrent.futures.as_completed(futures):
            path, success, err = future.result()
            label = os.path.basename(path)
            if success:
                print(f"✓ {label}")
            else:
                print(f"✗ {label}: {err}")
    
    # Aggregate profiling across all videos
    if profiling:

        suffix = str(profiling_run) if profiling_run is not None else ""
        profiling_dir = os.path.join(BASE_DIR, "profiling", "laptop", f"profiling_{model_variant}{suffix}")
        os.makedirs(profiling_dir, exist_ok=True)

        aggregate_metrics = defaultdict(list)

        for file in os.listdir(profiling_dir):
            if not file.endswith('_profiling_summary.csv'):
                continue
            if file == 'aggregate_profiling_summary.csv':
                continue

            csv_path = os.path.join(profiling_dir, file)

            with open(csv_path, newline='', encoding='utf-8') as f:
                reader = csv.DictReader(f)

                for row in reader:
                    metric = row['metric']

                    try:
                        # aggregate using per-video mean values
                        value = float(row['mean'])
                        aggregate_metrics[metric].append(value)
                    except (ValueError, KeyError):
                        continue

        aggregate_path = os.path.join(
            profiling_dir,
            'aggregate_profiling_summary.csv'
        )

        with open(aggregate_path, 'w', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            writer.writerow([
                'metric',
                'mean',
                'median',
                'std'
            ])

            for metric, values in sorted(aggregate_metrics.items()):
                writer.writerow([
                    metric,
                    f"{statistics.mean(values):.3f}",
                    f"{statistics.median(values):.3f}",
                    f"{statistics.stdev(values) if len(values) > 1 else 0.0:.3f}"
                ])

        print(f"\nAggregate profiling saved to {aggregate_path}")


if __name__ == "__main__":

    exercises = ['ajrope', 'bsquat', 'hknees', 'sgators', 'gmornings', 'ttouchers', 'squat']
    model_variant = 'heavy'
    profiling = False
    skip_inference = True  # evaluate existing predictions_{model_variant}/ without running inference
    reps = 3  # number of independent profiling repetitions (profiling_{model_variant}1, 2, 3, ...)

    # Inference
    print("Starting at ", datetime.now().strftime("%H:%M:%S"))    
    if skip_inference:
        print(f"Skipping inference, evaluating existing predictions_{model_variant}/ SRTs.")
    elif profiling:
        print(f"WARNING: when profiling=True no SRTs will be produced, evaluation will score stale predictions_{model_variant}/ SRTs, not this run's output.")
        for rep in range(1, reps + 1):
            print(f"\n=== Profiling repetition {rep}/{reps} ===")
            start_parallel_inference(
                exercises, max_workers=1, model_variant=model_variant,
                profiling=True, profiling_run=rep
            ) # for profiling
            gc.collect()
    else:
        start_parallel_inference(exercises, max_workers=None, model_variant=model_variant) # blocking, spawns a process pool

    # Evaluation (sequential), repeated for every matching window
    results_root = os.path.join(BASE_DIR, 'results')
    metrics = ['rouge', 'meteor', 'bertscore']#, 'bleu']
    exercises = ['gmornings', 'ttouchers', 'squat', 'ajrope', 'bsquat', 'hknees', 'sgators']

    for window in WINDOWS:
        all_exercise_results = {}
        matched_pairs_paths = []
        results_path = window_results_dir(results_root, model_variant, window)

        for exercise in exercises:
            folder = os.path.join(BASE_DIR, 'data', 'QEVD', 'downloads', 'QEVD-FIT-COACH-Benchmark', 'processed', exercise)
            output_folder = os.path.join(folder, f'predictions_{model_variant}')

            print(f"{'='*50}")
            print(f"Starting evaluation for exercise: {exercise}")
            print(f"{'='*50}")
            print(f"Ground Truth Folder: {folder}")
            print(f"Predictions Folder: {output_folder}")
            print(f"Time Window: {window} seconds")
            print(f"Metrics: {', '.join(metrics)}\n")

            # Check if folders exist
            if not os.path.exists(folder):
                raise FileNotFoundError(f"Ground truth folder not found: {folder}")

            if not os.path.exists(output_folder):
                raise FileNotFoundError(f"Predictions folder not found: {output_folder}")

            # Batch compare all SRT files
            results = batch_compare_srt_files(
                ground_truth_folder=folder,
                prediction_folder=output_folder,
                window=window,
                metrics=metrics,
                file_pattern="*.srt"
            )

            matched_pairs_path = os.path.join(results_path, f"{exercise}_matched_pairs.jsonl")
            export_matched_pairs_to_jsonl(folder, output_folder, matched_pairs_path, window)
            matched_pairs_paths.append(matched_pairs_path)

            report = generate_comparison_report(results, exercise, False)
            print(report)

            # Aggregate per-exercise across all clips (pooled)
            results['exercise_average'] = {
                'similarity_average': aggregate_similarity_metrics(list(results['clips'].values())),
                'detection_average': aggregate_detection_metrics(results['clips'])
            }

            # Save results to JSON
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