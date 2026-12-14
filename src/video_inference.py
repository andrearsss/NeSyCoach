import mediapipe as mp
from mediapipe.tasks.python import vision
import cv2
import csv
import os
import csv
import time
import statistics
import psutil
import gc

from utils.draw_utils import *
from core.analyzer import GeometricAnalyzer
from core.preprocessing import LandmarkSmoother
from core.graph import Neo4jCoach
from core.reasoner import CorrectionSystem


# Parity-debug CSV column order, must match the mobile dump
DEBUG_LANDMARKS = [
    ("lshoulder", 11), ("rshoulder", 12),
    ("lhip", 23), ("rhip", 24),
    ("lknee", 25), ("rknee", 26),
    ("lankle", 27), ("rankle", 28),
]
DEBUG_CSV_HEADER = (
    ["frame_index", "timestamp_ms"]
    + [f"sm_{name}_w{coord}" for name, _ in DEBUG_LANDMARKS for coord in ("x", "y", "z")]
    + ["sm_lhip_n_y", "sm_lknee_n_y"]
    + ["knee_angle", "hip_angle", "trunk_f_lean",
       "knee_distance", "ankle_distance", "wrist_feet_distance", "elbow_head_offset",
       "knee_velocity", "hip_velocity"]
    + ["wrist_body_distance", "hip_knee_vertical", "wrist_hip_vertical",
       "elbow_angle", "wrist_head_distance"]
    + ["phase", "correction"]
)


def _fmt(value):
    return "" if value is None else f"{value:.6f}"

# Configuration
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
model_path = os.path.join(BASE_DIR, '..', 'model', 'pose_landmarker_heavy.task')

N4J_URI  = 'bolt://localhost:7687'
N4J_USER = 'neo4j'
N4J_PWD  = '12345678'
N4J_DB   = 'test'

# Profiling constants
WARMUP_FRAMES      = 30
PROFILE_MAX_FRAMES = 500

STAGE_NAMES = [
    "capture", "preprocessing", "pose_inference",
    "smoothing", "geometric_analysis", "graph_query",
    "correction_logic", "end_to_end",
]

# Profiling utilities

def _percentile(sorted_data: list, pct: float) -> float:
    if not sorted_data:
        return 0.0
    k  = (len(sorted_data) - 1) * pct / 100
    lo = int(k)
    hi = min(lo + 1, len(sorted_data) - 1)
    return sorted_data[lo] + (sorted_data[hi] - sorted_data[lo]) * (k - lo)


def _stage_stats(seconds_list: list) -> tuple:
    """(mean_ms, median_ms, std_ms, p95_ms, p99_ms) from a list of second values."""
    if not seconds_list:
        return 0.0, 0.0, 0.0, 0.0, 0.0
    ms = sorted(v * 1000 for v in seconds_list)
    return (
        statistics.mean(ms),
        statistics.median(ms),
        statistics.stdev(ms) if len(ms) > 1 else 0.0,
        _percentile(ms, 95),
        _percentile(ms, 99),
    )


def _save_profiling_csvs(
    output_dir: str, filename: str, per_frame_rows: list, summary: dict
) -> tuple:
    """
    Write two CSV files.

      {filename}_profiling_frames.csv  – one row per measured frame, loadable with
                                         pd.read_csv() directly.
      {filename}_profiling_summary.csv – aggregated stats, same requirement.

    Returns (frames_path, summary_path).
    """
    # per-frame CSV
    frames_path   = os.path.join(output_dir, f"{filename}_profiling_frames.csv")
    frame_header  = ["frame"] + [f"{s}_ms" for s in STAGE_NAMES] + ["peak_rss_mb"]
    with open(frames_path, 'w', newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        w.writerow(frame_header)
        w.writerows(per_frame_rows)

    # summary CSV
    summary_path = os.path.join(output_dir, f"{filename}_profiling_summary.csv")
    with open(summary_path, 'w', newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        w.writerow(["metric", "mean", "median", "std", "p95", "p99"])
        for stage in STAGE_NAMES:
            mean, median, std, p95, p99 = summary["latency"][stage]
            w.writerow([f"latency_{stage}_ms",
                        f"{mean:.3f}", f"{median:.3f}", f"{std:.3f}", f"{p95:.3f}", f"{p99:.3f}"])

        w.writerow(["throughput_fps",
                    f"{summary['throughput_fps']:.2f}", "", "", "", ""])
        w.writerow(["memory_baseline_mb",
                    f"{summary['mem_baseline_mb']:.1f}", "", "", "", ""])
        w.writerow(["memory_peak_mb",
                    f"{summary['mem_peak_mb']:.1f}", "", "", "", ""])
        w.writerow(["memory_delta_mb",
                    f"{summary['mem_delta_mb']:.1f}", "", "", "", ""])
        w.writerow(["memory_mean_frame_peak_mb",
                    f"{summary['mem_mean_mb']:.1f}", "", "", "", ""])

    return frames_path, summary_path


def _print_profiling_report(summary: dict) -> None:
    col_w = 22
    sep   = "=" * 64
    print(f"\n{sep}")
    print("  PROFILING REPORT")
    print(sep)
    print(f"  Frames measured   : {summary['frames_measured']}")
    print(f"  Throughput FPS    : {summary['throughput_fps']:.2f}")
    print()
    print(f"  {'Stage':<{col_w}} {'mean':>8} {'median':>8} {'std':>8} {'p95':>8} {'p99':>8}")
    print(f"  {'':{col_w}} {'(ms)':>8} {'(ms)':>8} {'(ms)':>8} {'(ms)':>8} {'(ms)':>8}")
    print("  " + "-" * (col_w + 44))
    for stage in STAGE_NAMES:
        mean, median, std, p95, p99 = summary["latency"][stage]
        print(f"  {stage.replace('_', ' '):<{col_w}} "
              f"{mean:>8.2f} {median:>8.2f} {std:>8.2f} {p95:>8.2f} {p99:>8.2f}")
    print()
    print("  Memory (RSS, MB)")
    print(f"    Baseline : {summary['mem_baseline_mb']:.1f}")
    print(f"    Peak     : {summary['mem_peak_mb']:.1f}")
    print(f"    Delta    : {summary['mem_delta_mb']:.1f}")
    print(f"    Mean     : {summary['mem_mean_mb']:.1f}")
    print(f"{sep}\n")


# ── Profiling loop ────────────────────────────────────────────────────────────

def _profiling_loop(
    cap, fps, filename, output_dir, exercise,
    landmarker, analyzer, coach, correction_sys,
    world_smoother, image_smoother, model_variant,
    profiling_run=None
) -> dict:
    """
    Self-contained profiling loop. No SRT output, no video output, no
    if-profiling guards in the hot path.

    Design notes
    ────────────
    end_to_end  Measured as actual wall time (t_frame_end − t_frame_start),
                not as sum of stage times, so Python inter-stage overhead is
                captured. The difference between end_to_end and Σ(stages) is
                framework overhead.

    Memory      RSS is sampled after every stage boundary; the frame's peak
                is max() across all boundary samples.

    Throughput  frames_measured / (last_frame_end − first_frame_start).
                
    Skipped     Frames where detection yields no pose are not recorded in
    frames      stats
    """
    proc            = psutil.Process()
    mem_baseline_mb = proc.memory_info().rss / 1024 ** 2

    t_accum         = {s: [] for s in STAGE_NAMES}
    mem_frame_peaks = []
    per_frame_rows  = []

    frame_index     = 0
    frames_measured = 0
    loop_wall_start = None
    loop_wall_end   = None   # updated at the end of every measured frame

    while cap.isOpened():
        if frames_measured >= PROFILE_MAX_FRAMES:
            break

        in_warmup     = frame_index < WARMUP_FRAMES
        t_frame_start = time.perf_counter()

        # capture 
        t0        = time.perf_counter()
        ret, frame = cap.read()
        t_capture  = time.perf_counter() - t0
        rss0       = proc.memory_info().rss / 1024 ** 2

        frame_index += 1   # using (frame_index - 1) for timestamp

        if not ret:
            break

        # preprocessing
        t0           = time.perf_counter()
        rgb_frame    = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image     = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
        timestamp_ms = int(((frame_index - 1) / fps) * 1000)
        t_preproc    = time.perf_counter() - t0
        rss1         = proc.memory_info().rss / 1024 ** 2

        # pose inference
        t0               = time.perf_counter()
        detection_result = landmarker.detect_for_video(mp_image, timestamp_ms)
        t_inference      = time.perf_counter() - t0
        rss2             = proc.memory_info().rss / 1024 ** 2

        # frames with no detected person are not recorded in stats
        if not detection_result:
            continue
        world_poses = detection_result.pose_world_landmarks
        image_poses = detection_result.pose_landmarks
        if not world_poses or not image_poses:
            continue

        world_landmarks = world_poses[0]
        image_landmarks = image_poses[0]

        # smoothing
        t0              = time.perf_counter()
        world_landmarks = world_smoother.smooth_landmarks(world_landmarks, timestamp_ms / 1000.0)
        image_landmarks = image_smoother.smooth_landmarks(image_landmarks, timestamp_ms / 1000.0)
        t_smooth        = time.perf_counter() - t0
        rss3            = proc.memory_info().rss / 1024 ** 2

        detection_result.pose_world_landmarks = [world_landmarks]
        detection_result.pose_landmarks       = [image_landmarks]

        # geometric analysis
        t0         = time.perf_counter()
        features   = analyzer.analyze(detection_result, timestamp_ms)
        t_analysis = time.perf_counter() - t0
        rss4       = proc.memory_info().rss / 1024 ** 2

        features['exercise'] = exercise

        # graph query 
        t_graph      = 0.0
        t_correction = 0.0
        rss5 = rss6  = rss4
        try:
            t0           = time.perf_counter()
            graph_result = coach.evaluate_pose(features)
            t_graph      = time.perf_counter() - t0
            rss5         = proc.memory_info().rss / 1024 ** 2

            # correction logic
            t0           = time.perf_counter()
            correction_sys.update(graph_result, timestamp_ms)
            t_correction = time.perf_counter() - t0
            rss6         = proc.memory_info().rss / 1024 ** 2

        except Exception as e:
            print(f"Error: {e}")

        # end_to_end wall time
        t_frame_end = time.perf_counter()
        t_e2e       = t_frame_end - t_frame_start

        if in_warmup:
            continue

        # record
        if frames_measured == 0:
            loop_wall_start = t_frame_start

        loop_wall_end = t_frame_end

        # Peak RSS across all stages
        frame_peak_rss = max(rss0, rss1, rss2, rss3, rss4, rss5, rss6)

        t_accum["capture"].append(t_capture)
        t_accum["preprocessing"].append(t_preproc)
        t_accum["pose_inference"].append(t_inference)
        t_accum["smoothing"].append(t_smooth)
        t_accum["geometric_analysis"].append(t_analysis)
        t_accum["graph_query"].append(t_graph)
        t_accum["correction_logic"].append(t_correction)
        t_accum["end_to_end"].append(t_e2e)

        mem_frame_peaks.append(frame_peak_rss)

        per_frame_rows.append([
            frames_measured,
            f"{t_capture    * 1000:.3f}",
            f"{t_preproc    * 1000:.3f}",
            f"{t_inference  * 1000:.3f}",
            f"{t_smooth     * 1000:.3f}",
            f"{t_analysis   * 1000:.3f}",
            f"{t_graph      * 1000:.3f}",
            f"{t_correction * 1000:.3f}",
            f"{t_e2e        * 1000:.3f}",
            f"{frame_peak_rss:.1f}",
        ])

        frames_measured += 1

    # summary
    if loop_wall_start is not None and loop_wall_end is not None:
        elapsed    = loop_wall_end - loop_wall_start
        throughput = frames_measured / elapsed if elapsed > 0 else 0.0
    else:
        throughput = 0.0   # no frames were successfully measured

    summary = {
        "frames_measured" : frames_measured,
        "throughput_fps"  : throughput,
        "latency"         : {s: _stage_stats(t_accum[s]) for s in STAGE_NAMES},
        "mem_baseline_mb" : mem_baseline_mb,
        "mem_peak_mb"     : max(mem_frame_peaks, default=mem_baseline_mb),
        "mem_delta_mb"    : max(mem_frame_peaks, default=mem_baseline_mb) - mem_baseline_mb,
        "mem_mean_mb"     : statistics.mean(mem_frame_peaks) if mem_frame_peaks
                            else mem_baseline_mb,
    }

    suffix = str(profiling_run) if profiling_run is not None else ""
    profiling_dir = os.path.join(BASE_DIR, "..", "profiling", "laptop", f"profiling_{model_variant}{suffix}")
    os.makedirs(profiling_dir, exist_ok=True)

    frames_path, summary_path = _save_profiling_csvs(
        profiling_dir, filename, per_frame_rows, summary
    )
    _print_profiling_report(summary)
    print(f"Profiling CSVs saved to:\n  {frames_path}\n  {summary_path}")

    return summary


# Main inference function 

def run_inference(
    input_file, exercise, output_dir,
    landmarker, analyzer, coach, correction_sys,
    world_smoother, image_smoother,
    enable_out_video=False,
    model_variant = 'heavy',
    profiling=False,
    debug_csv=False,
    profiling_run=None
):
    """
    Run pose-estimation inference on *input_file*.

    profiling=True  → delegates to _profiling_loop(); enable_out_video is
                       ignored; returns a summary dict.
    profiling=False → normal SRT + optional annotated video; returns None.
    """
    filename = os.path.basename(input_file).split('.')[0]

    cap = cv2.VideoCapture(input_file)
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video file: {input_file}")

    fps = cap.get(cv2.CAP_PROP_FPS)

    # ── profiling path ────────────────────────────────────────────────────
    # NOTE: profiling=True never writes an SRT (see _profiling_loop).
    if profiling:
        gc.collect()
        gc.disable()
        try:
            return _profiling_loop(
                cap, fps, filename, output_dir, exercise,
                landmarker, analyzer, coach, correction_sys,
                world_smoother, image_smoother, model_variant,
                profiling_run
            )
        finally:
            gc.enable()
            cap.release()

    # ── normal path ───────────────────────────────────────────────────────

    def format_srt_time(ms):
        hours        = int(ms // 3600000)
        minutes      = int((ms % 3600000) // 60000)
        seconds      = int((ms % 60000) // 1000)
        milliseconds = int(ms % 1000)
        return f"{hours:02d}:{minutes:02d}:{seconds:02d},{milliseconds:03d}"

    def save_subtitle(index, start_ms, end_ms, text):
        return f"{index}\n{format_srt_time(start_ms)} --> {format_srt_time(end_ms)}\n{text}\n\n"

    subtitle_index        = 1
    current_correction    = ""
    correction_start_time = None
    subtitles             = []
    frame_index           = 0

    if enable_out_video:
        print(f'Enabled output video for {filename}')
        width  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        output_video_path = os.path.join(output_dir, f"{filename}.mp4")
        out = cv2.VideoWriter(output_video_path, fourcc, fps, (width, height))

    debug_csv_file = None
    debug_csv_writer = None
    if debug_csv:
        debug_csv_path = os.path.join(output_dir, f"{filename}.debug.csv")
        debug_csv_file = open(debug_csv_path, 'w', newline='', encoding='utf-8')
        debug_csv_writer = csv.writer(debug_csv_file)
        debug_csv_writer.writerow(DEBUG_CSV_HEADER)
        print(f'Enabled debug CSV for {filename}: {debug_csv_path}')

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        rgb_frame        = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image         = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
        timestamp_ms     = int((frame_index / fps) * 1000)
        detection_result = landmarker.detect_for_video(mp_image, timestamp_ms)

        if not detection_result:
            frame_index += 1
            continue

        world_poses = detection_result.pose_world_landmarks
        image_poses = detection_result.pose_landmarks

        if not world_poses or not image_poses:
            frame_index += 1
            continue

        world_landmarks = world_poses[0]
        image_landmarks = image_poses[0]

        world_landmarks = world_smoother.smooth_landmarks(world_landmarks, timestamp_ms / 1000.0)      # comment out to ablate smoothing filters
        image_landmarks = image_smoother.smooth_landmarks(image_landmarks, timestamp_ms / 1000.0)      # comment out to ablate smoothing filters

        detection_result.pose_world_landmarks = [world_landmarks]
        detection_result.pose_landmarks       = [image_landmarks]

        features             = analyzer.analyze(detection_result, timestamp_ms)
        correction_text      = ""
        features['exercise'] = exercise
        graph_result = None
        try:
            graph_result    = coach.evaluate_pose(features)
            correction_text = correction_sys.update(graph_result, timestamp_ms)

            if correction_text != current_correction:
                if current_correction != "" and correction_start_time is not None:
                    subtitles.append(save_subtitle(
                        subtitle_index, correction_start_time, timestamp_ms, current_correction
                    ))
                    subtitle_index += 1
                if correction_text != "":
                    correction_start_time = timestamp_ms
                    current_correction    = correction_text
                else:
                    current_correction    = ""
                    correction_start_time = None

        except Exception as e:
            print(f"Error: {e}")

        if debug_csv_writer is not None:
            phase = (graph_result or {}).get('current_status') or ''
            row = [frame_index, timestamp_ms]
            for _, idx in DEBUG_LANDMARKS:
                lm = world_landmarks[idx]
                row += [f"{lm.x:.6f}", f"{lm.y:.6f}", f"{lm.z:.6f}"]
            row += [f"{image_landmarks[23].y:.6f}", f"{image_landmarks[25].y:.6f}"]
            row += [
                _fmt(features.get('knee_angle')),
                _fmt(features.get('hip_angle')),
                _fmt(features.get('trunk_f_lean')),
                _fmt(features.get('knee_distance')),
                _fmt(features.get('ankle_distance')),
                _fmt(features.get('wrist_feet_distance')),
                _fmt(features.get('elbow_head_offset')),
                _fmt(features.get('knee_velocity')),
                _fmt(features.get('hip_velocity')),
                _fmt(features.get('wrist_body_distance')),
                _fmt(features.get('hip_knee_vertical')),
                _fmt(features.get('wrist_hip_vertical')),
                _fmt(features.get('elbow_angle')),
                _fmt(features.get('wrist_head_distance')),
                phase,
                correction_text,
            ]
            debug_csv_writer.writerow(row)

        if enable_out_video:
            frame     = draw_landmarks_on_image(rgb_frame, image_landmarks)
            frame     = draw_correction_overlay(frame, correction_text)
            frame     = draw_stats_overlay(frame, features)
            frame_bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
            out.write(frame_bgr)

        frame_index += 1
        if frame_index % int(fps) == 0:
            print(f"[{filename}] Processed {frame_index // fps}s")

    if current_correction != "" and correction_start_time is not None:
        final_timestamp_ms = int((frame_index / fps) * 1000)
        subtitles.append(save_subtitle(
            subtitle_index, correction_start_time, final_timestamp_ms, current_correction
        ))

    output_srt_path = os.path.join(output_dir, f"{filename}.srt")
    with open(output_srt_path, 'w', encoding='utf-8') as f:
        f.writelines(subtitles)
    print(f"SRT saved to {output_srt_path}")

    if enable_out_video:
        out.release()
        print(f"Video saved to {output_video_path}")

    if debug_csv_file is not None:
        debug_csv_file.close()

    cap.release()


if __name__ == "__main__":
    profiling = False           # enable performance profiling
    enable_out_video = True    # enable generation of video with predictions as subitles
    debug_csv = True           # enable generation CSV with frame-level features for debug
    try:
        analyzer = GeometricAnalyzer()
        coach = Neo4jCoach(N4J_URI, N4J_USER, N4J_PWD, N4J_DB)
        correction_sys = CorrectionSystem(display_duration=5.0)
        world_smoother = LandmarkSmoother(min_cutoff=0.1, beta=20)
        image_smoother = LandmarkSmoother(min_cutoff=0.1, beta=20)

        BaseOptions           = mp.tasks.BaseOptions
        PoseLandmarkerOptions = mp.tasks.vision.PoseLandmarkerOptions
        VisionRunningMode     = mp.tasks.vision.RunningMode

        options = PoseLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=model_path),
            running_mode=VisionRunningMode.VIDEO,
            num_poses=1,
        )

        # expected format: X-exercise.Y (e.g 0009-squat.mp4)
        input_video_path = os.path.join(BASE_DIR, 'example_data', '0030-bsquat.mp4')
        exercise = os.path.basename(input_video_path).split("-", 1)[1].rsplit(".", 1)[0] 

        with vision.PoseLandmarker.create_from_options(options) as landmarker:
            print(f"Processing: {os.path.basename(input_video_path)}")
            if profiling:
                print("profiling=True: no SRT will be written.")
            base_path = os.path.dirname(input_video_path)
            output_dir = os.path.join(base_path, "predictions")
            os.makedirs(output_dir, exist_ok=True)

            run_inference(
                input_video_path, exercise, output_dir,
                landmarker, analyzer, coach, correction_sys,
                world_smoother, image_smoother,
                enable_out_video=enable_out_video,
                profiling=profiling,
                debug_csv=debug_csv
            )

    except Exception as e:
        print(f'main: {e}')
