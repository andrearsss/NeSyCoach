## System Overview

Real-time fitness coaching framework that combines MediaPipe pose estimation with a knowledge graph to deliver live corrective feedback on exercise form. Supports seven exercises: squats, good mornings, toe touchers, air jump rope, boxer squats, high knees, gators. Parallel implementations exist for desktop (Python) and mobile (Android/Kotlin).


## Directory Structure

```
coaching-kg/
├── data/
│   ├── README.md                   # Links to the QEVD paper and dataset
│   └── QEVD/downloads/QEVD-FIT-COACH-Benchmark/
│       ├── convert_to_srt.py       # Converts feedbacks_long_range.json into per-video ground-truth SRTs
│       ├── video_subtitles/        # Ground-truth SRTs of the original videos ({ID}.srt)
│       └── processed/              # Exercise subclips: video (.mp4) + ground truth (.srt) + predictions
│           ├── ajrope/
│           │   ├── {ID}-ajrope.mp4
│           │   ├── {ID}-ajrope.srt
│           │   └── predictions_{lite,full,heavy}/   # Predicted SRTs per pose landmarker variant
│           ├── bsquat/
│           ├── gmornings/
│           ├── hknees/
│           ├── sgators/
│           ├── squat/
│           └── ttouchers/
│
├── model/                          # MediaPipe pose landmarker model files
│   ├── pose_landmarker_lite.task
│   ├── pose_landmarker_full.task
│   └── pose_landmarker_heavy.task
│
├── neo4j/
│   ├── README.md                   # Graph schema, node/relationship properties, features per exercise
│   └── initialization/
│       ├── initialize.cypher       # Creates all KG nodes and relationships
│       └── neo4j_query_saved_cypher.csv  # Neo4j saved queries (initialization + inspection/inference)
│
├── src/
│   ├── core/                       # Core inference pipeline modules
│   │   ├── analyzer.py             # GeometricAnalyzer: computes 14 pose features
│   │   ├── preprocessing.py        # LandmarkSmoother with OneEuroFilter
│   │   ├── graph.py                # Neo4jCoach: queries the KG via APOC
│   │   └── reasoner.py             # CorrectionSystem: throttles/deduplicates feedback
│   ├── utils/
│   │   ├── draw_utils.py           # Overlay rendering helpers
│   │   ├── subtitle.py             # Subtitle dataclass used for SRT parsing and GT/prediction matching
│   │   └── evaluation_utils.py     # Evaluation metrics
│   ├── example_data/               # Sample videos for quick testing (outputs go to predictions/)
│   ├── video_inference.py          # Main entrypoint: runs inference on a video file
│   ├── webcam_inference.py         # Live inference from webcam (used for prototyping only)
│   ├── evaluation.py               # Batch inference + evaluation over the full benchmark dataset
│   ├── evaluation_streamvlm.py     # Evaluates the StreamVLM baseline outputs with the same protocol
│   ├── llm_acc.py                  # Aggregates the LLM-judge scores
│   ├── profiling_plotting.py       # Generates latency/memory performance figures
│   └── results_plotting.py         # Generates accuracy/sensitivity figures
│
├── mobile/                         # Android/Kotlin mirror of the desktop pipeline
│   ├── app/                        # Android application module
│   ├── pipeline-core/              # Kotlin port of the inference pipeline
│   └── graph-runtime/              # On-device KG reasoning
│
├── profiling/                      # Raw profiling CSVs collected from runs (lite/full/heavy × 3 runs)
│   ├── laptop/                     # Per-variant laptop runs 
│   └── mobile/                     # Per-variant mobile runs
│
├── results/                        # Evaluation outputs per model and matching window
│   ├── results_{lite,full,heavy,streamvlm}/
│   │   ├── window_3s/              # {exercise}_results.json, global_results.json, matched pairs JSONL
│   │   ├── window_6s/              # default matching window
│   │   └── window_9s/
│   ├── all_models_matched_pairs_{3s,6s,9s}.jsonl           # matched pairs of all models, scored by the LLM judge
│   ├── streamvlm_responses_srt_clips_seed42_per_clip.json  # StreamVLM baseline outputs
│   ├── llm_acc_output_sensitivity.csv                      # LLM-judge scores (1-5) per matched pair
│   └── llm_acc_results_sensitivity.json                    # per-model LLM accuracy
│
├── plots/                          # Generated figures
│   ├── profiling_plots/            # Latency and memory figures (desktop)
│   ├── profiling_mobile_plots/     # Latency and memory figures (mobile)
│   └── results_plots/              # Accuracy and sensitivity figures
│
└── environment.yml                 # Conda environment definition
```

## Prerequisites

```bash
conda env create -f environment.yml
conda activate mediapipe
```

Dependencies: Python 3.12.12, MediaPipe 0.10.21, OpenCV 4.11.0.86, PyTorch 2.10.0 and Transformers 5.1.0 (BERTScore).

**Neo4j** must be running locally with the APOC plugin before any inference:
- URI: `bolt://localhost:7687` · User: `neo4j` · Password: `12345678` · Database: `test`
- Initialize the graph: use `neo4j/initialization/initialize.cypher` (see `neo4j/README.md`)

Neo4j is not needed to re-evaluate the included predictions (`evaluation.py` with `skip_inference=True`), to run `evaluation_streamvlm.py` and `llm_acc.py`, or to generate the plots.

## Dataset

The repository includes the processed QEVD-FIT-COACH benchmark used for evaluation, under `data/QEVD/downloads/QEVD-FIT-COACH-Benchmark/`. The original videos and their ground truth were manually segmented into single-exercise subclips. Links to the QEVD paper and the full dataset are in `data/README.md`.

- `processed/{exercise}/` holds each subclip `{ID}-{exercise}.mp4` next to its ground-truth `{ID}-{exercise}.srt`. `evaluation.py` reads from here.
- `processed/{exercise}/predictions_{lite,full,heavy}/` holds the SRTs predicted by each NeSyCoach variant. `evaluation.py` writes its predictions here. With `skip_inference=True` it re-scores the existing ones instead.
- `video_subtitles/` holds the ground-truth SRTs of the original, unsegmented videos (one per video ID). `convert_to_srt.py` generates them from the benchmark's `feedbacks_long_range.json` (not included).

## Running

Scripts are run from the repo root. Behavior flags (e.g. `model_variant`, `skip_inference`, `profiling`, `enable_out_video`, `debug_csv`) are set in the `if __name__ == "__main__":` block of each file.

```bash
# Single video inference (outputs SRT to predictions/ next to input)
python src/video_inference.py

# Live webcam inference
python src/webcam_inference.py

# Batch inference + evaluation over the benchmark dataset
python src/evaluation.py

# Evaluate the StreamVLM baseline outputs
python src/evaluation_streamvlm.py

# Aggregate the LLM-judge scores into per-model LLM accuracy
python src/llm_acc.py

# Generate performance and accuracy plots
python src/profiling_plotting.py
python src/results_plotting.py
```

Both evaluation scripts repeat the evaluation for matching windows of 3, 6 and 9 s (6 s is the default) and write to `results/results_{model}/window_{W}s/`.

Input videos should follow the naming convention `{ID}-{exercise}.{ext}` (e.g. `0009-squat.mp4`). Sample videos are in `src/example_data/`.
