import os
import re
import json
from typing import List, Dict, Tuple, Optional
import numpy as np
import contextlib, io

import jsonlines
from bert_score import BERTScorer
from rouge_score import rouge_scorer
from nltk.translate.meteor_score import meteor_score
from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
from nltk.tokenize import word_tokenize
import nltk
from utils.subtitle import Subtitle, DEFAULT_WINDOW

_rouge_scorer = None
_bert_scorer = None

# ==================== Resources Loading ====================

def get_bert_scorer():
    global _bert_scorer
    if _bert_scorer is None:
        import torch
        # Same setup as HF `evaluate` bertscore with lang="en":
        # roberta-large, layer 17, no idf, no baseline rescaling
        _bert_scorer = BERTScorer(
            lang="en",
            device="cuda" if torch.cuda.is_available() else "cpu"
        )
        # bert_score passes add_prefix_space=True to tokenizer.encode() for RoBERTa, but with
        # transformers>=5 that per-call flag is ignored, so the first word loses its leading-space
        # marker ('D','eeper' instead of 'ĠDeeper') and scores drift from transformers 4.x
        # (the version FitCoach used). Setting it at init restores the 4.x tokenization.
        from transformers import AutoTokenizer
        _bert_scorer._tokenizer = AutoTokenizer.from_pretrained(
            _bert_scorer.model_type, add_prefix_space=True
        )
    return _bert_scorer

def get_rouge_scorer():
    global _rouge_scorer
    if _rouge_scorer is None:
        # HF `evaluate` rouge default: no stemming
        _rouge_scorer = rouge_scorer.RougeScorer(['rougeL'], use_stemmer=False)
    return _rouge_scorer

def get_nltk_resources():
    for resource, path in [('punkt_tab', 'tokenizers/punkt_tab'), ('wordnet', 'corpora/wordnet')]:
        try:
            nltk.data.find(path)
        except LookupError:
            nltk.download(resource, quiet=True)

# ==================== Aggregation Functions ====================

def calculate_average_scores(all_scores: List[Dict]) -> Dict:
    """
    Calculate average scores across all subtitle pairs in a clip
    """
    if not all_scores:
        return {}
    
    averages = {}
    
    # Collect scores by metric
    for metric_name in ['bertscore', 'rouge', 'meteor', 'bleu']:
        metric_scores = [
            s['metrics'].get(metric_name)
            for s in all_scores
            if s['metrics'].get(metric_name) is not None
        ]
        
        if not metric_scores:
            continue
        
        if metric_name in ['bertscore', 'rouge']:
            # Return dicts with precision, recall, f1
            averages[metric_name] = {
                'precision': np.mean([s['precision'] for s in metric_scores]),
                'recall': np.mean([s['recall'] for s in metric_scores]),
                'f1': np.mean([s['f1'] for s in metric_scores])
            }
        elif metric_name == 'meteor':
            # METEOR returns a single score
            averages[metric_name] = np.mean(metric_scores)
        elif metric_name == 'bleu':
            # BLEU returns dict with bleu-1, bleu-2, etc.
            bleu_keys = metric_scores[0].keys()
            averages[metric_name] = {
                key: np.mean([s[key] for s in metric_scores])
                for key in bleu_keys
            }
    
    return averages

def _pooled_mean(values: List[float], eps: float = 1e-12) -> float:
    # Same as FitCoach's `self.mean`: 0 when there are no values
    return float(sum(values) / (len(values) + eps))

def aggregate_similarity_metrics(clip_results: List[Dict]) -> Dict:
    """
    Pooled (micro) average of the similarity scores of all matched pairs across the given clips,
    as in FitCoach's evaluator: every pair weighs the same, regardless of its clip.
    """
    all_scores = [s for clip in clip_results for s in clip['scores']]

    result = {}
    for metric in ['bertscore', 'rouge', 'meteor', 'bleu']:
        values = [s['metrics'][metric] for s in all_scores if s['metrics'].get(metric) is not None]
        if not values:
            continue
        if isinstance(values[0], dict):
            result[metric] = {key: _pooled_mean([v[key] for v in values]) for key in values[0].keys()}
        else:
            result[metric] = _pooled_mean(values)

    return result

def aggregate_detection_metrics(results: Dict[str, Dict]) -> Dict[str, float]:
    """
    Pooled (micro) temporal precision/recall/F1 across multiple clips, as in FitCoach's evaluator:
    matched and total counts are summed over all clips before computing the metrics.
    """
    matched_gt   = sum(r['matched_gt_count']     for r in results.values())
    matched_pred = sum(r['matched_pred_count']   for r in results.values())
    total_gt     = sum(r['total_gt_subtitles']   for r in results.values())
    total_pred   = sum(r['total_pred_subtitles'] for r in results.values())

    return {
        **calculate_detection_metrics(matched_gt, matched_pred, total_gt, total_pred),
        'total_matched_gt': matched_gt,
        'total_matched_pred': matched_pred,
        'total_gt': total_gt,
        'total_pred': total_pred,
        'num_clips': len(results)
    }

def aggregate_global_average(all_exercise_results: Dict[str, Dict]) -> Dict:
    """
    Compute the global similarity scores and detection metrics by pooling all clips of all exercises.
    """
    all_clips = {}
    for exercise, ex_results in all_exercise_results.items():
        for clip_name, clip in ex_results['clips'].items():
            all_clips[f"{exercise}/{clip_name}"] = clip

    print(f"Total number of exercises: {len(all_exercise_results)} | clips: {len(all_clips)}")
    return {
        'similarity_average': aggregate_similarity_metrics(list(all_clips.values())),
        'detection_average': aggregate_detection_metrics(all_clips),
    }


# ==================== Detection Metrics  ====================

def detect_false_negatives(ground_truth, predictions, window=DEFAULT_WINDOW):
    paired_gt = {id(gt) for gt, _ in find_overlapping_pairs(ground_truth, predictions, window)}
    return [gt for gt in ground_truth if id(gt) not in paired_gt]

def detect_false_positives(ground_truth, predictions, window=DEFAULT_WINDOW):
    # Reverse pass (predictions matched against ground truth), as FitCoach does for precision
    paired_pred = {id(pred) for pred, _ in find_overlapping_pairs(predictions, ground_truth, window)}
    return [pred for pred in predictions if id(pred) not in paired_pred]

def calculate_detection_metrics(
    num_matched_gt: int,
    num_matched_pred: int,
    num_gt: int,
    num_pred: int,
    eps: float = 1e-12
) -> Dict[str, float]:
    """
    Temporal precision, recall and F1, with the same formula as FitCoach's `_compute_temporal_fscore`:
        precision = matched_pred / num_pred   (predictions matched in the pred -> GT pass)
        recall    = matched_gt / num_gt       (GT matched in the GT -> pred pass)
    `eps` avoids divisions by zero (empty denominators give 0).
    """
    precision = num_matched_pred / (num_pred + eps)
    recall = num_matched_gt / (num_gt + eps)
    f1 = 2 * ((precision * recall) / (precision + recall + eps))

    return {
        'precision': precision,
        'recall': recall,
        'f1': f1
    }


# ==================== Similarity Metrics ====================

def compute_bertscore(reference: str, candidate: str) -> Dict[str, float]:

    scorer = get_bert_scorer()

    with contextlib.redirect_stderr(io.StringIO()), contextlib.redirect_stdout(io.StringIO()): # suppress verbose logging
        # BERTScore expects lists
        P, R, F1 = scorer.score([candidate], [reference], verbose=False)
    return {
        'precision': P.item(),
        'recall': R.item(),
        'f1': F1.item()
    }

def compute_rouge_l(reference: str, candidate: str) -> Dict[str, float]:
    scorer = get_rouge_scorer()
    scores = scorer.score(reference, candidate)
    return {
        'precision': scores['rougeL'].precision,
        'recall': scores['rougeL'].recall,
        'f1': scores['rougeL'].fmeasure
    }

def compute_meteor(reference: str, candidate: str) -> float:
    get_nltk_resources()

    # Tokenize
    reference_tokens = word_tokenize(reference.lower())
    candidate_tokens = word_tokenize(candidate.lower())
    
    # Calculate METEOR score
    score = meteor_score([reference_tokens], candidate_tokens)
    
    return score

def compute_bleu(reference: str,
                candidate: str,
                max_n: int = 4,
                smooth: bool = True) -> Dict[str, float]:
    # Tokenize
    reference_tokens = [word_tokenize(reference.lower())]
    candidate_tokens = word_tokenize(candidate.lower())
    
    # Set up smoothing function
    smoothing = SmoothingFunction().method1 if smooth else None
    
    # Calculate BLEU scores for different n-grams
    scores = {}
    for n in range(1, max_n + 1):
        weights = tuple([1.0/n] * n + [0.0] * (4 - n))
        score = sentence_bleu(
            reference_tokens,
            candidate_tokens,
            weights=weights,
            smoothing_function=smoothing
        )
        scores[f'bleu-{n}'] = score
    
    return scores


# ==================== Main Comparison Functions ====================

def compare_srt_files(
    ground_truth_path: str,
    prediction_path: str,
    window: float = DEFAULT_WINDOW,
    metrics: Optional[List[str]] = None
) -> Dict:
    """
    Compare two SRT files using specified similarity metrics.
    
    Args:
        ground_truth_path: Path to ground truth SRT file
        prediction_path: Path to prediction SRT file
        window: Time window in seconds for overlap detection
        metrics: List of metrics to compute. Options: 
                 ['bertscore', 'rouge', 'meteor', 'bleu']
                 If None, computes all metrics.
        
    Returns:
        Dictionary containing:
            - 'overlapping_pairs': Number of overlapping subtitle pairs (True Positives)
            - 'false_negatives': List of missed ground truth subtitles
            - 'false_positives': List of spurious prediction subtitles
            - 'detection_metrics': Precision, recall, F1 for detection
            - 'scores': List of score dictionaries for each pair
            - 'clip_averages': Average scores across all pairs
    """
    return compare_subtitles(
        parse_srt_file(ground_truth_path),
        parse_srt_file(prediction_path),
        window,
        metrics
    )

def compare_subtitles(
    gt_subtitles: List[Subtitle],
    pred_subtitles: List[Subtitle],
    window: float = DEFAULT_WINDOW,
    metrics: Optional[List[str]] = None
) -> Dict:
    """
    Compare two lists of subtitles (ground truth vs prediction) using specified similarity metrics.
    Same arguments and return value as `compare_srt_files`, but takes already parsed subtitles.
    """
    if metrics is None:
        metrics = ['bertscore', 'rouge', 'meteor', 'bleu']

    # GT -> pred pass: matched pairs (scored for similarity) and recall
    overlapping_pairs = find_overlapping_pairs(gt_subtitles, pred_subtitles, window)
    # pred -> GT pass: precision (as in FitCoach, may differ from the forward pass)
    reverse_pairs = find_overlapping_pairs(pred_subtitles, gt_subtitles, window)

    # Detect false negatives (forward pass) and false positives (reverse pass)
    false_negatives = detect_false_negatives(gt_subtitles, pred_subtitles, window)
    false_positives = detect_false_positives(gt_subtitles, pred_subtitles, window)

    # Calculate detection metrics
    num_true_positives = len(overlapping_pairs)
    num_matched_pred = len(reverse_pairs)
    num_false_negatives = len(false_negatives)
    num_false_positives = len(false_positives)

    detection_metrics = calculate_detection_metrics(
        num_true_positives,
        num_matched_pred,
        len(gt_subtitles),
        len(pred_subtitles)
    )
    
    # Compute similarity scores for each matched pair
    all_scores = []
    
    for gt_sub, pred_sub in overlapping_pairs:

        pair_scores = {
            'gt_time': f"{gt_sub.start_time:.2f}-{gt_sub.end_time:.2f}s",
            'gt_text': gt_sub.text,
            'pred_text': pred_sub.text,
            'metrics': {}
        }
        
        # Compute each metric
        if 'bertscore' in metrics:
            try:
                pair_scores['metrics']['bertscore'] = compute_bertscore(
                    gt_sub.text, pred_sub.text
                )
            except Exception as e:
                print(f"Warning: BERTScore computation failed: {e}")
                pair_scores['metrics']['bertscore'] = None
        
        if 'rouge' in metrics:
            try:
                pair_scores['metrics']['rouge'] = compute_rouge_l(
                    gt_sub.text, pred_sub.text
                )
            except Exception as e:
                print(f"Warning: ROUGE-L computation failed: {e}")
                pair_scores['metrics']['rouge'] = None
        
        if 'meteor' in metrics:
            try:
                pair_scores['metrics']['meteor'] = compute_meteor(
                    gt_sub.text, pred_sub.text
                )
            except Exception as e:
                print(f"Warning: METEOR computation failed: {e}")
                pair_scores['metrics']['meteor'] = None
        
        if 'bleu' in metrics:
            try:
                pair_scores['metrics']['bleu'] = compute_bleu(
                    gt_sub.text, pred_sub.text
                )
            except Exception as e:
                print(f"Warning: BLEU computation failed: {e}")
                pair_scores['metrics']['bleu'] = None
        
        all_scores.append(pair_scores)
    
    # Calculate average similarity scores
    average_scores = calculate_average_scores(all_scores)
    
    # Format false negatives for output
    fn_list = [
        {
            'time': f"{fn.start_time:.2f}-{fn.end_time:.2f}s",
            'text': fn.text
        }
        for fn in false_negatives
    ]
    
    # Format false positives for output
    fp_list = [
        {
            'time': f"{fp.start_time:.2f}-{fp.end_time:.2f}s",
            'text': fp.text
        }
        for fp in false_positives
    ]
    
    return {
        'overlapping_pairs': len(overlapping_pairs),
        'total_gt_subtitles': len(gt_subtitles),
        'total_pred_subtitles': len(pred_subtitles),
        'true_positives': num_true_positives,
        'matched_gt_count': num_true_positives,
        'matched_pred_count': num_matched_pred,
        'false_negatives_count': num_false_negatives,
        'false_positives_count': num_false_positives,
        'false_negatives': fn_list,
        'false_positives': fp_list,
        'detection_metrics': detection_metrics,
        'scores': all_scores,
        'clip_averages': average_scores
    }

def batch_compare_srt_files(
    ground_truth_folder: str,
    prediction_folder: str,
    window: float = DEFAULT_WINDOW,
    metrics: Optional[List[str]] = None,
    file_pattern: str = "*.srt"
) -> Dict[str, Dict]:
    """
    Batch compare all SRT files in two folders.
    
    Args:
        ground_truth_folder: Path to folder with ground truth SRT files
        prediction_folder: Path to folder with prediction SRT files
        window: Time window in seconds for overlap detection
        metrics: List of metrics to compute
        file_pattern: Pattern to match SRT files
        
    Returns:
        Dictionary mapping filename to comparison results
    """
    import glob
    
    # Get all ground truth files
    gt_pattern = os.path.join(ground_truth_folder, file_pattern)
    gt_files = glob.glob(gt_pattern)
    
    results = {'clips': {}}
    
    for gt_path in gt_files:
        filename = os.path.basename(gt_path)
        pred_path = os.path.join(prediction_folder, filename)
        
        if not os.path.exists(pred_path):
            print(f"Warning: No prediction file found for {filename}")
            continue
        
        print(f"Comparing {filename}...")
        results['clips'][filename] = compare_srt_files(
            gt_path, pred_path, window, metrics
        )
    
    return results


# ==================== Utility Functions ====================

def parse_srt_time(time_str: str) -> float:
    time_str = time_str.replace(',', '.')
    parts = time_str.split(':')
    hours = int(parts[0])
    minutes = int(parts[1])
    seconds = float(parts[2])
    
    return hours * 3600 + minutes * 60 + seconds

def parse_srt_file(filepath: str) -> List[Subtitle]:
    subtitles = []
    
    with open(filepath, 'r', encoding='utf-8') as f:
        content = f.read()
    
    # Split by double newline to get subtitle blocks
    blocks = re.split(r'\n\n+', content.strip())
    
    for block in blocks:
        lines = block.strip().split('\n')
        if len(lines) < 3:
            continue
            
        try:
            index = int(lines[0].strip())
            
            # timestamps
            time_line = lines[1].strip()
            time_parts = time_line.split(' --> ')
            start_time = parse_srt_time(time_parts[0].strip())
            end_time = parse_srt_time(time_parts[1].strip())
            
            # Parse text (may be multiple lines)
            text = ' '.join(lines[2:]).strip()
            
            subtitles.append(Subtitle(index, start_time, end_time, text))
        except (ValueError, IndexError) as e:
            print(f"Warning: Failed to parse subtitle block: {block[:50]}... Error: {e}")
            continue
    
    return subtitles

def find_overlapping_pairs(
    ground_truth: List[Subtitle],
    predictions: List[Subtitle],
    window: float = DEFAULT_WINDOW
) -> List[Tuple[Subtitle, Subtitle]]:
    """
    Temporal matching, ported from FitCoach's `_get_alignment_matrix` (evaluators.py).

    Ground truth subtitles are processed in order. For each one, the prediction with the closest
    start time among ALL predictions is taken (on a tie, the first in order wins, like np.argmin).
    The pair is accepted only if:
        - the start times differ by strictly less than window/2 seconds,
        - that prediction comes after the previously matched one (matches never cross),
        - that prediction was not already matched,
        - that prediction is not empty.
    Otherwise the GT stays unmatched: there is no fallback to the second-closest prediction.

    Also used in reverse (predictions as `ground_truth`) to count matched predictions for precision.

    Args:
        ground_truth: List of ground truth subtitles
        predictions: List of predicted subtitles
        window: Total window width in seconds (tolerance is +/- window/2 around the GT start)

    Returns:
        List of tuples (gt_subtitle, matched_pred_subtitle)
    """
    pairs = []
    if not predictions:
        return pairs

    used = set()  # indices of predictions already matched
    last_match_idx = -1

    for gt_sub in ground_truth:
        offsets = [gt_sub.start_offset(pred_sub) for pred_sub in predictions]
        min_idx = offsets.index(min(offsets))  # first on ties

        if (
            offsets[min_idx] < window / 2.0
            and min_idx > last_match_idx
            and min_idx not in used
            and predictions[min_idx].text != ""
        ):
            used.add(min_idx)
            last_match_idx = min_idx
            pairs.append((gt_sub, predictions[min_idx]))

    return pairs

def export_matched_pairs_to_jsonl(
    ground_truth_folder: str,
    prediction_folder: str,
    output_path: str,
    window: float = DEFAULT_WINDOW,
    file_pattern: str = "*.srt"
):
    """
    Export the matched feedback pairs of all clips in a folder to a single JSONL file.
    """
    import glob

    with jsonlines.open(output_path, mode='w') as writer:
        for gt_path in sorted(glob.glob(os.path.join(ground_truth_folder, file_pattern))):
            filename = os.path.basename(gt_path)
            pred_path = os.path.join(prediction_folder, filename)
            if not os.path.exists(pred_path):
                continue

            pairs = find_overlapping_pairs(parse_srt_file(gt_path), parse_srt_file(pred_path), window)
            for gt_sub, pred_sub in pairs:
                if not gt_sub.text.strip() or not pred_sub.text.strip():
                    print(f"Warning: Discarded pair with empty feedback in {filename} (GT #{gt_sub.index}, prediction #{pred_sub.index})")
                    continue
                writer.write({'ground-truth': gt_sub.text, 'prediction': pred_sub.text})

    print(f"Matched pairs saved to: {output_path}")

def merge_jsonl_files(input_paths: List[str], output_path: str):
    """
    Merge multiple JSONL files into a single one, keeping their order.
    """
    with jsonlines.open(output_path, mode='w') as writer:
        for input_path in input_paths:
            with jsonlines.open(input_path) as reader:
                writer.write_all(reader)

    print(f"Merged JSONL saved to: {output_path}")

def merge_model_jsonl_files(paths_by_model: Dict[str, str], output_path: str):
    """
    Merge per-model matched-pairs JSONL files into a single one, tagging each row
    with its model. Missing files are skipped with a warning.
    """
    with jsonlines.open(output_path, mode='w') as writer:
        for model, input_path in paths_by_model.items():
            if not os.path.exists(input_path):
                print(f"Warning: {input_path} not found, skipping model {model}")
                continue
            with jsonlines.open(input_path) as reader:
                writer.write_all({'model': model, **row} for row in reader)

    print(f"Merged JSONL saved to: {output_path}")

ALL_MODELS = ['lite', 'full', 'heavy', 'streamvlm']

# Matching windows (seconds) evaluated for the window sensitivity analysis
WINDOWS = [3.0, 6.0, 9.0]

def window_tag(window: float) -> str:
    """'3s' for 3.0, '4.5s' for 4.5."""
    return f"{window:g}s"

def window_results_dir(results_root: str, model: str, window: float) -> str:
    """
    `{results_root}/results_{model}/window_{tag}`, created if missing.
    """
    path = os.path.join(results_root, f'results_{model}', f'window_{window_tag(window)}')
    os.makedirs(path, exist_ok=True)
    return path

def export_all_models_matched_pairs(results_dir: str, window: float, models: List[str] = ALL_MODELS):
    """
    Rebuild `{results_dir}/all_models_matched_pairs_{tag}.jsonl` from the
    `results_{model}/window_{tag}/global_matched_pairs.jsonl` of every model evaluated so far.
    """
    tag = window_tag(window)
    merge_model_jsonl_files(
        {m: os.path.join(results_dir, f'results_{m}', f'window_{tag}', 'global_matched_pairs.jsonl') for m in models},
        os.path.join(results_dir, f'all_models_matched_pairs_{tag}.jsonl')
    )

def save_results_to_json(results: dict, output_path: str):

    # Convert numpy types to Python native types for JSON serialization
    def convert_to_serializable(obj):
        if hasattr(obj, 'item'):  # numpy scalar
            return obj.item()
        elif isinstance(obj, dict):
            return {k: convert_to_serializable(v) for k, v in obj.items()}
        elif isinstance(obj, list):
            return [convert_to_serializable(item) for item in obj]
        else:
            return obj
    
    serializable_results = convert_to_serializable(results)
    
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(serializable_results, f, indent=2, ensure_ascii=False)
    
    print(f"Results saved to: {output_path}")

def generate_comparison_report(results: dict, exercise: str, verbose: bool) -> str:
    """
    Args:
        results: Results dictionary from batch comparison
        exercise: Name of the exercise
    
    Returns:
        Formatted report as string
    """
    report = []
    
    # Aggregate statistics
    total_tp = 0
    total_fn = 0
    total_fp = 0
    total_gt = 0
    total_pred = 0
    
    for filename, result in results['clips'].items():
        if verbose:
            report.append(f"{'='*50}")
            report.append(f"{exercise}: SRT COMPARISON REPORT")
            report.append(f"{'='*50}\n")
            report.append(f"\n{'='*40}")
            report.append(f"FILE: {filename}")
            report.append(f"{'='*40}")
            
            # Detection stats
            report.append(f"\nDetection Performance:")
            report.append(f"  Ground Truth Subtitles: {result['total_gt_subtitles']}")
            report.append(f"  Prediction Subtitles:   {result['total_pred_subtitles']}")
            report.append(f"  True Positives:         {result['true_positives']}")
            report.append(f"  False Negatives:        {result['false_negatives_count']}")
            report.append(f"  False Positives:        {result['false_positives_count']}")
            
            # Detection metrics
            det = result['detection_metrics']
            report.append(f"\n  Detection Precision:    {det['precision']:.4f}")
            report.append(f"  Detection Recall:       {det['recall']:.4f}")
            report.append(f"  Detection F1:           {det['f1']:.4f}")
            
            # Similarity scores
            report.append(f"\nSimilarity Scores (for matched pairs):")
            for metric, scores in result['clip_averages'].items():
                report.append(f"  {metric.upper()}:")
                if isinstance(scores, dict):
                    for key, value in scores.items():
                        report.append(f"    {key}: {value:.4f}")
                else:
                    report.append(f"    Score: {scores:.4f}")
        
        # Accumulate for overall stats
        total_tp += result['true_positives']
        total_fn += result['false_negatives_count']
        total_fp += result['false_positives_count']
        total_gt += result['total_gt_subtitles']
        total_pred += result['total_pred_subtitles']
    
    # Overall statistics
    if results['clips']:
        report.append(f"\n{'='*50}")
        report.append(f'{exercise}: OVERALL STATISTICS ACROSS ALL CLIPS')
        report.append(f"{'='*50}")
        
        report.append(f"\nAggregated Counts:")
        report.append(f"  Total Ground Truth:     {total_gt}")
        report.append(f"  Total Predictions:      {total_pred}")
        report.append(f"  Total True Positives:   {total_tp}")
        report.append(f"  Total False Negatives:  {total_fn}")
        report.append(f"  Total False Positives:  {total_fp}")
        
        # Overall (pooled) detection metrics
        det = aggregate_detection_metrics(results['clips'])

        report.append(f"\nOverall Detection Metrics (pooled):")
        report.append(f"  Precision: {det['precision']:.4f}")
        report.append(f"  Recall:    {det['recall']:.4f}")
        report.append(f"  F1 Score:  {det['f1']:.4f}")

        # Pooled similarity scores across all matched pairs
        report.append(f"\nAverage Similarity Scores (pooled over pairs):")
        for metric, scores in aggregate_similarity_metrics(list(results['clips'].values())).items():
            report.append(f"  {metric.upper()}:")
            if isinstance(scores, dict):
                for key, value in scores.items():
                    report.append(f"    {key}: {value:.4f}")
            else:
                report.append(f"    Score: {scores:.4f}")
    
    return '\n'.join(report)

