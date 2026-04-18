#!/usr/bin/env python3
"""
Script 15: Unified Selector Comparison (Complete Thinking Only)

Merged from scripts 21, 21a, 21b, 21c, 21d.  Run with --selector-group to
choose which family of selectors to evaluate:

  all       - every selector from every sub-group
  baseline  - 8 default NAD selectors (min, max, medoid, knn-medoid, ...)
  insight   - 6 insight-based selectors (low-complexity, high-overlap, ...)
  quality   - 3 quality-neuron selectors + 2 baselines for comparison
  entropy   - 6 entropy-based selectors + 2 baselines for comparison

All groups share the same evaluation loop: load cache, compute pairwise
Jaccard distances per cross-language problem group, run each selector on
the distance matrix, and compare the selection to ground-truth accuracy.
Only samples with complete thinking (non-truncated) are included.
"""

import sys
import os
import json
import re
import math
import argparse
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from collections import defaultdict
from typing import Dict, List, Tuple, Optional

# ---------------------------------------------------------------------------
# Project-local imports
# ---------------------------------------------------------------------------
sys.path.insert(0, str(Path(__file__).parent.parent))
from config import load_config, add_config_args, Config
from utils import (
    extract_language,
    load_eval_data,
    build_accuracy_map,
    setup_plotting,
    save_results as util_save_results,
    LANGUAGE_NAMES,
    load_meta,
    detect_language_distribution,
    LANGUAGE_RANGES,
)

# ---------------------------------------------------------------------------
# NAD imports (deferred until config sets up the path)
# ---------------------------------------------------------------------------
CacheReader = None
DistanceEngine = None
DistanceSpec = None
ViewSpec = None
CutSpec = None
CutType = None
Order = None
Selector = None
SelectorContext = None
MinActivationSelector = None
MaxActivationSelector = None
MedoidSelector = None
KNNMedoidSelector = None
DBSCANMedoidSelector = None
ConsensusMinSelector = None
ConsensusMaxSelector = None
BaselineSelector = None


def _import_nad():
    """Import NAD components into module globals after sys.path is set up."""
    global CacheReader, DistanceEngine, DistanceSpec
    global ViewSpec, CutSpec, CutType, Order
    global Selector, SelectorContext
    global MinActivationSelector, MaxActivationSelector
    global MedoidSelector, KNNMedoidSelector, DBSCANMedoidSelector
    global ConsensusMinSelector, ConsensusMaxSelector, BaselineSelector

    try:
        from nad.core.views.reader import CacheReader as _CR
        from nad.core.views.reader import ViewSpec as _VS
        from nad.core.views.reader import CutSpec as _CS
        from nad.core.views.reader import CutType as _CT
        from nad.core.views.reader import Order as _O
        from nad.core.distance.engine import DistanceEngine as _DE
        from nad.core.distance.engine import DistanceSpec as _DS
        from nad.core.selectors.base import Selector as _S
        from nad.core.selectors.base import SelectorContext as _SC
        from nad.core.selectors.impl import (
            MinActivationSelector as _Min,
            MaxActivationSelector as _Max,
            MedoidSelector as _Med,
            KNNMedoidSelector as _KNN,
            DBSCANMedoidSelector as _DBSCAN,
            ConsensusMinSelector as _CMin,
            ConsensusMaxSelector as _CMax,
            BaselineSelector as _BL,
        )
    except ImportError:
        raise ImportError(
            "NAD_Next is required. Set nad_next_path in config.yaml or install it."
        )

    CacheReader = _CR
    DistanceEngine = _DE
    DistanceSpec = _DS
    ViewSpec = _VS
    CutSpec = _CS
    CutType = _CT
    Order = _O
    Selector = _S
    SelectorContext = _SC
    MinActivationSelector = _Min
    MaxActivationSelector = _Max
    MedoidSelector = _Med
    KNNMedoidSelector = _KNN
    DBSCANMedoidSelector = _DBSCAN
    ConsensusMinSelector = _CMin
    ConsensusMaxSelector = _CMax
    BaselineSelector = _BL


# =========================================================================
# Insight selectors (from 21b) -- simple implementations that do not
# require context binding, defined inline so the merged script is
# self-contained.
# =========================================================================

class SimpleLowComplexitySelector:
    """Select sample with activation count in the 20-40th percentile."""
    def select(self, D, run_stats):
        lengths = run_stats["lengths"]
        if len(lengths) <= 1:
            return 0
        low_threshold = np.percentile(lengths, 20)
        high_threshold = np.percentile(lengths, 40)
        in_range = (lengths >= low_threshold) & (lengths <= high_threshold)
        if not np.any(in_range):
            median_val = np.median(lengths)
            return int(np.argmin(np.abs(lengths - median_val)))
        candidates = np.where(in_range)[0]
        if len(candidates) == 1:
            return int(candidates[0])
        sub_D = D[np.ix_(candidates, candidates)]
        mean_dist = sub_D.mean(axis=1)
        return int(candidates[np.argmin(mean_dist)])


class SimpleAntiTruncationSelector:
    """Select sample closest to ~12k activations (safe zone)."""
    def select(self, D, run_stats):
        lengths = run_stats["lengths"]
        if len(lengths) <= 1:
            return 0
        safe_target = 12000
        distances = np.abs(lengths - safe_target)
        candidates = np.where(distances == distances.min())[0]
        if len(candidates) == 1:
            return int(candidates[0])
        sub_D = D[np.ix_(candidates, candidates)]
        mean_dist = sub_D.mean(axis=1)
        return int(candidates[np.argmin(mean_dist)])


class SimpleBalancedActivationSelector:
    """Select sample closest to the median activation count."""
    def select(self, D, run_stats):
        lengths = run_stats["lengths"]
        if len(lengths) <= 1:
            return 0
        median_length = np.median(lengths)
        distances = np.abs(lengths - median_length)
        candidates = np.where(distances == distances.min())[0]
        if len(candidates) == 1:
            return int(candidates[0])
        sub_D = D[np.ix_(candidates, candidates)]
        mean_dist = sub_D.mean(axis=1)
        return int(candidates[np.argmin(mean_dist)])


class SimpleHighOverlapSelector:
    """Select sample with highest average overlap (1 - distance)."""
    def select(self, D, run_stats):
        if D.shape[0] <= 1:
            return 0
        overlap = 1.0 - D
        n = D.shape[0]
        avg_overlaps = np.zeros(n)
        for i in range(n):
            others = np.concatenate([overlap[i, :i], overlap[i, i+1:]])
            avg_overlaps[i] = others.mean() if len(others) > 0 else 0
        return int(np.argmax(avg_overlaps))


class SimpleLowHighBalanceSelector:
    """Filter to 20-60th percentile complexity, then pick highest overlap."""
    def select(self, D, run_stats):
        lengths = run_stats["lengths"]
        if len(lengths) <= 1:
            return 0
        low_threshold = np.percentile(lengths, 20)
        high_threshold = np.percentile(lengths, 60)
        in_range = (lengths >= low_threshold) & (lengths <= high_threshold)
        if not np.any(in_range):
            candidates = np.arange(len(lengths))
        else:
            candidates = np.where(in_range)[0]
        if len(candidates) == 1:
            return int(candidates[0])
        sub_D = D[np.ix_(candidates, candidates)]
        overlap = 1.0 - sub_D
        n_cand = len(candidates)
        avg_overlaps = np.zeros(n_cand)
        for i in range(n_cand):
            others = np.concatenate([overlap[i, :i], overlap[i, i+1:]])
            avg_overlaps[i] = others.mean() if len(others) > 0 else 0
        best_idx = int(np.argmax(avg_overlaps))
        return int(candidates[best_idx])


class SimpleConservativeSelector:
    """Select sample with activation in 30-50th percentile (medoid tiebreak)."""
    def select(self, D, run_stats):
        lengths = run_stats["lengths"]
        if len(lengths) <= 1:
            return 0
        low_threshold = np.percentile(lengths, 30)
        high_threshold = np.percentile(lengths, 50)
        in_range = (lengths >= low_threshold) & (lengths <= high_threshold)
        if not np.any(in_range):
            median_val = np.median(lengths)
            return int(np.argmin(np.abs(lengths - median_val)))
        candidates = np.where(in_range)[0]
        if len(candidates) == 1:
            return int(candidates[0])
        sub_D = D[np.ix_(candidates, candidates)]
        mean_dist = sub_D.mean(axis=1)
        return int(candidates[np.argmin(mean_dist)])


# =========================================================================
# Quality-neuron selectors (from 21c)
# =========================================================================

class QualityNeuronSelector:
    """Select sample that activates the most quality neurons."""
    def __init__(self, quality_neurons, cache):
        self.quality_neurons = quality_neurons
        self.cache = cache

    def select(self, D, run_stats):
        run_indices = run_stats.get('run_indices', [])
        if len(run_indices) == 0:
            return 0
        quality_counts = []
        for run_idx in run_indices:
            start, end = self.cache.row_ptr[run_idx], self.cache.row_ptr[run_idx + 1]
            activated_neurons = set(self.cache.keys[start:end])
            quality_count = len(activated_neurons & self.quality_neurons)
            quality_counts.append(quality_count)
        return int(np.argmax(quality_counts))


class QualityWeightedMedoidSelector:
    """Combine medoid score (0.6) with quality-neuron score (0.4)."""
    def __init__(self, quality_neurons, cache):
        self.quality_neurons = quality_neurons
        self.cache = cache

    def select(self, D, run_stats):
        run_indices = run_stats.get('run_indices', [])
        if len(run_indices) <= 1:
            return 0
        mean_distances = D.mean(axis=1)
        medoid_scores = -mean_distances
        medoid_scores = (medoid_scores - medoid_scores.min()) / (
            medoid_scores.max() - medoid_scores.min() + 1e-10
        )
        quality_counts = []
        for run_idx in run_indices:
            start, end = self.cache.row_ptr[run_idx], self.cache.row_ptr[run_idx + 1]
            activated_neurons = set(self.cache.keys[start:end])
            quality_count = len(activated_neurons & self.quality_neurons)
            quality_counts.append(quality_count)
        quality_counts = np.array(quality_counts, dtype=float)
        quality_scores = (quality_counts - quality_counts.min()) / (
            quality_counts.max() - quality_counts.min() + 1e-10
        )
        combined_scores = 0.6 * medoid_scores + 0.4 * quality_scores
        return int(np.argmax(combined_scores))


class QualityFilteredMedoidSelector:
    """Keep top-50% by quality-neuron count, then select medoid."""
    def __init__(self, quality_neurons, cache):
        self.quality_neurons = quality_neurons
        self.cache = cache

    def select(self, D, run_stats):
        run_indices = run_stats.get('run_indices', [])
        if len(run_indices) <= 1:
            return 0
        quality_counts = []
        for run_idx in run_indices:
            start, end = self.cache.row_ptr[run_idx], self.cache.row_ptr[run_idx + 1]
            activated_neurons = set(self.cache.keys[start:end])
            quality_count = len(activated_neurons & self.quality_neurons)
            quality_counts.append(quality_count)
        quality_counts = np.array(quality_counts)
        threshold = np.percentile(quality_counts, 50)
        candidates = np.where(quality_counts >= threshold)[0]
        if len(candidates) == 0:
            candidates = np.arange(len(run_indices))
        if len(candidates) == 1:
            return int(candidates[0])
        sub_D = D[np.ix_(candidates, candidates)]
        mean_dist = sub_D.mean(axis=1)
        best_idx = int(np.argmin(mean_dist))
        return int(candidates[best_idx])


# =========================================================================
# Entropy-based selectors (from 21d)
# =========================================================================

def calculate_language_entropy(lang_counts: Dict[str, int], total_valid: int) -> float:
    """Calculate Shannon entropy H = -sum(p * log(p))."""
    if total_valid == 0:
        return 0.0
    entropy = 0.0
    for count in lang_counts.values():
        if count > 0:
            p = count / total_valid
            entropy -= p * math.log(p)
    return entropy


class MidEntropySelector:
    """Select sample with entropy closest to mid-range target (ln(10))."""
    def __init__(self, sample_entropies, mid_entropy_target=2.3026):
        self.sample_entropies = sample_entropies
        self.mid_entropy_target = mid_entropy_target

    def select(self, D, run_stats):
        run_indices = run_stats['run_indices']
        entropy_diffs = []
        for run_idx in run_indices:
            entropy = self.sample_entropies.get(run_idx, 0.0)
            diff = abs(entropy - self.mid_entropy_target)
            entropy_diffs.append(diff)
        return int(np.argmin(entropy_diffs))


class LowEntropySelector:
    """Select sample with lowest language entropy (uniform language)."""
    def __init__(self, sample_entropies):
        self.sample_entropies = sample_entropies

    def select(self, D, run_stats):
        run_indices = run_stats['run_indices']
        entropies = [self.sample_entropies.get(run_idx, float('inf'))
                     for run_idx in run_indices]
        return int(np.argmin(entropies))


class HighEntropySelector:
    """Select sample with highest language entropy (diverse mixing)."""
    def __init__(self, sample_entropies):
        self.sample_entropies = sample_entropies

    def select(self, D, run_stats):
        run_indices = run_stats['run_indices']
        entropies = [self.sample_entropies.get(run_idx, 0.0)
                     for run_idx in run_indices]
        return int(np.argmax(entropies))


class EntropyWeightedMedoidSelector:
    """Combine medoid score with mid-entropy proximity score."""
    def __init__(self, sample_entropies, mid_entropy_target=2.3026, weight=0.5):
        self.sample_entropies = sample_entropies
        self.mid_entropy_target = mid_entropy_target
        self.weight = weight

    def select(self, D, run_stats):
        run_indices = run_stats['run_indices']
        mean_distances = D.mean(axis=1)
        medoid_scores = -mean_distances
        medoid_scores = (medoid_scores - medoid_scores.min()) / (
            medoid_scores.max() - medoid_scores.min() + 1e-10
        )
        entropy_diffs = []
        for run_idx in run_indices:
            entropy = self.sample_entropies.get(run_idx, 0.0)
            diff = abs(entropy - self.mid_entropy_target)
            entropy_diffs.append(diff)
        entropy_diffs = np.array(entropy_diffs)
        entropy_scores = -entropy_diffs
        entropy_scores = (entropy_scores - entropy_scores.min()) / (
            entropy_scores.max() - entropy_scores.min() + 1e-10
        )
        combined_scores = self.weight * medoid_scores + (1 - self.weight) * entropy_scores
        return int(np.argmax(combined_scores))


# =========================================================================
# Data loading
# =========================================================================

def extract_problem_number(problem_id: str) -> str:
    """'top-ar-5' -> '5'"""
    parts = problem_id.split('-')
    if len(parts) >= 3:
        return parts[2]
    return "unknown"


def load_evaluation_and_filter_complete(cfg: Config, *, compute_entropy: bool = False):
    """Load evaluation data and keep only complete-thinking samples.

    Groups samples by problem number (cross-language).

    When *compute_entropy* is True the returned dict also contains
    ``sample_entropies`` mapping run_index -> language entropy.
    """
    print("Loading evaluation data and filtering complete samples...")

    with open(cfg.eval_file, 'r', encoding='utf-8') as f:
        eval_data = json.load(f)

    if isinstance(eval_data, dict) and 'results' in eval_data:
        eval_results = eval_data['results']
    else:
        eval_results = eval_data

    meta = load_meta(cfg.cache_root)

    # problem_id -> run_index
    problem_to_run = {}
    for idx, sample in enumerate(meta['samples']):
        problem_to_run[sample['problem_id']] = idx

    problem_groups = defaultdict(lambda: {
        'run_indices': [],
        'is_correct': [],
        'languages': [],
        'entropies': [],
    })
    sample_entropies: Dict[int, float] = {}
    total_complete = 0
    total_truncated = 0

    for record in eval_results:
        problem_id = record.get('problem_id', '')
        runs = record.get('runs', [])
        if not runs:
            continue

        run = runs[0]
        generated_text = run.get('generated_text', '')
        is_correct = run.get('is_correct', False)

        think_match = re.search(r'<think>(.*?)</think>', generated_text, re.DOTALL)
        has_complete_think = think_match is not None

        if has_complete_think:
            total_complete += 1
        else:
            total_truncated += 1
            continue

        run_idx = problem_to_run.get(problem_id)
        if run_idx is None:
            continue

        lang = extract_language(problem_id)
        problem_num = extract_problem_number(problem_id)

        # Compute entropy when requested
        entropy = 0.0
        if compute_entropy and think_match:
            thinking_text = think_match.group(1)
            lang_counts, total_valid = detect_language_distribution(thinking_text)
            entropy = calculate_language_entropy(lang_counts, total_valid)
            sample_entropies[run_idx] = entropy

        problem_groups[problem_num]['run_indices'].append(run_idx)
        problem_groups[problem_num]['is_correct'].append(is_correct)
        problem_groups[problem_num]['languages'].append(lang)
        problem_groups[problem_num]['entropies'].append(entropy)

    print(f"Total complete samples: {total_complete}")
    print(f"Total truncated samples: {total_truncated}")
    if total_complete + total_truncated > 0:
        print(f"Truncation rate: {total_truncated / (total_complete + total_truncated) * 100:.1f}%")
    print(f"Grouped into {len(problem_groups)} problems")

    return problem_groups, sample_entropies


# =========================================================================
# Selector initialisation per group
# =========================================================================

def _init_baseline_selectors() -> dict:
    """8 default NAD selectors."""
    return {
        'min': MinActivationSelector(),
        'max': MaxActivationSelector(),
        'medoid': MedoidSelector(),
        'knn-medoid': KNNMedoidSelector(k=3),
        'dbscan-medoid': DBSCANMedoidSelector(),
        'con-min': ConsensusMinSelector(k=3, eps=0.3, min_samples=3),
        'con-max': ConsensusMaxSelector(k=3, eps=0.3, min_samples=3),
        'baseline': BaselineSelector(),
    }


def _init_insight_selectors() -> dict:
    """6 insight-based selectors (simple implementations)."""
    return {
        'low-complexity': SimpleLowComplexitySelector(),
        'anti-truncation': SimpleAntiTruncationSelector(),
        'balanced': SimpleBalancedActivationSelector(),
        'high-overlap': SimpleHighOverlapSelector(),
        'low-high-balance': SimpleLowHighBalanceSelector(),
        'conservative': SimpleConservativeSelector(),
    }


def _init_quality_selectors(quality_neurons: set, cache) -> dict:
    """3 quality-neuron selectors + 2 baseline references."""
    return {
        'knn-medoid': KNNMedoidSelector(k=3),
        'medoid': MedoidSelector(),
        'quality-pure': QualityNeuronSelector(quality_neurons, cache),
        'quality-weighted-medoid': QualityWeightedMedoidSelector(quality_neurons, cache),
        'quality-filtered-medoid': QualityFilteredMedoidSelector(quality_neurons, cache),
    }


def _init_entropy_selectors(sample_entropies: dict) -> dict:
    """6 entropy-based selectors + 2 baseline references."""
    return {
        'medoid': MedoidSelector(),
        'knn-medoid': KNNMedoidSelector(k=3),
        'low-entropy': LowEntropySelector(sample_entropies),
        'mid-entropy': MidEntropySelector(sample_entropies, mid_entropy_target=2.3026),
        'high-entropy': HighEntropySelector(sample_entropies),
        'entropy-weighted-medoid-0.3': EntropyWeightedMedoidSelector(sample_entropies, weight=0.3),
        'entropy-weighted-medoid-0.5': EntropyWeightedMedoidSelector(sample_entropies, weight=0.5),
        'entropy-weighted-medoid-0.7': EntropyWeightedMedoidSelector(sample_entropies, weight=0.7),
    }


def initialize_selectors(group: str, cache, quality_neurons: Optional[set],
                         sample_entropies: Optional[dict]) -> dict:
    """Return a dict of selector instances for the requested *group*."""
    if group == 'baseline':
        return _init_baseline_selectors()
    elif group == 'insight':
        return _init_insight_selectors()
    elif group == 'quality':
        if quality_neurons is None:
            raise ValueError("--quality-neuron-path is required for the 'quality' group.")
        return _init_quality_selectors(quality_neurons, cache)
    elif group == 'entropy':
        if sample_entropies is None:
            sample_entropies = {}
        return _init_entropy_selectors(sample_entropies)
    elif group == 'all':
        selectors = {}
        selectors.update(_init_baseline_selectors())
        selectors.update(_init_insight_selectors())
        if quality_neurons is not None:
            selectors.update({
                'quality-pure': QualityNeuronSelector(quality_neurons, cache),
                'quality-weighted-medoid': QualityWeightedMedoidSelector(quality_neurons, cache),
                'quality-filtered-medoid': QualityFilteredMedoidSelector(quality_neurons, cache),
            })
        if sample_entropies:
            selectors.update({
                'low-entropy': LowEntropySelector(sample_entropies),
                'mid-entropy': MidEntropySelector(sample_entropies, mid_entropy_target=2.3026),
                'high-entropy': HighEntropySelector(sample_entropies),
                'entropy-weighted-medoid-0.3': EntropyWeightedMedoidSelector(sample_entropies, weight=0.3),
                'entropy-weighted-medoid-0.5': EntropyWeightedMedoidSelector(sample_entropies, weight=0.5),
                'entropy-weighted-medoid-0.7': EntropyWeightedMedoidSelector(sample_entropies, weight=0.7),
            })
        return selectors
    else:
        raise ValueError(f"Unknown selector group: {group}")


# =========================================================================
# Evaluation loop (shared across all groups)
# =========================================================================

def evaluate_selectors(cache, problem_groups: dict, selectors: dict,
                       needs_bind: bool = True) -> dict:
    """Run every selector on every multi-sample problem and record accuracy.

    Returns a dict keyed by selector name with accuracy, correct, total,
    per-selection details, and per-language breakdowns.
    """
    print(f"\nEvaluating {len(selectors)} selectors on {len(problem_groups)} problems...")

    results = {
        name: {
            'correct': 0,
            'total': 0,
            'selections': [],
            'language_counts': defaultdict(int),
            'language_correct': defaultdict(int),
        }
        for name in selectors
    }

    # Bind NAD selectors that require a SelectorContext
    if needs_bind:
        context = SelectorContext(cache=cache)
        for sel in selectors.values():
            if hasattr(sel, 'bind'):
                try:
                    sel.bind(context)
                except Exception:
                    pass  # non-NAD selectors may not support bind

    # Distance engine
    vspec = ViewSpec(agg='sum', cut=CutSpec(CutType.MASS, 1.0), order=Order.BY_KEY)
    dspec = DistanceSpec(name='ja', num_threads=1, ja_backend='auto')
    distance_engine = DistanceEngine(dspec)

    processed = 0
    for problem_num, data in problem_groups.items():
        run_indices = data['run_indices']
        is_correct = data['is_correct']
        languages = data['languages']

        if len(run_indices) <= 1:
            continue

        processed += 1
        if processed % 10 == 0:
            print(f"  Processing problem {processed}/{len(problem_groups)}...")

        # Build views and distance matrix
        try:
            views = []
            lengths = []
            for run_idx in run_indices:
                v = cache.get_run_view(run_idx, vspec)
                views.append(v)
                lengths.append(len(v.keys))
            lengths = np.array(lengths)
            D = distance_engine.dense_matrix(views)
        except Exception as e:
            print(f"Warning: Failed to compute distance for problem {problem_num}: {e}")
            continue

        run_stats = {
            'lengths': lengths,
            'run_indices': run_indices,
            'views': views,
        }

        # Run each selector
        for name, selector in selectors.items():
            try:
                selected_idx = selector.select(D, run_stats)

                if selected_idx < 0 or selected_idx >= len(is_correct):
                    print(f"Warning: {name} selected invalid index {selected_idx} "
                          f"for problem {problem_num}")
                    continue

                selected_correct = is_correct[selected_idx]
                selected_lang = languages[selected_idx]

                results[name]['total'] += 1
                if selected_correct:
                    results[name]['correct'] += 1
                    results[name]['language_correct'][selected_lang] += 1
                results[name]['language_counts'][selected_lang] += 1
                results[name]['selections'].append({
                    'problem_num': problem_num,
                    'selected_idx': int(selected_idx),
                    'language': selected_lang,
                    'is_correct': selected_correct,
                })
            except Exception as e:
                print(f"Warning: {name} failed on problem {problem_num}: {e}")
                continue

    # Compute accuracy
    for name, data in results.items():
        data['accuracy'] = (data['correct'] / data['total']) if data['total'] > 0 else 0.0

    print(f"\nProcessed {processed} problems")
    return results


# =========================================================================
# Visualisation
# =========================================================================

def create_visualizations(results: dict, output_dir: Path, group: str):
    """Generate a multi-panel comparison figure."""
    print("\nGenerating visualizations...")
    setup_plotting()

    selector_names = list(results.keys())
    accuracies = [results[n]['accuracy'] * 100 for n in selector_names]

    fig = plt.figure(figsize=(20, 12))

    # --- Panel 1: overall accuracy bar chart --------------------------------
    ax1 = plt.subplot(2, 3, 1)
    colors = plt.cm.Set3(np.linspace(0, 1, len(selector_names)))
    bars = ax1.barh(selector_names, accuracies, color=colors, alpha=0.8)

    sorted_indices = np.argsort(accuracies)[-3:]
    for idx in sorted_indices:
        bars[idx].set_edgecolor('gold')
        bars[idx].set_linewidth(3)

    ax1.set_xlabel('Accuracy (%)', fontsize=11)
    ax1.set_title(f'Selector Performance ({group})\n(Complete Thinking Only)',
                  fontsize=13, fontweight='bold')
    mean_acc = np.mean(accuracies)
    ax1.axvline(x=mean_acc, color='red', linestyle='--', alpha=0.6,
                linewidth=2, label=f'Mean: {mean_acc:.1f}%')
    ax1.legend()
    ax1.grid(True, alpha=0.3, axis='x')
    for i, (bar, acc) in enumerate(zip(bars, accuracies)):
        ax1.text(acc + 0.5, i, f'{acc:.1f}%', va='center', fontsize=9)

    # --- Panel 2: improvement over baseline ---------------------------------
    ax2 = plt.subplot(2, 3, 2)

    # Pick a baseline reference
    if 'baseline' in results:
        baseline_acc = results['baseline']['accuracy'] * 100
        baseline_label = 'baseline'
    elif 'knn-medoid' in results:
        baseline_acc = results['knn-medoid']['accuracy'] * 100
        baseline_label = 'knn-medoid'
    elif 'medoid' in results:
        baseline_acc = results['medoid']['accuracy'] * 100
        baseline_label = 'medoid'
    else:
        baseline_acc = mean_acc
        baseline_label = 'mean'

    names_no_base = [n for n in selector_names if n != baseline_label]
    improvements = [results[n]['accuracy'] * 100 - baseline_acc for n in names_no_base]
    colors_imp = ['green' if imp > 0 else 'red' for imp in improvements]
    bars2 = ax2.barh(names_no_base, improvements, color=colors_imp, alpha=0.7)
    ax2.set_xlabel('Improvement over Baseline (pp)', fontsize=11)
    ax2.set_title(f'Improvement over {baseline_label}\n({baseline_acc:.1f}%)',
                  fontsize=13, fontweight='bold')
    ax2.axvline(x=0, color='black', linestyle='-', linewidth=1)
    ax2.grid(True, alpha=0.3, axis='x')
    for i, (bar, imp) in enumerate(zip(bars2, improvements)):
        ax2.text(imp + 0.3 if imp > 0 else imp - 0.3, i, f'{imp:+.1f}',
                 va='center', fontsize=9, ha='left' if imp > 0 else 'right')

    # --- Panel 3: language preference heatmap --------------------------------
    ax3 = plt.subplot(2, 3, 3)
    all_langs = sorted({
        lang for data in results.values() for lang in data['language_counts']
    })
    if all_langs:
        heatmap_data = []
        for name in selector_names:
            row = []
            total = results[name]['total']
            for lang in all_langs:
                count = results[name]['language_counts'].get(lang, 0)
                row.append((count / total * 100) if total > 0 else 0)
            heatmap_data.append(row)
        im = ax3.imshow(np.array(heatmap_data), cmap='YlOrRd', aspect='auto')
        ax3.set_xticks(range(len(all_langs)))
        ax3.set_xticklabels(all_langs, rotation=45, ha='right', fontsize=8)
        ax3.set_yticks(range(len(selector_names)))
        ax3.set_yticklabels(selector_names, fontsize=9)
        ax3.set_title('Language Selection Preference (%)', fontsize=13, fontweight='bold')
        plt.colorbar(im, ax=ax3, label='Selection %')
    else:
        ax3.text(0.5, 0.5, 'No language data', ha='center', va='center')
        ax3.set_title('Language Selection Preference', fontsize=13, fontweight='bold')

    # --- Panel 4: correct / incorrect stacked bar ----------------------------
    ax4 = plt.subplot(2, 3, 4)
    totals = [results[n]['total'] for n in selector_names]
    corrects = [results[n]['correct'] for n in selector_names]
    incorrects = [totals[i] - corrects[i] for i in range(len(totals))]
    x = np.arange(len(selector_names))
    width = 0.6
    ax4.bar(x, corrects, width, label='Correct', color='green', alpha=0.7)
    ax4.bar(x, incorrects, width, bottom=corrects, label='Incorrect', color='red', alpha=0.7)
    ax4.set_ylabel('Number of Selections', fontsize=11)
    ax4.set_title('Correct vs Incorrect Selections', fontsize=13, fontweight='bold')
    ax4.set_xticks(x)
    ax4.set_xticklabels(selector_names, rotation=45, ha='right', fontsize=8)
    ax4.legend()
    ax4.grid(True, alpha=0.3, axis='y')

    # --- Panel 5: rankings table --------------------------------------------
    ax5 = plt.subplot(2, 3, 5)
    ax5.axis('off')

    sorted_selectors = sorted(results.items(), key=lambda x: x[1]['accuracy'], reverse=True)
    table_data = []
    for rank, (name, data) in enumerate(sorted_selectors, 1):
        acc = data['accuracy'] * 100
        vs_base = acc - baseline_acc
        table_data.append([
            rank, name, f'{acc:.1f}%', f'{vs_base:+.1f}pp',
            f"{data['correct']}/{data['total']}",
        ])

    table = ax5.table(
        cellText=table_data,
        colLabels=['Rank', 'Selector', 'Accuracy', 'vs Base', 'C/T'],
        cellLoc='center', loc='center', bbox=[0, 0, 1, 1],
    )
    table.auto_set_font_size(False)
    table.set_fontsize(8)
    table.scale(1, 1.8)
    for i in range(1, min(4, len(sorted_selectors) + 1)):
        for j in range(5):
            table[(i, j)].set_facecolor('#90EE90')
    ax5.set_title('Overall Rankings', fontsize=13, fontweight='bold', pad=20)

    # --- Panel 6: summary text ---------------------------------------------
    ax6 = plt.subplot(2, 3, 6)
    ax6.axis('off')
    best = sorted_selectors[0]
    beat_count = sum(1 for _, d in sorted_selectors
                     if d['accuracy'] * 100 > baseline_acc
                     and _ != baseline_label)
    summary = (
        f"Group: {group}\n"
        f"Selectors evaluated: {len(selectors)}\n"
        f"Baseline: {baseline_label} ({baseline_acc:.2f}%)\n\n"
        f"Best: {best[0]} ({best[1]['accuracy']*100:.2f}%)\n"
        f"Beat baseline: {beat_count}/{len(selectors) - 1}\n"
    )
    ax6.text(0.5, 0.5, summary, ha='center', va='center', fontsize=11,
             family='monospace',
             bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

    plt.tight_layout()
    out_path = output_dir / f"selector_comparison_{group}.png"
    plt.savefig(out_path, dpi=300, bbox_inches='tight')
    print(f"Saved visualization to {out_path}")
    plt.close()


# =========================================================================
# Reporting
# =========================================================================

def save_all_results(results: dict, output_dir: Path, group: str):
    """Persist JSON results and a human-readable text report."""
    print("\nSaving results...")

    # --- JSON ---------------------------------------------------------------
    json_results = {}
    for name, data in results.items():
        json_results[name] = {
            'accuracy': float(data['accuracy']),
            'correct': int(data['correct']),
            'total': int(data['total']),
            'language_counts': dict(data['language_counts']),
            'language_correct': dict(data['language_correct']),
            'selections': data['selections'],
        }

    json_path = output_dir / f"selector_comparison_{group}_results.json"
    with open(json_path, 'w', encoding='utf-8') as f:
        json.dump(json_results, f, indent=2, ensure_ascii=False)
    print(f"Saved results to {json_path}")

    # --- Text report --------------------------------------------------------
    report_path = output_dir / f"selector_comparison_{group}_report.txt"

    # Pick a baseline reference
    if 'baseline' in results:
        baseline_label = 'baseline'
    elif 'knn-medoid' in results:
        baseline_label = 'knn-medoid'
    elif 'medoid' in results:
        baseline_label = 'medoid'
    else:
        baseline_label = list(results.keys())[0]
    baseline_acc = results[baseline_label]['accuracy'] * 100

    sorted_selectors = sorted(results.items(), key=lambda x: x[1]['accuracy'], reverse=True)

    with open(report_path, 'w', encoding='utf-8') as f:
        f.write("=" * 80 + "\n")
        f.write(f"Selector Comparison - {group.upper()} group (Complete Thinking Only)\n")
        f.write("=" * 80 + "\n\n")

        f.write("EVALUATION SETUP\n")
        f.write("-" * 80 + "\n")
        f.write("Filter: Only complete thinking samples (no truncation)\n")
        f.write(f"Selector group: {group}\n")
        f.write(f"Baseline reference: {baseline_label} ({baseline_acc:.2f}%)\n")
        sample_total = results[baseline_label]['total']
        f.write(f"Total problems evaluated: {sample_total}\n\n")

        f.write("OVERALL RANKINGS\n")
        f.write("=" * 80 + "\n")
        f.write(f"{'Rank':<6} {'Selector':<35} {'Accuracy':<12} {'vs Baseline':<15} {'Correct/Total':<15}\n")
        f.write("-" * 80 + "\n")

        for rank, (name, data) in enumerate(sorted_selectors, 1):
            acc = data['accuracy'] * 100
            vs_base = acc - baseline_acc
            correct = data['correct']
            total = data['total']
            marker = "***" if rank <= 3 else "   "
            f.write(f"{rank:<6} {name:<35} {acc:>6.2f}%      {vs_base:>+6.2f}pp       "
                    f"{correct:>4}/{total:<4}    {marker}\n")

        f.write("\n")
        f.write("DETAILED STATISTICS\n")
        f.write("-" * 80 + "\n")

        for name, data in sorted(results.items()):
            f.write(f"\n{name}:\n")
            f.write(f"  Accuracy: {data['accuracy']*100:.2f}%\n")
            f.write(f"  Correct: {data['correct']}/{data['total']}\n")
            top_langs = sorted(data['language_counts'].items(),
                               key=lambda x: x[1], reverse=True)[:3]
            if top_langs:
                f.write("  Top 3 languages: ")
                for lang, count in top_langs:
                    correct = data['language_correct'].get(lang, 0)
                    lang_acc = (correct / count * 100) if count > 0 else 0
                    f.write(f"{lang}({count}, {lang_acc:.0f}%) ")
                f.write("\n")

        f.write("\n")
        f.write("COMPARISON\n")
        f.write("-" * 80 + "\n")

        best = sorted_selectors[0]
        worst = sorted_selectors[-1]
        beat_baseline = sum(1 for name, data in results.items()
                            if name != baseline_label
                            and data['accuracy'] * 100 > baseline_acc)

        f.write(f"Best performer: {best[0]} ({best[1]['accuracy']*100:.2f}%)\n")
        f.write(f"Worst performer: {worst[0]} ({worst[1]['accuracy']*100:.2f}%)\n")
        f.write(f"Baseline ({baseline_label}): {baseline_acc:.2f}%\n")
        f.write(f"Range: {best[1]['accuracy']*100 - worst[1]['accuracy']*100:.2f}pp\n")
        f.write(f"Selectors beating baseline: {beat_baseline}/{len(results)-1}\n")

        f.write("\n" + "=" * 80 + "\n")

    print(f"Saved report to {report_path}")


# =========================================================================
# Main entry point
# =========================================================================

def parse_args():
    parser = argparse.ArgumentParser(
        description="Unified selector comparison (complete thinking only)."
    )
    add_config_args(parser)

    parser.add_argument(
        '--selector-group',
        choices=['all', 'baseline', 'insight', 'quality', 'entropy'],
        default='all',
        help="Which family of selectors to evaluate (default: all).",
    )
    parser.add_argument(
        '--complete-only',
        action='store_true',
        default=True,
        help="Only evaluate complete-thinking samples (default: True).",
    )
    parser.add_argument(
        '--quality-neuron-path',
        type=str,
        default=None,
        help="Path to quality neuron JSON file (required for quality group).",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    cfg = load_config(args)
    cfg.validate()

    # Override quality_neuron_path from CLI if provided
    if args.quality_neuron_path is not None:
        cfg.quality_neuron_path = Path(args.quality_neuron_path)

    # Set up NAD path and import
    cfg.setup_nad_path()
    _import_nad()

    group = args.selector_group
    output_dir = cfg.ensure_output_dir("selector_comparison")

    print("=" * 80)
    print(f"Selector Comparison - {group.upper()} group (Complete Thinking Only)")
    print("=" * 80)

    # Load cache
    print(f"\nLoading cache from: {cfg.cache_root}")
    cache = CacheReader(str(cfg.cache_root))
    print(f"Cache loaded: {cache.num_runs()} runs")

    # Determine whether we need entropy computation
    need_entropy = group in ('entropy', 'all')

    # Load evaluation data and filter to complete thinking
    problem_groups, sample_entropies = load_evaluation_and_filter_complete(
        cfg, compute_entropy=need_entropy,
    )

    if need_entropy and sample_entropies:
        entropies = list(sample_entropies.values())
        print(f"\nEntropy statistics:")
        print(f"  Min entropy: {min(entropies):.4f}")
        print(f"  Max entropy: {max(entropies):.4f}")
        print(f"  Mean entropy: {np.mean(entropies):.4f}")
        print(f"  Median entropy: {np.median(entropies):.4f}")
        print(f"  Mid-target (ln(10)): 2.3026")

    # Load quality neurons if needed
    quality_neurons: Optional[set] = None
    if group in ('quality', 'all'):
        qn_path = cfg.quality_neuron_path
        if qn_path is not None and Path(qn_path).exists():
            print(f"\nLoading quality neurons from: {qn_path}")
            with open(qn_path, 'r') as f:
                qn_data = json.load(f)
            quality_neurons = set(qn_data['quality_neurons']['neuron_ids'])
            print(f"Loaded {len(quality_neurons)} quality neurons")
        elif group == 'quality':
            raise FileNotFoundError(
                "Quality neuron file is required for the 'quality' group.\n"
                "  Provide it via --quality-neuron-path or quality_neuron_path in config.yaml."
            )
        else:
            print("\nNote: quality neuron file not found; quality selectors will be skipped.")

    # Initialise selectors
    selectors = initialize_selectors(group, cache, quality_neurons, sample_entropies)
    print(f"\nInitialized {len(selectors)} selectors for group '{group}'")

    # Evaluate
    results = evaluate_selectors(cache, problem_groups, selectors)

    # Visualise
    create_visualizations(results, output_dir, group)

    # Save
    save_all_results(results, output_dir, group)

    # Quick summary
    print("\n" + "=" * 80)
    print("Analysis complete!")
    print("=" * 80)
    print(f"\nResults saved to: {output_dir}")
    print(f"  - selector_comparison_{group}.png")
    print(f"  - selector_comparison_{group}_results.json")
    print(f"  - selector_comparison_{group}_report.txt")

    print("\nQUICK SUMMARY:")
    print("-" * 80)
    sorted_results = sorted(results.items(), key=lambda x: x[1]['accuracy'], reverse=True)
    for rank, (name, data) in enumerate(sorted_results[:5], 1):
        acc = data['accuracy'] * 100
        print(f"{rank}. {name:35s}: {acc:>6.2f}% ({data['correct']:>3}/{data['total']:<3})")


if __name__ == "__main__":
    main()
