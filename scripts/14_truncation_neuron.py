#!/usr/bin/env python3
"""
Truncation Rate vs Neuron Activation Correlation Analysis.

Analyzes the relationship between truncation rate and neuron activation patterns:
1. Truncation rate vs neuron activation count
2. Truncated vs complete sample neuron activation differences
3. Identify neuron activation patterns prone to truncation
4. Cross-language truncation pattern analysis
"""

import sys
import argparse
import json
import os
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats

sys.path.insert(0, str(Path(__file__).parent.parent))
from config import load_config, add_config_args
from utils import (extract_language, load_eval_data, build_accuracy_map,
                   setup_plotting, save_results, LANGUAGE_NAMES, load_meta)

try:
    from nad.core.views.reader import CacheReader
except ImportError:
    CacheReader = None


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def load_evaluation_data(cfg):
    """Load evaluation data and classify samples by truncation status."""
    print("Loading evaluation data...")
    eval_results = load_eval_data(cfg.eval_file)

    sample_status = {}       # problem_id -> 'complete' or 'truncated' or 'no_thinking'
    sample_language = {}     # problem_id -> language
    sample_correctness = {}  # problem_id -> True/False

    for record in eval_results:
        problem_id = record['problem_id']
        lang = record.get('language', record.get('lang', ''))
        if not lang and '-' in problem_id:
            lang = extract_language(problem_id)

        runs = record.get('runs', [])
        if not runs:
            continue

        run = runs[0]
        generated_text = run.get('generated_text', '')
        is_correct = run.get('is_correct', False)

        has_complete_think = bool(
            re.search(r'<think>.*?</think>', generated_text, re.DOTALL)
        )
        has_think_start = '<think>' in generated_text

        if has_complete_think:
            status = 'complete'
        elif has_think_start:
            status = 'truncated'
        else:
            status = 'no_thinking'

        sample_status[problem_id] = status
        sample_language[problem_id] = lang
        sample_correctness[problem_id] = is_correct

    print(f"Loaded {len(sample_status)} samples")
    print(f"  Complete: "
          f"{sum(1 for s in sample_status.values() if s == 'complete')}")
    print(f"  Truncated: "
          f"{sum(1 for s in sample_status.values() if s == 'truncated')}")
    print(f"  No thinking: "
          f"{sum(1 for s in sample_status.values() if s == 'no_thinking')}")

    return sample_status, sample_language, sample_correctness


# ---------------------------------------------------------------------------
# Neuron extraction
# ---------------------------------------------------------------------------

def extract_neurons_by_status(cache, meta, sample_status, sample_language):
    """Extract neuron activation data grouped by truncation status and language."""
    print("\nExtracting neurons by truncation status and language...")

    problem_to_run = {}
    for idx, sample in enumerate(meta['samples']):
        problem_id = sample['problem_id']
        problem_to_run[problem_id] = idx

    lang_status_data = defaultdict(lambda: {
        'complete': {'neuron_counts': [], 'activated_sets': [], 'samples': 0},
        'truncated': {'neuron_counts': [], 'activated_sets': [], 'samples': 0}
    })

    row_ptr = cache.row_ptr
    keys = cache.keys

    for problem_id, run_idx in problem_to_run.items():
        status = sample_status.get(problem_id, 'unknown')
        lang = sample_language.get(problem_id, '')

        if status not in ['complete', 'truncated'] or not lang:
            continue

        start, end = row_ptr[run_idx], row_ptr[run_idx + 1]
        activated_neurons = set(keys[start:end])
        neuron_count = len(activated_neurons)

        lang_status_data[lang][status]['neuron_counts'].append(neuron_count)
        lang_status_data[lang][status]['activated_sets'].append(activated_neurons)
        lang_status_data[lang][status]['samples'] += 1

    print(f"Processed {len(lang_status_data)} languages")
    for lang, data in sorted(lang_status_data.items()):
        complete = data['complete']['samples']
        truncated = data['truncated']['samples']
        print(f"  {lang}: {complete} complete, {truncated} truncated")

    return lang_status_data


# ---------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------

def compute_truncation_neuron_stats(lang_status_data):
    """Compute truncation rate and neuron activation statistics."""
    print("\nComputing truncation and neuron statistics...")

    stats_data = {}

    for lang, data in lang_status_data.items():
        n_complete = data['complete']['samples']
        n_truncated = data['truncated']['samples']
        total = n_complete + n_truncated

        if total == 0:
            continue

        truncation_rate = n_truncated / total

        if n_complete > 0:
            complete_counts = data['complete']['neuron_counts']
            complete_avg = np.mean(complete_counts)
            complete_std = np.std(complete_counts)
            complete_median = np.median(complete_counts)
            complete_all_neurons = set()
            for s in data['complete']['activated_sets']:
                complete_all_neurons.update(s)
            complete_unique = len(complete_all_neurons)
        else:
            complete_avg = 0
            complete_std = 0
            complete_median = 0
            complete_unique = 0

        if n_truncated > 0:
            truncated_counts = data['truncated']['neuron_counts']
            truncated_avg = np.mean(truncated_counts)
            truncated_std = np.std(truncated_counts)
            truncated_median = np.median(truncated_counts)
            truncated_all_neurons = set()
            for s in data['truncated']['activated_sets']:
                truncated_all_neurons.update(s)
            truncated_unique = len(truncated_all_neurons)
        else:
            truncated_avg = 0
            truncated_std = 0
            truncated_median = 0
            truncated_unique = 0

        avg_diff = (truncated_avg - complete_avg
                    if n_truncated > 0 and n_complete > 0 else 0)

        stats_data[lang] = {
            'truncation_rate': truncation_rate,
            'n_complete': n_complete,
            'n_truncated': n_truncated,
            'complete_avg_neurons': complete_avg,
            'complete_std_neurons': complete_std,
            'complete_median_neurons': complete_median,
            'complete_unique_neurons': complete_unique,
            'truncated_avg_neurons': truncated_avg,
            'truncated_std_neurons': truncated_std,
            'truncated_median_neurons': truncated_median,
            'truncated_unique_neurons': truncated_unique,
            'avg_neuron_diff': avg_diff
        }

    print(f"Computed statistics for {len(stats_data)} languages")
    return stats_data


def compute_correlations(stats_data):
    """Compute correlations between truncation rate and neuron activation."""
    print("\nComputing correlations...")

    langs = sorted(stats_data.keys())

    truncation_rates = np.array(
        [stats_data[l]['truncation_rate'] for l in langs])
    complete_avg_neurons = np.array(
        [stats_data[l]['complete_avg_neurons'] for l in langs])
    truncated_avg_neurons = np.array(
        [stats_data[l]['truncated_avg_neurons'] for l in langs])
    avg_neuron_diffs = np.array(
        [stats_data[l]['avg_neuron_diff'] for l in langs])
    complete_unique = np.array(
        [stats_data[l]['complete_unique_neurons'] for l in langs])
    truncated_unique = np.array(
        [stats_data[l]['truncated_unique_neurons'] for l in langs])

    correlations = {}

    # Truncation rate vs neuron activation in complete samples
    valid_idx = complete_avg_neurons > 0
    if sum(valid_idx) > 2:
        correlations['truncation_vs_complete_avg'] = stats.pearsonr(
            truncation_rates[valid_idx],
            complete_avg_neurons[valid_idx]
        )
    else:
        correlations['truncation_vs_complete_avg'] = (0, 1)

    # Truncation rate vs unique neurons in complete samples
    valid_idx = complete_unique > 0
    if sum(valid_idx) > 2:
        correlations['truncation_vs_complete_unique'] = stats.pearsonr(
            truncation_rates[valid_idx],
            complete_unique[valid_idx]
        )
    else:
        correlations['truncation_vs_complete_unique'] = (0, 1)

    # Average neuron difference (truncated - complete)
    valid_idx = (complete_avg_neurons > 0) & (truncated_avg_neurons > 0)
    if sum(valid_idx) > 2:
        correlations['truncation_vs_neuron_diff'] = stats.pearsonr(
            truncation_rates[valid_idx],
            avg_neuron_diffs[valid_idx]
        )
    else:
        correlations['truncation_vs_neuron_diff'] = (0, 1)

    print("Correlations:")
    for metric, (r, p) in correlations.items():
        sig = ("***" if p < 0.001 else "**" if p < 0.01
               else "*" if p < 0.05 else "")
        print(f"  {metric:40s}: r={r:+.3f}, p={p:.6f} {sig}")

    return correlations, langs


# ---------------------------------------------------------------------------
# Truncation-associated neurons
# ---------------------------------------------------------------------------

def identify_truncation_neurons(lang_status_data, top_k=500):
    """Identify neurons associated with truncation."""
    print(f"\nIdentifying top {top_k} truncation-associated neurons...")

    truncated_neuron_counts = defaultdict(int)
    complete_neuron_counts = defaultdict(int)

    total_truncated_samples = 0
    total_complete_samples = 0

    for lang, data in lang_status_data.items():
        total_truncated_samples += data['truncated']['samples']
        total_complete_samples += data['complete']['samples']

        for neuron_set in data['truncated']['activated_sets']:
            for neuron_id in neuron_set:
                truncated_neuron_counts[neuron_id] += 1

        for neuron_set in data['complete']['activated_sets']:
            for neuron_id in neuron_set:
                complete_neuron_counts[neuron_id] += 1

    if total_truncated_samples == 0 or total_complete_samples == 0:
        print("Warning: No truncated or complete samples")
        return set(), {}

    enrichment_scores = {}
    all_neurons = (set(truncated_neuron_counts.keys())
                   | set(complete_neuron_counts.keys()))

    for neuron_id in all_neurons:
        truncated_freq = (truncated_neuron_counts[neuron_id]
                          / total_truncated_samples)
        complete_freq = (complete_neuron_counts[neuron_id]
                         / total_complete_samples)
        enrichment = truncated_freq - complete_freq
        enrichment_scores[neuron_id] = enrichment

    sorted_neurons = sorted(enrichment_scores.items(),
                            key=lambda x: x[1], reverse=True)
    truncation_neurons = set([n for n, _ in sorted_neurons[:top_k]])

    print(f"Truncation neuron enrichment:")
    print(f"  Top neuron: {sorted_neurons[0][0]} "
          f"(score: {sorted_neurons[0][1]:+.4f})")
    print(f"  Median: {sorted_neurons[len(sorted_neurons)//2][0]} "
          f"(score: {sorted_neurons[len(sorted_neurons)//2][1]:+.4f})")
    print(f"  Bottom: {sorted_neurons[-1][0]} "
          f"(score: {sorted_neurons[-1][1]:+.4f})")

    return truncation_neurons, enrichment_scores


# ---------------------------------------------------------------------------
# Visualization
# ---------------------------------------------------------------------------

def create_visualizations(stats_data, correlations, langs,
                          enrichment_scores, output_dir):
    """Generate visualizations."""
    print("\nGenerating visualizations...")

    fig = plt.figure(figsize=(20, 12))

    truncation_rates = np.array(
        [stats_data[l]['truncation_rate'] for l in langs])
    complete_avg = np.array(
        [stats_data[l]['complete_avg_neurons'] for l in langs])
    truncated_avg = np.array(
        [stats_data[l]['truncated_avg_neurons'] for l in langs])
    avg_diffs = np.array(
        [stats_data[l]['avg_neuron_diff'] for l in langs])
    complete_unique = np.array(
        [stats_data[l]['complete_unique_neurons'] for l in langs])

    # 1. Truncation rate vs Complete sample neuron activation
    ax1 = plt.subplot(2, 3, 1)
    valid_idx = complete_avg > 0
    if sum(valid_idx) > 0:
        ax1.scatter(complete_avg[valid_idx],
                    truncation_rates[valid_idx] * 100, s=100, alpha=0.6)
        for i, lang in enumerate(langs):
            if valid_idx[i]:
                ax1.annotate(lang,
                             (complete_avg[i], truncation_rates[i] * 100),
                             fontsize=8, ha='center', va='bottom')

        if sum(valid_idx) > 2:
            z = np.polyfit(complete_avg[valid_idx],
                           truncation_rates[valid_idx] * 100, 1)
            p_line = np.poly1d(z)
            x_line = np.linspace(min(complete_avg[valid_idx]),
                                 max(complete_avg[valid_idx]), 100)
            ax1.plot(x_line, p_line(x_line), "r--", alpha=0.8, linewidth=2)

    r, p = correlations.get('truncation_vs_complete_avg', (0, 1))
    ax1.set_xlabel('Avg Neurons per Sample (Complete)', fontsize=10)
    ax1.set_ylabel('Truncation Rate (%)', fontsize=10)
    ax1.set_title(f'Truncation Rate vs Neuron Activation\n'
                  f'(Complete Samples)\nr = {r:+.3f}, p = {p:.4f}',
                  fontsize=12, fontweight='bold')
    ax1.grid(True, alpha=0.3)

    # 2. Truncation rate vs Unique neurons
    ax2 = plt.subplot(2, 3, 2)
    valid_idx = complete_unique > 0
    if sum(valid_idx) > 0:
        ax2.scatter(complete_unique[valid_idx],
                    truncation_rates[valid_idx] * 100, s=100, alpha=0.6)
        for i, lang in enumerate(langs):
            if valid_idx[i]:
                ax2.annotate(lang,
                             (complete_unique[i], truncation_rates[i] * 100),
                             fontsize=8, ha='center', va='bottom')

        if sum(valid_idx) > 2:
            z = np.polyfit(complete_unique[valid_idx],
                           truncation_rates[valid_idx] * 100, 1)
            p_line = np.poly1d(z)
            x_line = np.linspace(min(complete_unique[valid_idx]),
                                 max(complete_unique[valid_idx]), 100)
            ax2.plot(x_line, p_line(x_line), "r--", alpha=0.8, linewidth=2)

    r, p = correlations.get('truncation_vs_complete_unique', (0, 1))
    ax2.set_xlabel('Unique Neurons (Complete Samples)', fontsize=10)
    ax2.set_ylabel('Truncation Rate (%)', fontsize=10)
    ax2.set_title(f'Truncation Rate vs Unique Neurons\n'
                  f'r = {r:+.3f}, p = {p:.4f}',
                  fontsize=12, fontweight='bold')
    ax2.grid(True, alpha=0.3)

    # 3. Complete vs Truncated neuron activation comparison
    ax3 = plt.subplot(2, 3, 3)
    valid_idx = (complete_avg > 0) & (truncated_avg > 0)
    if sum(valid_idx) > 0:
        ax3.scatter(complete_avg[valid_idx], truncated_avg[valid_idx],
                    s=100, alpha=0.6)
        for i, lang in enumerate(langs):
            if valid_idx[i]:
                ax3.annotate(lang, (complete_avg[i], truncated_avg[i]),
                             fontsize=8, ha='center', va='bottom')

        max_val = max(max(complete_avg[valid_idx]),
                      max(truncated_avg[valid_idx]))
        ax3.plot([0, max_val], [0, max_val], 'k--', alpha=0.5,
                 linewidth=1, label='y=x')

    ax3.set_xlabel('Avg Neurons (Complete)', fontsize=10)
    ax3.set_ylabel('Avg Neurons (Truncated)', fontsize=10)
    ax3.set_title('Complete vs Truncated\nNeuron Activation',
                  fontsize=12, fontweight='bold')
    ax3.legend()
    ax3.grid(True, alpha=0.3)

    # 4. Language ranking by truncation rate
    ax4 = plt.subplot(2, 3, 4)
    sorted_langs = sorted(langs,
                          key=lambda l: stats_data[l]['truncation_rate'],
                          reverse=True)
    truncation_sorted = [stats_data[l]['truncation_rate'] * 100
                         for l in sorted_langs]
    complete_avg_sorted = [stats_data[l]['complete_avg_neurons']
                           for l in sorted_langs]

    y_pos = np.arange(len(sorted_langs))
    bars = ax4.barh(y_pos, truncation_sorted)

    norm = plt.Normalize(vmin=min(complete_avg_sorted),
                         vmax=max(complete_avg_sorted))
    colors = plt.cm.RdYlGn_r(norm(complete_avg_sorted))
    for bar, color in zip(bars, colors):
        bar.set_color(color)

    ax4.set_yticks(y_pos)
    ax4.set_yticklabels(sorted_langs, fontsize=8)
    ax4.set_xlabel('Truncation Rate (%)', fontsize=10)
    ax4.set_title('Language Ranking by Truncation Rate',
                  fontsize=12, fontweight='bold')
    ax4.grid(True, alpha=0.3, axis='x')

    # 5. Neuron difference heatmap (Truncated - Complete)
    ax5 = plt.subplot(2, 3, 5)
    valid_langs = [l for l in langs
                   if stats_data[l]['n_complete'] > 0
                   and stats_data[l]['n_truncated'] > 0]
    if len(valid_langs) > 0:
        heatmap_data = []
        heatmap_labels = []

        for lang in valid_langs[:15]:
            data = stats_data[lang]
            heatmap_data.append([
                data['complete_avg_neurons'],
                data['truncated_avg_neurons']
            ])
            heatmap_labels.append(
                f"{lang}\n({data['truncation_rate']:.0%})")

        heatmap_array = np.array(heatmap_data)
        sns.heatmap(heatmap_array, ax=ax5, annot=True, fmt='.0f',
                    cmap='YlOrRd',
                    xticklabels=['Complete', 'Truncated'],
                    yticklabels=heatmap_labels,
                    cbar_kws={'label': 'Avg Neurons'})
    ax5.set_title('Neuron Activation Comparison\n(Complete vs Truncated)',
                  fontsize=12, fontweight='bold')

    # 6. Top truncation-enriched neurons
    ax6 = plt.subplot(2, 3, 6)
    sorted_enrichment = sorted(enrichment_scores.items(),
                               key=lambda x: x[1], reverse=True)[:20]
    neurons = [f"N{n}" for n, _ in sorted_enrichment]
    scores = [s for _, s in sorted_enrichment]

    y_pos = np.arange(len(neurons))
    ax6.barh(y_pos, scores, color='coral', alpha=0.7)
    ax6.set_yticks(y_pos)
    ax6.set_yticklabels(neurons, fontsize=7)
    ax6.set_xlabel('Truncation Enrichment Score', fontsize=10)
    ax6.set_title('Top 20 Truncation-Associated Neurons\n'
                  '(More active in truncated samples)',
                  fontsize=12, fontweight='bold')
    ax6.grid(True, alpha=0.3, axis='x')

    plt.tight_layout()

    output_path = output_dir / "truncation_neuron_correlation.png"
    plt.savefig(str(output_path), dpi=300, bbox_inches='tight')
    print(f"Saved visualization to {output_path}")
    plt.close()


# ---------------------------------------------------------------------------
# Save results
# ---------------------------------------------------------------------------

def save_analysis_results(stats_data, correlations, truncation_neurons,
                          enrichment_scores, output_dir):
    """Save analysis results to JSON and text report."""
    print("\nSaving results...")

    results = {
        'language_statistics': {
            lang: {
                'truncation_rate': float(data['truncation_rate']),
                'n_complete': int(data['n_complete']),
                'n_truncated': int(data['n_truncated']),
                'complete_avg_neurons': float(data['complete_avg_neurons']),
                'truncated_avg_neurons': float(data['truncated_avg_neurons']),
                'avg_neuron_diff': float(data['avg_neuron_diff']),
                'complete_unique_neurons': int(data['complete_unique_neurons']),
                'truncated_unique_neurons': int(data['truncated_unique_neurons'])
            }
            for lang, data in stats_data.items()
        },
        'correlations': {
            metric: {'r': float(r), 'p': float(p)}
            for metric, (r, p) in correlations.items()
        },
        'truncation_neurons': {
            'count': len(truncation_neurons),
            'top_100_enrichment': sorted(
                [(int(n), float(s)) for n, s in enrichment_scores.items()],
                key=lambda x: x[1],
                reverse=True
            )[:100]
        }
    }

    output_path = output_dir / "truncation_neuron_correlation_results.json"
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"Saved results to {output_path}")

    generate_report(results, output_dir)


def generate_report(results, output_dir):
    """Generate text analysis report."""
    report_path = output_dir / "truncation_neuron_correlation_report.txt"

    with open(report_path, 'w', encoding='utf-8') as f:
        f.write("=" * 80 + "\n")
        f.write("Truncation Rate vs Neuron Activation Correlation Analysis\n")
        f.write("=" * 80 + "\n\n")

        f.write("CORRELATION ANALYSIS\n")
        f.write("-" * 80 + "\n")

        for metric, data in results['correlations'].items():
            r = data['r']
            p = data['p']
            sig = ("***" if p < 0.001 else "**" if p < 0.01
                   else "*" if p < 0.05 else "")
            f.write(f"{metric:40s}: r={r:+.4f}, p={p:.6f} {sig}\n")

        f.write("\n")
        f.write("LANGUAGE RANKINGS BY TRUNCATION RATE\n")
        f.write("=" * 80 + "\n")
        f.write(f"{'Rank':<6} {'Lang':<8} {'Trunc%':<10} {'Complete':<12} "
                f"{'Truncated':<12} {'Diff':<10}\n")
        f.write("-" * 80 + "\n")

        sorted_langs = sorted(
            results['language_statistics'].items(),
            key=lambda x: x[1]['truncation_rate'],
            reverse=True
        )

        for rank, (lang, data) in enumerate(sorted_langs, 1):
            f.write(f"{rank:<6} {lang:<8} {data['truncation_rate']:>6.1%}    "
                    f"{data['complete_avg_neurons']:>8.1f}     "
                    f"{data['truncated_avg_neurons']:>8.1f}     "
                    f"{data['avg_neuron_diff']:>+8.1f}\n")

        f.write("\n")
        f.write("TOP 10 TRUNCATION-ASSOCIATED NEURONS\n")
        f.write("-" * 80 + "\n")
        f.write(f"{'Rank':<6} {'Neuron ID':<12} {'Enrichment Score':<20}\n")
        f.write("-" * 80 + "\n")

        for rank, (neuron_id, score) in enumerate(
            results['truncation_neurons']['top_100_enrichment'][:10], 1
        ):
            f.write(f"{rank:<6} {neuron_id:<12} {score:>+10.6f}\n")

        f.write("\n")
        f.write("KEY FINDINGS\n")
        f.write("-" * 80 + "\n")

        trunc_vs_complete = results['correlations'].get(
            'truncation_vs_complete_avg', {}
        )
        r_complete = trunc_vs_complete.get('r', 0)
        p_complete = trunc_vs_complete.get('p', 1)

        if r_complete > 0.3 and p_complete < 0.05:
            f.write(f"1. Higher neuron activation in complete samples "
                    f"predicts higher truncation\n")
            f.write(f"   rate (r={r_complete:+.3f}, p={p_complete:.4f}). "
                    f"This suggests languages\n")
            f.write(f"   with complex thinking patterns are more likely "
                    f"to be truncated.\n\n")
        elif r_complete < -0.3 and p_complete < 0.05:
            f.write(f"1. Lower neuron activation in complete samples "
                    f"predicts higher truncation\n")
            f.write(f"   rate (r={r_complete:+.3f}, p={p_complete:.4f}). "
                    f"This is unexpected.\n\n")
        else:
            f.write(f"1. Neuron activation in complete samples shows "
                    f"weak correlation with\n")
            f.write(f"   truncation rate (r={r_complete:+.3f}, "
                    f"p={p_complete:.4f}).\n\n")

        highest_trunc = sorted_langs[0]
        lowest_trunc = sorted_langs[-1]

        f.write(f"2. {highest_trunc[0]} has the highest truncation rate\n")
        f.write(f"   ({highest_trunc[1]['truncation_rate']:.1%}), while "
                f"{lowest_trunc[0]} has the lowest\n")
        f.write(f"   ({lowest_trunc[1]['truncation_rate']:.1%}).\n\n")

        avg_diff_sorted = sorted(
            results['language_statistics'].items(),
            key=lambda x: x[1]['avg_neuron_diff'],
            reverse=True
        )
        highest_diff = avg_diff_sorted[0]

        f.write(f"3. {highest_diff[0]} shows the largest neuron activation "
                f"increase\n")
        f.write(f"   in truncated samples "
                f"({highest_diff[1]['avg_neuron_diff']:+.1f} neurons).\n\n")

        f.write("=" * 80 + "\n")

    print(f"Saved report to {report_path}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Truncation Rate vs Neuron Activation Correlation Analysis"
    )
    add_config_args(parser)
    args = parser.parse_args()

    cfg = load_config(args)
    cfg.setup_nad_path()
    cfg.validate()

    output_dir = cfg.ensure_output_dir("truncation_neuron_correlation")

    # Re-import CacheReader after path setup
    global CacheReader
    if CacheReader is None:
        try:
            from nad.core.views.reader import CacheReader as _CR
            CacheReader = _CR
        except ImportError:
            raise ImportError(
                "nad.core.views.reader.CacheReader is not available. "
                "Ensure NAD_Next is on sys.path "
                "(check nad_next_path in config.yaml)."
            )

    print("=" * 80)
    print("Truncation Rate vs Neuron Activation Correlation Analysis")
    print("=" * 80)

    # Load cache
    print(f"\nLoading cache from: {cfg.cache_root}")
    cache = CacheReader(str(cfg.cache_root))
    print(f"Cache loaded: {cache.num_runs()} runs")

    # Load metadata
    meta = load_meta(cfg.cache_root)

    # Load evaluation data
    sample_status, sample_language, sample_correctness = (
        load_evaluation_data(cfg)
    )

    # Extract neurons by truncation status
    lang_status_data = extract_neurons_by_status(
        cache, meta, sample_status, sample_language
    )

    # Compute statistics
    stats_data = compute_truncation_neuron_stats(lang_status_data)

    # Compute correlations
    correlations, langs = compute_correlations(stats_data)

    # Identify truncation-associated neurons
    truncation_neurons, enrichment_scores = identify_truncation_neurons(
        lang_status_data, top_k=500
    )

    # Create visualizations
    create_visualizations(
        stats_data, correlations, langs, enrichment_scores, output_dir
    )

    # Save results
    save_analysis_results(
        stats_data, correlations, truncation_neurons,
        enrichment_scores, output_dir
    )

    print("\n" + "=" * 80)
    print("Analysis complete!")
    print("=" * 80)
    print(f"\nResults saved to: {output_dir}")
    print(f"  - truncation_neuron_correlation.png")
    print(f"  - truncation_neuron_correlation_results.json")
    print(f"  - truncation_neuron_correlation_report.txt")


if __name__ == "__main__":
    main()
