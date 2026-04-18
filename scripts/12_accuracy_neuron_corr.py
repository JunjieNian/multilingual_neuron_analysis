#!/usr/bin/env python3
"""
Accuracy vs Neuron Activation Correlation Analysis.

Analyzes the relationship between language-level accuracy and neuron
activation patterns:

1. Accuracy vs number of activated neurons
2. Accuracy vs unique neuron count
3. Accuracy vs language overlap
4. Accuracy vs TF-IDF specificity
5. Accuracy vs activation variance
6. Multi-dimensional synthesis

Use ``--complete-only`` to restrict accuracy calculation to samples whose
generated text contains a complete ``<think>...</think>`` block (i.e.
exclude truncated outputs).

Merged from scripts 17 and 18.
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
from scipy import stats
from scipy.cluster.hierarchy import dendrogram, linkage
import seaborn as sns

sys.path.insert(0, str(Path(__file__).parent.parent))
from config import load_config, add_config_args
from utils import (extract_language, load_eval_data, build_accuracy_map,
                   setup_plotting, save_results, LANGUAGE_NAMES)


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def load_data(cfg):
    """Load neuron activation results and entropy/accuracy results."""
    print("[1/6] Loading data...")

    neuron_results_path = (
        cfg.output_dir / "language_neuron_activation"
        / "language_neuron_activation_results.json"
    )
    entropy_results_path = (
        cfg.output_dir / "entropy_analysis"
        / "mui_cache_entropy_results.json"
    )

    with open(neuron_results_path, 'r') as f:
        neuron_data = json.load(f)

    with open(entropy_results_path, 'r') as f:
        entropy_data = json.load(f)

    print(f"  Neuron data: {len(neuron_data['activation_statistics'])} languages")
    print(f"  Accuracy data: {len(entropy_data['per_language_success_rate'])} languages")

    return neuron_data, entropy_data


# ---------------------------------------------------------------------------
# Combined dataset construction
# ---------------------------------------------------------------------------

def build_combined_dataset(neuron_data, entropy_data):
    """Build a per-language dict combining neuron stats and accuracy."""
    print("\n[2/6] Building combined dataset...")

    activation_stats = neuron_data['activation_statistics']
    overlap_matrix = np.array(neuron_data['overlap_matrix'])
    tfidf_summary = neuron_data['tfidf_summary']
    languages = neuron_data['language_labels']
    accuracy_data = entropy_data['per_language_success_rate']

    combined = {}

    for i, lang in enumerate(languages):
        if lang not in activation_stats or lang not in accuracy_data:
            continue

        avg_overlap = np.mean(
            [overlap_matrix[i, j] for j in range(len(languages)) if i != j]
        )

        acc_info = accuracy_data[lang]
        if isinstance(acc_info, dict):
            accuracy = acc_info.get('success_rate', 0)
        else:
            accuracy = acc_info

        combined[lang] = {
            'language_name': LANGUAGE_NAMES.get(lang, lang),
            'accuracy': accuracy,
            'unique_neurons': activation_stats[lang]['unique_neurons'],
            'avg_activations': activation_stats[lang]['avg_activations'],
            'std_activations': activation_stats[lang]['std_activations'],
            'median_activations': activation_stats[lang]['median_activations'],
            'avg_overlap': avg_overlap,
            'tfidf_l2_norm': tfidf_summary[lang]['l2_norm'],
            'tfidf_mean': tfidf_summary[lang]['mean_tfidf'],
            'tfidf_max': tfidf_summary[lang]['max_tfidf'],
        }

    print(f"  Combined dataset: {len(combined)} languages")
    return combined, languages


# ---------------------------------------------------------------------------
# Accuracy (re)calculation from raw evaluation JSON
# ---------------------------------------------------------------------------

def recalculate_accuracy_from_eval(cfg, complete_only=False):
    """Recalculate per-language accuracy from the evaluation file.

    Parameters
    ----------
    cfg : Config
        Project configuration (provides ``eval_file``).
    complete_only : bool
        If *True*, only count samples that have a complete
        ``<think>...</think>`` block.  Truncated samples are excluded
        from both the numerator and the denominator.

    Returns
    -------
    lang_accuracy : dict[str, float]
        Per-language accuracy (fraction correct).
    lang_extra : dict[str, float | int]
        When *complete_only* is False: per-language truncation rate.
        When *complete_only* is True: per-language sample count used.
    """
    eval_data = load_eval_data(cfg.eval_file)

    lang_stats = defaultdict(lambda: {
        'total': 0, 'correct': 0,
        'complete': 0, 'complete_correct': 0,
        'truncated': 0,
    })

    for record in eval_data:
        lang = record.get('language', record.get('lang', ''))
        if not lang:
            problem_id = record.get('problem_id', '')
            if '-' in problem_id:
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

        lang_stats[lang]['total'] += 1
        if is_correct:
            lang_stats[lang]['correct'] += 1

        if has_complete_think:
            lang_stats[lang]['complete'] += 1
            if is_correct:
                lang_stats[lang]['complete_correct'] += 1
        elif has_think_start:
            lang_stats[lang]['truncated'] += 1

    lang_accuracy = {}
    lang_extra = {}

    if complete_only:
        for lang, st in lang_stats.items():
            if st['complete'] > 0:
                lang_accuracy[lang] = st['complete_correct'] / st['complete']
                lang_extra[lang] = st['complete']
            else:
                lang_accuracy[lang] = 0.0
                lang_extra[lang] = 0
    else:
        for lang, st in lang_stats.items():
            if st['total'] > 0:
                lang_accuracy[lang] = st['correct'] / st['total']
                lang_extra[lang] = st['truncated'] / st['total']
            else:
                lang_accuracy[lang] = 0.0
                lang_extra[lang] = 0.0

    return lang_accuracy, lang_extra


# ---------------------------------------------------------------------------
# Correlation computation
# ---------------------------------------------------------------------------

def compute_correlations(combined, complete_only=False):
    """Compute Pearson correlations between accuracy and neuron metrics."""
    print("\n[3/6] Computing correlations...")

    langs = sorted(combined.keys())

    accuracies = np.array([combined[lang]['accuracy'] for lang in langs])
    unique_neurons = np.array([combined[lang]['unique_neurons'] for lang in langs])
    avg_activations = np.array([combined[lang]['avg_activations'] for lang in langs])
    std_activations = np.array([combined[lang]['std_activations'] for lang in langs])
    avg_overlaps = np.array([combined[lang]['avg_overlap'] for lang in langs])
    tfidf_norms = np.array([combined[lang]['tfidf_l2_norm'] for lang in langs])

    correlations = {}
    correlations['unique_neurons'] = stats.pearsonr(accuracies, unique_neurons)
    correlations['avg_activations'] = stats.pearsonr(accuracies, avg_activations)
    correlations['std_activations'] = stats.pearsonr(accuracies, std_activations)
    correlations['avg_overlap'] = stats.pearsonr(accuracies, avg_overlaps)
    correlations['tfidf_norms'] = stats.pearsonr(accuracies, tfidf_norms)

    if not complete_only:
        truncation_rates = np.array(
            [combined[lang].get('truncation_rate', 0) for lang in langs]
        )
        correlations['truncation_rate'] = stats.pearsonr(accuracies, truncation_rates)

    label = "complete-only samples" if complete_only else "all samples"
    print(f"  Correlation analysis ({label}):")
    for metric, (r, p) in correlations.items():
        sig = "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else ""
        print(f"    {metric:20s}: r={r:+.3f}, p={p:.4f} {sig}")

    return correlations, langs


# ---------------------------------------------------------------------------
# Visualization
# ---------------------------------------------------------------------------

def visualize_correlations(combined, correlations, langs, output_dir,
                           complete_only=False):
    """Generate the 12-panel correlation visualization."""
    print("\n[4/6] Generating correlation visualization...")

    setup_plotting()

    fig = plt.figure(figsize=(24, 16))

    accuracies = np.array([combined[lang]['accuracy'] for lang in langs])

    acc_label = 'Accuracy (%) [Complete Only]' if complete_only else 'Accuracy (%)'

    # --- Panel 1: Accuracy vs Unique Neurons --------------------------------
    ax1 = plt.subplot(3, 4, 1)
    unique_neurons = np.array([combined[lang]['unique_neurons'] for lang in langs])

    ax1.scatter(unique_neurons, accuracies * 100,
                c=range(len(langs)), cmap='tab20',
                s=200, alpha=0.7, edgecolors='black', linewidth=1.5)

    z = np.polyfit(unique_neurons, accuracies * 100, 1)
    p_line = np.poly1d(z)
    ax1.plot(unique_neurons, p_line(unique_neurons), "r--", alpha=0.8, linewidth=2)

    for i, lang in enumerate(langs):
        ax1.text(unique_neurons[i], accuracies[i] * 100,
                 LANGUAGE_NAMES.get(lang, lang)[:3],
                 fontsize=7, ha='center', va='center', fontweight='bold')

    r, p_val = correlations['unique_neurons']
    ax1.set_xlabel('Unique Neurons Activated', fontsize=11, fontweight='bold')
    ax1.set_ylabel(acc_label, fontsize=11, fontweight='bold')
    ax1.set_title(f'Accuracy vs Unique Neurons\nr={r:.3f}, p={p_val:.4f}',
                  fontsize=12, fontweight='bold')
    ax1.grid(alpha=0.3)

    # --- Panel 2: Accuracy vs Avg Activations --------------------------------
    ax2 = plt.subplot(3, 4, 2)
    avg_activations = np.array([combined[lang]['avg_activations'] for lang in langs])

    ax2.scatter(avg_activations, accuracies * 100,
                c=range(len(langs)), cmap='tab20',
                s=200, alpha=0.7, edgecolors='black', linewidth=1.5)

    z = np.polyfit(avg_activations, accuracies * 100, 1)
    p_line = np.poly1d(z)
    ax2.plot(avg_activations, p_line(avg_activations), "r--", alpha=0.8, linewidth=2)

    for i, lang in enumerate(langs):
        ax2.text(avg_activations[i], accuracies[i] * 100,
                 LANGUAGE_NAMES.get(lang, lang)[:3],
                 fontsize=7, ha='center', va='center', fontweight='bold')

    r, p_val = correlations['avg_activations']
    ax2.set_xlabel('Avg Activations per Sample', fontsize=11, fontweight='bold')
    ax2.set_ylabel(acc_label, fontsize=11, fontweight='bold')
    ax2.set_title(f'Accuracy vs Avg Activations\nr={r:.3f}, p={p_val:.4f}',
                  fontsize=12, fontweight='bold')
    ax2.grid(alpha=0.3)

    # --- Panel 3: Accuracy vs Language Overlap --------------------------------
    ax3 = plt.subplot(3, 4, 3)
    avg_overlaps = np.array([combined[lang]['avg_overlap'] for lang in langs])

    ax3.scatter(avg_overlaps, accuracies * 100,
                c=range(len(langs)), cmap='tab20',
                s=200, alpha=0.7, edgecolors='black', linewidth=1.5)

    z = np.polyfit(avg_overlaps, accuracies * 100, 1)
    p_line = np.poly1d(z)
    ax3.plot(avg_overlaps, p_line(avg_overlaps), "r--", alpha=0.8, linewidth=2)

    for i, lang in enumerate(langs):
        ax3.text(avg_overlaps[i], accuracies[i] * 100,
                 LANGUAGE_NAMES.get(lang, lang)[:3],
                 fontsize=7, ha='center', va='center', fontweight='bold')

    r, p_val = correlations['avg_overlap']
    ax3.set_xlabel('Avg Overlap with Others', fontsize=11, fontweight='bold')
    ax3.set_ylabel(acc_label, fontsize=11, fontweight='bold')
    ax3.set_title(f'Accuracy vs Language Overlap\nr={r:.3f}, p={p_val:.4f}',
                  fontsize=12, fontweight='bold')
    ax3.grid(alpha=0.3)

    # --- Panel 4: Accuracy vs TF-IDF Specificity ----------------------------
    ax4 = plt.subplot(3, 4, 4)
    tfidf_norms = np.array([combined[lang]['tfidf_l2_norm'] for lang in langs])

    ax4.scatter(tfidf_norms, accuracies * 100,
                c=range(len(langs)), cmap='tab20',
                s=200, alpha=0.7, edgecolors='black', linewidth=1.5)

    z = np.polyfit(tfidf_norms, accuracies * 100, 1)
    p_line = np.poly1d(z)
    ax4.plot(tfidf_norms, p_line(tfidf_norms), "r--", alpha=0.8, linewidth=2)

    for i, lang in enumerate(langs):
        ax4.text(tfidf_norms[i], accuracies[i] * 100,
                 LANGUAGE_NAMES.get(lang, lang)[:3],
                 fontsize=7, ha='center', va='center', fontweight='bold')

    r, p_val = correlations['tfidf_norms']
    ax4.set_xlabel('TF-IDF L2 Norm (Specificity)', fontsize=11, fontweight='bold')
    ax4.set_ylabel(acc_label, fontsize=11, fontweight='bold')
    ax4.set_title(f'Accuracy vs Language Specificity\nr={r:.3f}, p={p_val:.4f}',
                  fontsize=12, fontweight='bold')
    ax4.grid(alpha=0.3)

    # --- Panel 5: Accuracy vs Activation Variance ----------------------------
    ax5 = plt.subplot(3, 4, 5)
    std_activations = np.array([combined[lang]['std_activations'] for lang in langs])

    ax5.scatter(std_activations, accuracies * 100,
                c=range(len(langs)), cmap='tab20',
                s=200, alpha=0.7, edgecolors='black', linewidth=1.5)

    z = np.polyfit(std_activations, accuracies * 100, 1)
    p_line = np.poly1d(z)
    ax5.plot(std_activations, p_line(std_activations), "r--", alpha=0.8, linewidth=2)

    for i, lang in enumerate(langs):
        ax5.text(std_activations[i], accuracies[i] * 100,
                 LANGUAGE_NAMES.get(lang, lang)[:3],
                 fontsize=7, ha='center', va='center', fontweight='bold')

    r, p_val = correlations['std_activations']
    ax5.set_xlabel('Std Dev of Activations', fontsize=11, fontweight='bold')
    ax5.set_ylabel(acc_label, fontsize=11, fontweight='bold')
    ax5.set_title(f'Accuracy vs Activation Variance\nr={r:.3f}, p={p_val:.4f}',
                  fontsize=12, fontweight='bold')
    ax5.grid(alpha=0.3)

    # --- Panel 6: Activation Efficiency -------------------------------------
    ax6 = plt.subplot(3, 4, 6)
    efficiency = (accuracies * 100) / (avg_activations / 1000)  # per 1000 activations

    langs_sorted = sorted(enumerate(langs), key=lambda x: efficiency[x[0]], reverse=True)
    indices = [i for i, _ in langs_sorted]
    langs_sorted_names = [LANGUAGE_NAMES.get(langs[i], langs[i]) for i in indices]
    efficiency_sorted = efficiency[indices]

    colors = plt.cm.tab20(np.linspace(0, 1, len(langs)))
    colors_sorted = [colors[i] for i in indices]

    bars = ax6.barh(range(len(langs)), efficiency_sorted,
                    color=colors_sorted, edgecolor='black', alpha=0.8)
    ax6.set_yticks(range(len(langs)))
    ax6.set_yticklabels(langs_sorted_names, fontsize=9)
    ax6.set_xlabel('Accuracy per 1K Activations', fontsize=11, fontweight='bold')
    title6 = 'Neuron Activation Efficiency'
    if complete_only:
        title6 += '\n[Complete Only]'
    ax6.set_title(title6, fontsize=12, fontweight='bold')
    ax6.grid(alpha=0.3, axis='x')

    # --- Panel 7: Correlation Heatmap ----------------------------------------
    ax7 = plt.subplot(3, 4, 7)

    metrics = ['Accuracy', 'Unique\nNeurons', 'Avg\nActivations',
               'Std\nActivations', 'Avg\nOverlap', 'TF-IDF\nNorm']

    data_matrix = np.column_stack([
        accuracies,
        unique_neurons / np.max(unique_neurons),
        avg_activations / np.max(avg_activations),
        std_activations / np.max(std_activations),
        avg_overlaps,
        tfidf_norms / np.max(tfidf_norms)
    ])

    corr_matrix = np.corrcoef(data_matrix.T)

    im = ax7.imshow(corr_matrix, cmap='RdBu_r', vmin=-1, vmax=1, aspect='auto')
    ax7.set_xticks(range(len(metrics)))
    ax7.set_yticks(range(len(metrics)))
    ax7.set_xticklabels(metrics, rotation=45, ha='right', fontsize=9)
    ax7.set_yticklabels(metrics, fontsize=9)
    title7 = 'Correlation Heatmap'
    if complete_only:
        title7 += '\n[Complete Only]'
    ax7.set_title(title7, fontsize=12, fontweight='bold')

    for i in range(len(metrics)):
        for j in range(len(metrics)):
            ax7.text(j, i, f'{corr_matrix[i, j]:.2f}',
                     ha="center", va="center",
                     color="black" if abs(corr_matrix[i, j]) < 0.5 else "white",
                     fontsize=8, fontweight='bold')

    cbar = plt.colorbar(im, ax=ax7)
    cbar.set_label('Correlation', fontsize=10)

    # --- Panel 8: Language Ranking by Accuracy -------------------------------
    ax8 = plt.subplot(3, 4, 8)

    langs_by_acc = sorted(enumerate(langs), key=lambda x: accuracies[x[0]], reverse=True)
    indices_acc = [i for i, _ in langs_by_acc]
    langs_acc_names = [LANGUAGE_NAMES.get(langs[i], langs[i]) for i in indices_acc]
    accs_sorted = accuracies[indices_acc] * 100

    colors_acc = [colors[i] for i in indices_acc]

    bars = ax8.barh(range(len(langs)), accs_sorted,
                    color=colors_acc, edgecolor='black', alpha=0.8)
    ax8.set_yticks(range(len(langs)))
    ax8.set_yticklabels(langs_acc_names, fontsize=9)
    ax8.set_xlabel(acc_label, fontsize=11, fontweight='bold')
    title8 = 'Language Accuracy Ranking'
    if complete_only:
        title8 += '\n[Complete Thinking Only]'
    ax8.set_title(title8, fontsize=12, fontweight='bold')
    ax8.grid(alpha=0.3, axis='x')

    if complete_only:
        sample_counts = [combined[langs[i]].get('sample_count', 0) for i in indices_acc]
        for i, (bar, acc, count) in enumerate(zip(bars, accs_sorted, sample_counts)):
            ax8.text(acc + 0.5, i, f'{acc:.1f}% (n={count})', va='center', fontsize=7)
    else:
        for i, (bar, acc) in enumerate(zip(bars, accs_sorted)):
            ax8.text(acc + 0.5, i, f'{acc:.1f}%', va='center', fontsize=8)

    # --- Panel 9: Unique Neurons vs Avg Activations (by accuracy) -----------
    ax9 = plt.subplot(3, 4, 9)

    scatter = ax9.scatter(unique_neurons, avg_activations,
                          c=accuracies * 100, cmap='RdYlGn',
                          s=300, alpha=0.8, edgecolors='black', linewidth=2,
                          vmin=min(accuracies * 100), vmax=max(accuracies * 100))

    for i, lang in enumerate(langs):
        ax9.text(unique_neurons[i], avg_activations[i],
                 LANGUAGE_NAMES.get(lang, lang)[:3],
                 fontsize=7, ha='center', va='center', fontweight='bold')

    ax9.set_xlabel('Unique Neurons', fontsize=11, fontweight='bold')
    ax9.set_ylabel('Avg Activations/Sample', fontsize=11, fontweight='bold')
    title9 = 'Activation Pattern (colored by Accuracy)'
    if complete_only:
        title9 = 'Activation Pattern\n[colored by Accuracy, Complete Only]'
    ax9.set_title(title9, fontsize=12, fontweight='bold')
    ax9.grid(alpha=0.3)

    cbar = plt.colorbar(scatter, ax=ax9)
    cbar.set_label('Accuracy (%)', fontsize=10)

    # --- Panel 10: Overlap vs Specificity (by accuracy) ---------------------
    ax10 = plt.subplot(3, 4, 10)

    scatter = ax10.scatter(avg_overlaps, tfidf_norms,
                           c=accuracies * 100, cmap='RdYlGn',
                           s=300, alpha=0.8, edgecolors='black', linewidth=2,
                           vmin=min(accuracies * 100), vmax=max(accuracies * 100))

    for i, lang in enumerate(langs):
        ax10.text(avg_overlaps[i], tfidf_norms[i],
                  LANGUAGE_NAMES.get(lang, lang)[:3],
                  fontsize=7, ha='center', va='center', fontweight='bold')

    ax10.set_xlabel('Avg Overlap (Generality)', fontsize=11, fontweight='bold')
    ax10.set_ylabel('TF-IDF Norm (Specificity)', fontsize=11, fontweight='bold')
    title10 = 'Generality vs Specificity (colored by Accuracy)'
    if complete_only:
        title10 = 'Generality vs Specificity\n[colored by Accuracy, Complete Only]'
    ax10.set_title(title10, fontsize=12, fontweight='bold')
    ax10.grid(alpha=0.3)

    cbar = plt.colorbar(scatter, ax=ax10)
    cbar.set_label('Accuracy (%)', fontsize=10)

    # --- Panel 11: Top 5 vs Bottom 5 ----------------------------------------
    ax11 = plt.subplot(3, 4, 11)

    top5_indices = indices_acc[:5]
    bottom5_indices = indices_acc[-5:]

    categories = ['Unique\nNeurons', 'Avg\nActivations', 'Avg\nOverlap', 'TF-IDF\nNorm']

    top5_data = []
    bottom5_data = []

    for idx_list, data_list in [(top5_indices, top5_data), (bottom5_indices, bottom5_data)]:
        avg_unique = np.mean([unique_neurons[i] for i in idx_list]) / np.max(unique_neurons)
        avg_act = np.mean([avg_activations[i] for i in idx_list]) / np.max(avg_activations)
        avg_ovr = np.mean([avg_overlaps[i] for i in idx_list])
        avg_tfidf = np.mean([tfidf_norms[i] for i in idx_list]) / np.max(tfidf_norms)
        data_list.extend([avg_unique, avg_act, avg_ovr, avg_tfidf])

    x = np.arange(len(categories))
    width = 0.35

    ax11.bar(x - width / 2, top5_data, width, label='Top 5',
             color='green', alpha=0.7, edgecolor='black')
    ax11.bar(x + width / 2, bottom5_data, width, label='Bottom 5',
             color='red', alpha=0.7, edgecolor='black')

    ax11.set_xticks(x)
    ax11.set_xticklabels(categories, fontsize=10)
    ax11.set_ylabel('Normalized Value', fontsize=11, fontweight='bold')
    title11 = 'Top 5 vs Bottom 5 Language Characteristics'
    if complete_only:
        title11 = 'Top 5 vs Bottom 5\n[Complete Only]'
    ax11.set_title(title11, fontsize=12, fontweight='bold')
    ax11.legend(fontsize=10)
    ax11.grid(alpha=0.3, axis='y')

    # --- Panel 12: Summary Statistics ----------------------------------------
    ax12 = plt.subplot(3, 4, 12)
    ax12.axis('off')

    if complete_only:
        header = "SUMMARY (COMPLETE THINKING ONLY)"
    else:
        header = "SUMMARY STATISTICS"

    summary_text = f"""
    {'=' * 60}
    {header}
    {'=' * 60}

    CORRELATIONS:

    """

    corr_items = sorted(correlations.items(),
                        key=lambda x: abs(x[1][0]), reverse=True)

    for metric, (r, p_val) in corr_items:
        sig = "***" if p_val < 0.001 else "**" if p_val < 0.01 else "*" if p_val < 0.05 else ""
        direction = "\u2191" if r > 0 else "\u2193"
        summary_text += f"\n  {direction} {metric:18s}: r={r:+.3f} {sig}"

    summary_text += f"\n\n  {'=' * 56}\n  TOP 3 LANGUAGES:\n"
    for i in range(min(3, len(langs))):
        idx = indices_acc[i]
        lang_name = LANGUAGE_NAMES.get(langs[idx], langs[idx])
        acc = accuracies[idx] * 100
        if complete_only:
            count = combined[langs[idx]].get('sample_count', 0)
            summary_text += f"\n  {i + 1}. {lang_name:12s}: {acc:.1f}% (n={count})"
        else:
            summary_text += f"\n  {i + 1}. {lang_name:12s}: {acc:.1f}%"

    summary_text += f"\n\n  {'=' * 56}\n  BOTTOM 3 LANGUAGES:\n"
    for i in range(min(3, len(langs))):
        idx = indices_acc[-(i + 1)]
        lang_name = LANGUAGE_NAMES.get(langs[idx], langs[idx])
        acc = accuracies[idx] * 100
        if complete_only:
            count = combined[langs[idx]].get('sample_count', 0)
            summary_text += f"\n  {len(langs) - i}. {lang_name:12s}: {acc:.1f}% (n={count})"
        else:
            summary_text += f"\n  {len(langs) - i}. {lang_name:12s}: {acc:.1f}%"

    if complete_only:
        summary_text += f"\n\n  {'=' * 56}\n  NOTE:\n"
        summary_text += f"\n  This analysis EXCLUDES truncated\n  thinking samples."
    else:
        summary_text += f"\n\n  {'=' * 56}\n  KEY INSIGHTS:\n"
        best_corr_metric, (best_r, best_p) = corr_items[0]
        if abs(best_r) > 0.3:
            direction_text = "positively" if best_r > 0 else "negatively"
            summary_text += f"\n  * {best_corr_metric} is {direction_text}"
            summary_text += f"\n    correlated with accuracy (r={best_r:.3f})"

    box_color = 'lightblue' if complete_only else 'wheat'
    ax12.text(0.05, 0.95, summary_text, transform=ax12.transAxes,
              fontsize=9, verticalalignment='top',
              fontfamily='monospace',
              bbox=dict(boxstyle='round', facecolor=box_color, alpha=0.5))

    suptitle = ('Accuracy vs Neuron Activation - Complete Thinking Only'
                if complete_only
                else 'Accuracy vs Neuron Activation Patterns - Correlation Analysis')
    plt.suptitle(suptitle, fontsize=16, fontweight='bold', y=0.995)

    plt.tight_layout()

    suffix = '_complete_only' if complete_only else ''
    output_file = output_dir / f'accuracy_neuron_correlation{suffix}.png'
    plt.savefig(str(output_file), dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"  Visualization saved: {output_file}")


# ---------------------------------------------------------------------------
# Save results to JSON and text report
# ---------------------------------------------------------------------------

def save_analysis_results(combined, correlations, langs, output_dir,
                          complete_only=False):
    """Persist analysis results as JSON and a human-readable text report."""
    print("\n[5/6] Saving analysis results...")

    metadata = {
        'n_languages': len(langs),
        'languages': langs,
    }
    if complete_only:
        metadata['note'] = (
            'This analysis only includes samples with complete thinking '
            '(no truncation)'
        )

    results = {
        'metadata': metadata,
        'correlations': {
            metric: {'r': float(r), 'p': float(p)}
            for metric, (r, p) in correlations.items()
        },
        'language_data': {lang: combined[lang] for lang in langs},
    }

    suffix = '_complete_only' if complete_only else ''

    # --- JSON ---------------------------------------------------------------
    json_name = f'accuracy_neuron_correlation{suffix}_results'
    json_path = save_results(results, output_dir, json_name)
    print(f"  Results saved: {json_path}")

    # --- Text report --------------------------------------------------------
    report_file = output_dir / f'correlation_report{suffix}.txt'
    with open(report_file, 'w', encoding='utf-8') as f:
        f.write("=" * 80 + "\n")
        if complete_only:
            f.write("Accuracy vs Neuron Activation - Complete Thinking Only\n")
        else:
            f.write("Accuracy vs Neuron Activation Correlation Analysis\n")
        f.write("=" * 80 + "\n\n")

        if complete_only:
            f.write("NOTE: This analysis EXCLUDES all truncated thinking samples.\n")
            f.write("Only samples with complete <think>...</think> tags are included.\n\n")

        f.write("CORRELATION ANALYSIS\n")
        f.write("-" * 80 + "\n\n")

        corr_items = sorted(correlations.items(),
                            key=lambda x: abs(x[1][0]), reverse=True)

        for metric, (r, p) in corr_items:
            sig = "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else ""
            f.write(f"{metric:25s}: r={r:+.4f}, p={p:.6f} {sig}\n")

        f.write("\n\n" + "=" * 80 + "\n")
        if complete_only:
            f.write("LANGUAGE RANKINGS (COMPLETE THINKING ONLY)\n")
        else:
            f.write("LANGUAGE RANKINGS\n")
        f.write("=" * 80 + "\n\n")

        langs_sorted = sorted(combined.items(),
                              key=lambda x: x[1]['accuracy'], reverse=True)

        if complete_only:
            f.write(f"{'Rank':<6} {'Language':<15} {'Accuracy':<10} "
                    f"{'Samples':<10} {'Neurons':<10} {'Activations':<12}\n")
            f.write("-" * 80 + "\n")
            for rank, (lang, data) in enumerate(langs_sorted, 1):
                f.write(
                    f"{rank:<6} {data['language_name']:<15} "
                    f"{data['accuracy'] * 100:>6.1f}%   "
                    f"{data.get('sample_count', 'N/A'):<10} "
                    f"{data['unique_neurons']:>8,}  "
                    f"{data['avg_activations']:>10.0f}\n"
                )
        else:
            f.write(f"{'Rank':<6} {'Language':<15} {'Accuracy':<10} "
                    f"{'Neurons':<10} {'Activations':<12} {'Overlap':<10}\n")
            f.write("-" * 80 + "\n")
            for rank, (lang, data) in enumerate(langs_sorted, 1):
                f.write(
                    f"{rank:<6} {data['language_name']:<15} "
                    f"{data['accuracy'] * 100:>6.1f}%   "
                    f"{data['unique_neurons']:>8,}  "
                    f"{data['avg_activations']:>10.0f}  "
                    f"{data['avg_overlap']:>8.3f}\n"
                )

    print(f"  Report saved: {report_file}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Accuracy vs Neuron Activation Correlation Analysis"
    )
    add_config_args(parser)
    parser.add_argument(
        "--complete-only", action="store_true",
        help="Only count samples with complete <think>...</think> "
             "(exclude truncated outputs)"
    )
    args = parser.parse_args()

    cfg = load_config(args)
    cfg.validate(require_cache=False, require_eval=True)

    complete_only = args.complete_only

    subdir = ("accuracy_neuron_correlation_complete_only"
              if complete_only
              else "accuracy_neuron_correlation")
    output_dir = cfg.ensure_output_dir(subdir)

    mode_label = "complete-only samples" if complete_only else "all samples"
    print("=" * 80)
    print(f"Accuracy vs Neuron Activation Correlation Analysis ({mode_label})")
    print("=" * 80)
    print()

    # Load neuron and entropy data
    neuron_data, entropy_data = load_data(cfg)

    # Recalculate accuracy from raw evaluation file
    print(f"\n[1.5/6] Recalculating accuracy ({mode_label})...")
    lang_accuracy, lang_extra = recalculate_accuracy_from_eval(
        cfg, complete_only=complete_only
    )
    print(f"  Accuracy data: {len(lang_accuracy)} languages")

    # Build combined dataset
    combined, languages = build_combined_dataset(neuron_data, entropy_data)

    # Update with recalculated accuracy (and extra metadata)
    for lang in combined:
        if lang in lang_accuracy:
            combined[lang]['accuracy'] = lang_accuracy[lang]
            if complete_only:
                combined[lang]['sample_count'] = lang_extra[lang]
            else:
                combined[lang]['truncation_rate'] = lang_extra[lang]

    # Compute correlations
    correlations, langs = compute_correlations(combined, complete_only=complete_only)

    # Visualize
    visualize_correlations(combined, correlations, langs, output_dir,
                           complete_only=complete_only)

    # Save results
    save_analysis_results(combined, correlations, langs, output_dir,
                          complete_only=complete_only)

    suffix = '_complete_only' if complete_only else ''
    print("\n" + "=" * 80)
    print(f"Analysis complete ({mode_label}).")
    print("=" * 80)
    print()
    print(f"Output directory: {output_dir}")
    print(f"  - Visualization: accuracy_neuron_correlation{suffix}.png")
    print(f"  - Detailed results: accuracy_neuron_correlation{suffix}_results.json")
    print(f"  - Analysis report: correlation_report{suffix}.txt")


if __name__ == '__main__':
    main()
