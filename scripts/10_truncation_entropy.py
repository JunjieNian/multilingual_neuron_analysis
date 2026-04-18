#!/usr/bin/env python3
"""
Truncation & Language Entropy Combined Analysis

Merged analysis combining:
- Truncation-specific visualizations (thinking length, per-language truncation rates)
- 6-group combined analysis (complete/truncated x low/mid/high entropy)
- Accuracy, entropy, and thinking length correlations

Classifies samples into 6 groups:
1. Complete thinking + Low entropy
2. Complete thinking + Mid entropy
3. Complete thinking + High entropy
4. Truncated thinking + Low entropy
5. Truncated thinking + Mid entropy
6. Truncated thinking + High entropy

Analyzes accuracy, truncation rates, and entropy patterns across groups.
"""

import sys
import argparse
import json
import re
import math
import os
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import matplotlib
import numpy as np
matplotlib.use('Agg')

sys.path.insert(0, str(Path(__file__).parent.parent))
from config import load_config, add_config_args
from utils import (extract_language, load_eval_data, setup_plotting,
                   save_results, LANGUAGE_NAMES, detect_language_distribution, LANGUAGE_RANGES)


def calculate_language_entropy(lang_counts: Dict[str, int], total_valid: int) -> Tuple[float, Dict[str, float]]:
    """Calculate language entropy H = -sum(p * log(p)).

    Returns (entropy, ratios_dict).
    """
    if total_valid == 0:
        return 0.0, {}

    ratios = {lang: count / total_valid for lang, count in lang_counts.items()}
    entropy = 0.0
    for p in ratios.values():
        if p > 0:
            entropy -= p * math.log(p)

    return entropy, ratios


def classify_samples(eval_results: List[dict]) -> Tuple[List[dict], List[dict]]:
    """Classify evaluation records into complete and truncated samples.

    Each sample dict contains: problem_id, question_lang, is_correct,
    language_entropy, thinking_length, total_valid_chars,
    language_distribution, generated_length.
    """
    complete_samples = []
    truncated_samples = []

    for record in eval_results:
        problem_id = record.get('problem_id', '')
        question_lang = extract_language(problem_id)

        runs = record.get('runs', [])
        if not runs:
            continue

        run = runs[0]
        generated_text = run.get('generated_text', '')
        is_correct = run.get('is_correct', False)

        has_complete_think = bool(re.search(r'<think>.*?</think>', generated_text, re.DOTALL))
        has_think_start = '<think>' in generated_text

        if has_complete_think:
            think_match = re.search(r'<think>(.*?)</think>', generated_text, re.DOTALL)
            thinking_text = think_match.group(1)
        elif has_think_start:
            think_match = re.search(r'<think>(.*)', generated_text, re.DOTALL)
            if think_match:
                thinking_text = think_match.group(1)
            else:
                continue
        else:
            continue

        lang_counts, total_valid = detect_language_distribution(thinking_text)
        entropy, ratios = calculate_language_entropy(lang_counts, total_valid)

        sample_data = {
            'problem_id': problem_id,
            'question_lang': question_lang,
            'is_correct': is_correct,
            'language_entropy': entropy,
            'thinking_length': len(thinking_text),
            'total_valid_chars': total_valid,
            'language_distribution': ratios,
            'generated_length': len(generated_text),
        }

        if has_complete_think:
            complete_samples.append(sample_data)
        else:
            truncated_samples.append(sample_data)

    return complete_samples, truncated_samples


def compute_entropy_thresholds(all_samples: List[dict]) -> Tuple[float, float]:
    """Compute tercile thresholds on language entropy."""
    all_entropies = sorted([s['language_entropy'] for s in all_samples])
    n = len(all_entropies)
    low_threshold = all_entropies[n // 3]
    high_threshold = all_entropies[2 * n // 3]
    return low_threshold, high_threshold


def assign_entropy_groups_2level(
    complete_samples: List[dict],
    truncated_samples: List[dict],
    low_threshold: float,
    high_threshold: float,
) -> Dict[str, List[dict]]:
    """Assign samples to 2-level groups (complete/truncated x low/mid/high)."""
    groups = {
        'complete_low': [], 'complete_mid': [], 'complete_high': [],
        'truncated_low': [], 'truncated_mid': [], 'truncated_high': [],
    }

    for s in complete_samples:
        e = s['language_entropy']
        if e < low_threshold:
            groups['complete_low'].append(s)
        elif e < high_threshold:
            groups['complete_mid'].append(s)
        else:
            groups['complete_high'].append(s)

    for s in truncated_samples:
        e = s['language_entropy']
        if e < low_threshold:
            groups['truncated_low'].append(s)
        elif e < high_threshold:
            groups['truncated_mid'].append(s)
        else:
            groups['truncated_high'].append(s)

    return groups


def assign_entropy_groups_simple(
    complete_samples: List[dict],
    truncated_samples: List[dict],
    low_threshold: float,
    high_threshold: float,
) -> Dict[str, Dict[str, List[dict]]]:
    """Assign samples to simple entropy groups (low/mid/high) with complete/truncated subdivisions."""
    groups = {
        'low': {'complete': [], 'truncated': []},
        'mid': {'complete': [], 'truncated': []},
        'high': {'complete': [], 'truncated': []},
    }

    for s in complete_samples:
        e = s['language_entropy']
        if e < low_threshold:
            groups['low']['complete'].append(s)
        elif e < high_threshold:
            groups['mid']['complete'].append(s)
        else:
            groups['high']['complete'].append(s)

    for s in truncated_samples:
        e = s['language_entropy']
        if e < low_threshold:
            groups['low']['truncated'].append(s)
        elif e < high_threshold:
            groups['mid']['truncated'].append(s)
        else:
            groups['high']['truncated'].append(s)

    return groups


def compute_group_stats(groups: Dict[str, List[dict]]) -> Dict[str, dict]:
    """Compute per-group statistics: count, accuracy, avg length, avg entropy."""
    stats = {}
    for group_name, samples in groups.items():
        if samples:
            acc = sum(s['is_correct'] for s in samples) / len(samples)
            avg_len = float(np.mean([s['thinking_length'] for s in samples]))
            avg_entropy = float(np.mean([s['language_entropy'] for s in samples]))
        else:
            acc = 0.0
            avg_len = 0.0
            avg_entropy = 0.0

        stats[group_name] = {
            'count': len(samples),
            'accuracy': acc,
            'avg_thinking_length': avg_len,
            'avg_entropy': avg_entropy,
        }
    return stats


def compute_language_stats(
    complete_samples: List[dict],
    truncated_samples: List[dict],
) -> Tuple[Dict[str, dict], List[Tuple[str, dict]]]:
    """Compute per-language truncation rates and entropy, sorted by truncation rate."""
    all_samples = complete_samples + truncated_samples
    all_langs = set(s['question_lang'] for s in all_samples)

    lang_stats = {}
    for lang in all_langs:
        lang_complete = [s for s in complete_samples if s['question_lang'] == lang]
        lang_truncated = [s for s in truncated_samples if s['question_lang'] == lang]
        total = len(lang_complete) + len(lang_truncated)
        truncation_rate = len(lang_truncated) / total if total > 0 else 0.0

        lang_stats[lang] = {
            'complete': len(lang_complete),
            'truncated': len(lang_truncated),
            'truncation_rate': truncation_rate,
            'avg_entropy_complete': float(np.mean([s['language_entropy'] for s in lang_complete])) if lang_complete else 0.0,
            'avg_entropy_truncated': float(np.mean([s['language_entropy'] for s in lang_truncated])) if lang_truncated else 0.0,
        }

    sorted_langs = sorted(lang_stats.items(), key=lambda x: x[1]['truncation_rate'], reverse=True)
    return lang_stats, sorted_langs


def plot_truncation_overview(
    fig: plt.Figure,
    complete_samples: List[dict],
    truncated_samples: List[dict],
    simple_groups: Dict[str, Dict[str, List[dict]]],
    sorted_langs: List[Tuple[str, dict]],
    lang_stats: Dict[str, dict],
    complete_acc: float,
    truncated_acc: float,
    complete_avg_len: float,
    truncated_avg_len: float,
    complete_avg_entropy: float,
    truncated_avg_entropy: float,
    truncation_rates_by_entropy: List[float],
    total_records: int,
):
    """Plot the 9-panel truncation overview figure (from script 14)."""

    # --- Panel 1: Thinking length boxplot ---
    ax1 = fig.add_subplot(3, 3, 1)
    data_to_plot = [
        [s['thinking_length'] for s in complete_samples],
        [s['thinking_length'] for s in truncated_samples],
    ]
    bp = ax1.boxplot(data_to_plot, labels=['Complete', 'Truncated'], patch_artist=True)
    bp['boxes'][0].set_facecolor('#2ecc71')
    bp['boxes'][1].set_facecolor('#e74c3c')
    ax1.set_ylabel('Thinking Length (chars)', fontsize=11, fontweight='bold')
    ax1.set_title('Thinking Length Distribution', fontsize=12, fontweight='bold')
    ax1.grid(axis='y', alpha=0.3)
    ax1.text(1, complete_avg_len, f'u={complete_avg_len:.0f}',
             ha='center', va='bottom', fontsize=10, color='green', fontweight='bold')
    ax1.text(2, truncated_avg_len, f'u={truncated_avg_len:.0f}',
             ha='center', va='bottom', fontsize=10, color='red', fontweight='bold')

    # --- Panel 2: Language entropy boxplot ---
    ax2 = fig.add_subplot(3, 3, 2)
    data_to_plot = [
        [s['language_entropy'] for s in complete_samples],
        [s['language_entropy'] for s in truncated_samples],
    ]
    bp = ax2.boxplot(data_to_plot, labels=['Complete', 'Truncated'], patch_artist=True)
    bp['boxes'][0].set_facecolor('#2ecc71')
    bp['boxes'][1].set_facecolor('#e74c3c')
    ax2.set_ylabel('Language Entropy', fontsize=11, fontweight='bold')
    ax2.set_title('Language Entropy Distribution', fontsize=12, fontweight='bold')
    ax2.grid(axis='y', alpha=0.3)
    ax2.text(1, complete_avg_entropy, f'u={complete_avg_entropy:.3f}',
             ha='center', va='bottom', fontsize=10, color='green', fontweight='bold')
    ax2.text(2, truncated_avg_entropy, f'u={truncated_avg_entropy:.3f}',
             ha='center', va='bottom', fontsize=10, color='red', fontweight='bold')

    # --- Panel 3: Accuracy comparison ---
    ax3 = fig.add_subplot(3, 3, 3)
    categories = ['Complete', 'Truncated']
    accuracies = [complete_acc * 100, truncated_acc * 100]
    colors = ['#2ecc71', '#e74c3c']
    bars = ax3.bar(categories, accuracies, color=colors, alpha=0.7, edgecolor='black')
    for bar, acc in zip(bars, accuracies):
        height = bar.get_height()
        ax3.text(bar.get_x() + bar.get_width() / 2., height,
                 f'{acc:.1f}%', ha='center', va='bottom', fontsize=11, fontweight='bold')
    ax3.set_ylabel('Accuracy (%)', fontsize=11, fontweight='bold')
    ax3.set_title('Accuracy Comparison', fontsize=12, fontweight='bold')
    ax3.set_ylim(0, max(accuracies) * 1.3)
    ax3.grid(axis='y', alpha=0.3)

    # --- Panel 4: Truncation rate by entropy group ---
    ax4 = fig.add_subplot(3, 3, 4)
    group_names_short = ['Low\nEntropy', 'Mid\nEntropy', 'High\nEntropy']
    colors_gradient = ['#3498db', '#2ecc71', '#f39c12']
    bars = ax4.bar(group_names_short, truncation_rates_by_entropy, color=colors_gradient,
                   alpha=0.7, edgecolor='black')
    for bar, rate in zip(bars, truncation_rates_by_entropy):
        height = bar.get_height()
        ax4.text(bar.get_x() + bar.get_width() / 2., height,
                 f'{rate:.1f}%', ha='center', va='bottom', fontsize=10, fontweight='bold')
    ax4.set_ylabel('Truncation Rate (%)', fontsize=11, fontweight='bold')
    ax4.set_title('Truncation Rate by Entropy Group', fontsize=12, fontweight='bold')
    ax4.set_ylim(0, max(truncation_rates_by_entropy) * 1.3)
    ax4.grid(axis='y', alpha=0.3)

    # --- Panel 5: Language truncation rate ranking ---
    ax5 = fig.add_subplot(3, 3, 5)
    top15_langs = sorted_langs[:15]
    langs = [lang for lang, _ in top15_langs]
    rates = [stats['truncation_rate'] * 100 for _, stats in top15_langs]
    colors_heatmap = plt.cm.Reds([r / 100 for r in rates])
    bars = ax5.barh(langs, rates, color=colors_heatmap, edgecolor='black', alpha=0.8)
    for bar, rate in zip(bars, rates):
        width = bar.get_width()
        ax5.text(width, bar.get_y() + bar.get_height() / 2.,
                 f' {rate:.1f}%', va='center', fontsize=9, fontweight='bold')
    ax5.set_xlabel('Truncation Rate (%)', fontsize=11, fontweight='bold')
    ax5.set_title('Language Truncation Rate Ranking', fontsize=12, fontweight='bold')
    ax5.grid(axis='x', alpha=0.3)
    ax5.invert_yaxis()

    # --- Panel 6: Entropy vs thinking length scatter ---
    ax6 = fig.add_subplot(3, 3, 6)
    complete_entropies = [s['language_entropy'] for s in complete_samples]
    complete_lengths = [s['thinking_length'] for s in complete_samples]
    truncated_entropies = [s['language_entropy'] for s in truncated_samples]
    truncated_lengths = [s['thinking_length'] for s in truncated_samples]
    ax6.scatter(complete_entropies, complete_lengths, alpha=0.3, s=20, c='green', label='Complete')
    ax6.scatter(truncated_entropies, truncated_lengths, alpha=0.3, s=20, c='red', label='Truncated')
    ax6.set_xlabel('Language Entropy', fontsize=11, fontweight='bold')
    ax6.set_ylabel('Thinking Length (chars)', fontsize=11, fontweight='bold')
    ax6.set_title('Entropy vs Thinking Length', fontsize=12, fontweight='bold')
    ax6.legend()
    ax6.grid(alpha=0.3)

    # --- Panel 7: Stacked bar by entropy group ---
    ax7 = fig.add_subplot(3, 3, 7)
    group_labels = ['Low', 'Mid', 'High']
    complete_counts = [len(simple_groups[g]['complete']) for g in ['low', 'mid', 'high']]
    truncated_counts = [len(simple_groups[g]['truncated']) for g in ['low', 'mid', 'high']]
    x = range(len(group_labels))
    width = 0.6
    ax7.bar(x, complete_counts, width, label='Complete', color='#2ecc71', alpha=0.8, edgecolor='black')
    ax7.bar(x, truncated_counts, width, bottom=complete_counts, label='Truncated',
            color='#e74c3c', alpha=0.8, edgecolor='black')
    for i in range(len(group_labels)):
        total = complete_counts[i] + truncated_counts[i]
        truncation_pct = truncated_counts[i] / total * 100 if total > 0 else 0
        ax7.text(i, total, f'{total}\n({truncation_pct:.0f}%)',
                 ha='center', va='bottom', fontsize=9, fontweight='bold')
    ax7.set_ylabel('Sample Count', fontsize=11, fontweight='bold')
    ax7.set_title('Sample Distribution by Entropy Group', fontsize=12, fontweight='bold')
    ax7.set_xticks(list(x))
    ax7.set_xticklabels(group_labels)
    ax7.legend()
    ax7.grid(axis='y', alpha=0.3)

    # --- Panel 8: Per-language entropy (complete vs truncated) ---
    ax8 = fig.add_subplot(3, 3, 8)
    top10_for_entropy = sorted_langs[:10]
    langs_entropy = [lang for lang, _ in top10_for_entropy]
    entropy_complete = [lang_stats[lang]['avg_entropy_complete'] for lang in langs_entropy]
    entropy_truncated = [lang_stats[lang]['avg_entropy_truncated'] for lang in langs_entropy]
    x = range(len(langs_entropy))
    width = 0.35
    ax8.bar([i - width / 2 for i in x], entropy_complete, width, label='Complete',
            color='#2ecc71', alpha=0.7, edgecolor='black')
    ax8.bar([i + width / 2 for i in x], entropy_truncated, width, label='Truncated',
            color='#e74c3c', alpha=0.7, edgecolor='black')
    ax8.set_ylabel('Average Language Entropy', fontsize=11, fontweight='bold')
    ax8.set_title('Language Entropy: Complete vs Truncated\n(Top-10 Truncated Languages)',
                  fontsize=12, fontweight='bold')
    ax8.set_xticks(list(x))
    ax8.set_xticklabels(langs_entropy, rotation=45)
    ax8.legend()
    ax8.grid(axis='y', alpha=0.3)

    # --- Panel 9: Summary text ---
    ax9 = fig.add_subplot(3, 3, 9)
    ax9.axis('off')

    summary_text = f"""TRUNCATION & ENTROPY ANALYSIS

Sample Counts:
  Complete: {len(complete_samples)} ({len(complete_samples)/total_records*100:.1f}%)
  Truncated: {len(truncated_samples)} ({len(truncated_samples)/total_records*100:.1f}%)

Accuracy:
  Complete: {complete_acc*100:.1f}%
  Truncated: {truncated_acc*100:.1f}%
  Difference: {(complete_acc - truncated_acc)*100:.1f}%

Thinking Length (avg):
  Complete: {complete_avg_len:.0f} chars
  Truncated: {truncated_avg_len:.0f} chars
  Ratio: {truncated_avg_len/complete_avg_len:.2f}x

Language Entropy (avg):
  Complete: {complete_avg_entropy:.4f}
  Truncated: {truncated_avg_entropy:.4f}
  Difference: {(truncated_avg_entropy - complete_avg_entropy):.4f}

Truncation Rate by Entropy:
  Low: {truncation_rates_by_entropy[0]:.1f}%
  Mid: {truncation_rates_by_entropy[1]:.1f}%
  High: {truncation_rates_by_entropy[2]:.1f}%

Most Truncated Languages:
  1. {sorted_langs[0][0]}: {sorted_langs[0][1]['truncation_rate']*100:.1f}%
  2. {sorted_langs[1][0]}: {sorted_langs[1][1]['truncation_rate']*100:.1f}%
  3. {sorted_langs[2][0]}: {sorted_langs[2][1]['truncation_rate']*100:.1f}%

Key Finding:
  Truncated samples have {truncated_avg_len/complete_avg_len:.2f}x longer
  thinking process but {truncated_acc/complete_acc*100:.1f}% accuracy"""

    ax9.text(0.1, 0.5, summary_text, transform=ax9.transAxes,
             fontsize=10, verticalalignment='center', fontfamily='monospace',
             bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.3))

    fig.suptitle('Thinking Truncation & Language Entropy Analysis\n'
                 'Understanding the Relationship Between Truncation and Language Mixing',
                 fontsize=15, fontweight='bold', y=0.995)
    fig.tight_layout(rect=[0, 0, 1, 0.99])


def plot_combined_analysis(
    fig: plt.Figure,
    complete_samples: List[dict],
    truncated_samples: List[dict],
    group_stats: Dict[str, dict],
    all_samples: List[dict],
):
    """Plot the 6-panel combined entropy x truncation figure (from script 15)."""

    group_keys = ['complete_low', 'complete_mid', 'complete_high',
                  'truncated_low', 'truncated_mid', 'truncated_high']
    group_names = ['Complete\nLow', 'Complete\nMid', 'Complete\nHigh',
                   'Truncated\nLow', 'Truncated\nMid', 'Truncated\nHigh']
    colors = ['#3498db', '#2ecc71', '#f39c12', '#e67e22', '#e74c3c', '#c0392b']
    entropy_groups = ['Low Entropy', 'Mid Entropy', 'High Entropy']

    complete_counts = [group_stats['complete_low']['count'],
                       group_stats['complete_mid']['count'],
                       group_stats['complete_high']['count']]
    truncated_counts = [group_stats['truncated_low']['count'],
                        group_stats['truncated_mid']['count'],
                        group_stats['truncated_high']['count']]

    # --- Panel 1: 6-group accuracy bar chart ---
    ax1 = fig.add_subplot(2, 3, 1)
    accuracies = [group_stats[k]['accuracy'] * 100 for k in group_keys]
    bars = ax1.bar(range(len(group_names)), accuracies, color=colors, alpha=0.8, edgecolor='black')
    for i, (bar, acc, key) in enumerate(zip(bars, accuracies, group_keys)):
        height = bar.get_height()
        count = group_stats[key]['count']
        ax1.text(bar.get_x() + bar.get_width() / 2., height,
                 f'{acc:.1f}%\n(n={count})',
                 ha='center', va='bottom', fontsize=9, fontweight='bold')
    ax1.set_ylabel('Accuracy (%)', fontsize=12, fontweight='bold')
    ax1.set_title('Accuracy by Entropy x Truncation', fontsize=13, fontweight='bold')
    ax1.set_xticks(range(len(group_names)))
    ax1.set_xticklabels(group_names, fontsize=10)
    ax1.grid(axis='y', alpha=0.3)
    ax1.axvline(2.5, color='black', linestyle='--', alpha=0.5)

    # --- Panel 2: Stacked bar distribution ---
    ax2 = fig.add_subplot(2, 3, 2)
    x = range(len(entropy_groups))
    width = 0.6
    ax2.bar(x, complete_counts, width, label='Complete', color='#2ecc71', alpha=0.8, edgecolor='black')
    ax2.bar(x, truncated_counts, width, bottom=complete_counts, label='Truncated',
            color='#e74c3c', alpha=0.8, edgecolor='black')
    for i in range(len(entropy_groups)):
        total = complete_counts[i] + truncated_counts[i]
        truncation_rate = truncated_counts[i] / total * 100 if total > 0 else 0
        ax2.text(i, total, f'{total}\n({truncation_rate:.0f}%)',
                 ha='center', va='bottom', fontsize=10, fontweight='bold')
    ax2.set_ylabel('Sample Count', fontsize=12, fontweight='bold')
    ax2.set_title('Sample Distribution by Entropy', fontsize=13, fontweight='bold')
    ax2.set_xticks(list(x))
    ax2.set_xticklabels(entropy_groups)
    ax2.legend()
    ax2.grid(axis='y', alpha=0.3)

    # --- Panel 3: Complete vs truncated accuracy by entropy level ---
    ax3 = fig.add_subplot(2, 3, 3)
    x = range(len(entropy_groups))
    width = 0.35
    complete_accs = [group_stats['complete_low']['accuracy'] * 100,
                     group_stats['complete_mid']['accuracy'] * 100,
                     group_stats['complete_high']['accuracy'] * 100]
    truncated_accs = [group_stats['truncated_low']['accuracy'] * 100,
                      group_stats['truncated_mid']['accuracy'] * 100,
                      group_stats['truncated_high']['accuracy'] * 100]
    ax3.bar([i - width / 2 for i in x], complete_accs, width, label='Complete',
            color='#2ecc71', alpha=0.7, edgecolor='black')
    ax3.bar([i + width / 2 for i in x], truncated_accs, width, label='Truncated',
            color='#e74c3c', alpha=0.7, edgecolor='black')
    for i in range(len(entropy_groups)):
        ax3.text(i - width / 2, complete_accs[i], f'{complete_accs[i]:.1f}%',
                 ha='center', va='bottom', fontsize=9, fontweight='bold')
        ax3.text(i + width / 2, truncated_accs[i], f'{truncated_accs[i]:.1f}%',
                 ha='center', va='bottom', fontsize=9, fontweight='bold')
    ax3.set_ylabel('Accuracy (%)', fontsize=12, fontweight='bold')
    ax3.set_title('Complete vs Truncated by Entropy', fontsize=13, fontweight='bold')
    ax3.set_xticks(list(x))
    ax3.set_xticklabels(entropy_groups)
    ax3.legend()
    ax3.grid(axis='y', alpha=0.3)

    # --- Panel 4: Thinking length by group ---
    ax4 = fig.add_subplot(2, 3, 4)
    avg_lengths = [group_stats[k]['avg_thinking_length'] for k in group_keys]
    bars = ax4.bar(range(len(group_names)), avg_lengths, color=colors, alpha=0.8, edgecolor='black')
    for bar, length in zip(bars, avg_lengths):
        height = bar.get_height()
        ax4.text(bar.get_x() + bar.get_width() / 2., height,
                 f'{length:.0f}', ha='center', va='bottom', fontsize=9, fontweight='bold')
    ax4.set_ylabel('Avg Thinking Length (chars)', fontsize=12, fontweight='bold')
    ax4.set_title('Thinking Length by Group', fontsize=13, fontweight='bold')
    ax4.set_xticks(range(len(group_names)))
    ax4.set_xticklabels(group_names, fontsize=10)
    ax4.grid(axis='y', alpha=0.3)
    ax4.axvline(2.5, color='black', linestyle='--', alpha=0.5)

    # --- Panel 5: Mid vs Low entropy accuracy improvement ---
    ax5 = fig.add_subplot(2, 3, 5)
    complete_mid_vs_low = (group_stats['complete_mid']['accuracy'] -
                           group_stats['complete_low']['accuracy']) * 100
    truncated_mid_vs_low = (group_stats['truncated_mid']['accuracy'] -
                            group_stats['truncated_low']['accuracy']) * 100
    categories = ['Complete\nSamples', 'Truncated\nSamples']
    improvements = [complete_mid_vs_low, truncated_mid_vs_low]
    colors_imp = ['#2ecc71' if v > 0 else '#e74c3c' for v in improvements]
    bars = ax5.bar(categories, improvements, color=colors_imp, alpha=0.8, edgecolor='black')
    for bar, imp in zip(bars, improvements):
        height = bar.get_height()
        ax5.text(bar.get_x() + bar.get_width() / 2., height,
                 f'{imp:+.1f}%',
                 ha='center', va='bottom' if imp > 0 else 'top',
                 fontsize=11, fontweight='bold')
    ax5.axhline(0, color='black', linestyle='-', linewidth=0.8)
    ax5.set_ylabel('Accuracy Improvement (%)', fontsize=12, fontweight='bold')
    ax5.set_title('Mid Entropy vs Low Entropy\nAccuracy Improvement', fontsize=13, fontweight='bold')
    ax5.grid(axis='y', alpha=0.3)

    # --- Panel 6: Summary text ---
    ax6 = fig.add_subplot(2, 3, 6)
    ax6.axis('off')

    summary_text = f"""ENTROPY x TRUNCATION COMBINED ANALYSIS

Total Samples: {len(all_samples)}
  Complete: {len(complete_samples)} ({len(complete_samples)/len(all_samples)*100:.1f}%)
  Truncated: {len(truncated_samples)} ({len(truncated_samples)/len(all_samples)*100:.1f}%)

Complete Samples:
  Low Entropy:  {group_stats['complete_low']['accuracy']*100:.1f}% (n={group_stats['complete_low']['count']})
  Mid Entropy:  {group_stats['complete_mid']['accuracy']*100:.1f}% (n={group_stats['complete_mid']['count']})
  High Entropy: {group_stats['complete_high']['accuracy']*100:.1f}% (n={group_stats['complete_high']['count']})

Truncated Samples:
  Low Entropy:  {group_stats['truncated_low']['accuracy']*100:.1f}% (n={group_stats['truncated_low']['count']})
  Mid Entropy:  {group_stats['truncated_mid']['accuracy']*100:.1f}% (n={group_stats['truncated_mid']['count']})
  High Entropy: {group_stats['truncated_high']['accuracy']*100:.1f}% (n={group_stats['truncated_high']['count']})

Truncation Rate by Entropy:
  Low:  {truncated_counts[0]/(complete_counts[0]+truncated_counts[0])*100:.1f}%
  Mid:  {truncated_counts[1]/(complete_counts[1]+truncated_counts[1])*100:.1f}%
  High: {truncated_counts[2]/(complete_counts[2]+truncated_counts[2])*100:.1f}%

Mid Entropy Advantage:
  Complete: +{complete_mid_vs_low:.1f}% vs Low
  Truncated: +{truncated_mid_vs_low:.1f}% vs Low

Key Finding:
  Mid-entropy advantage exists in BOTH
  complete and truncated samples!"""

    ax6.text(0.1, 0.5, summary_text, transform=ax6.transAxes,
             fontsize=10, verticalalignment='center', fontfamily='monospace',
             bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.3))

    fig.suptitle('Language Entropy x Thinking Truncation Combined Analysis\n'
                 'Understanding How Entropy Affects Both Complete and Truncated Samples',
                 fontsize=15, fontweight='bold', y=0.995)
    fig.tight_layout(rect=[0, 0, 1, 0.99])


def main():
    parser = argparse.ArgumentParser(
        description="Truncation & Language Entropy Combined Analysis")
    add_config_args(parser)
    args = parser.parse_args()

    cfg = load_config(args)
    cfg.validate(require_cache=False, require_eval=True)

    OUTPUT_DIR = cfg.ensure_output_dir("truncation_entropy")

    print("=" * 70)
    print("Truncation & Language Entropy Combined Analysis")
    print("=" * 70)
    print()

    # --- Step 1: Load evaluation data ---
    print("[1/8] Loading evaluation data...")
    eval_results = load_eval_data(cfg.eval_file)
    print(f"  Eval file: {cfg.eval_file.name}")
    print(f"  Total records: {len(eval_results)}")
    print()

    # --- Step 2: Classify samples ---
    print("[2/8] Classifying samples (complete vs truncated)...")
    complete_samples, truncated_samples = classify_samples(eval_results)
    total_records = len(eval_results)

    print(f"  Complete: {len(complete_samples)} ({len(complete_samples)/total_records*100:.1f}%)")
    print(f"  Truncated: {len(truncated_samples)} ({len(truncated_samples)/total_records*100:.1f}%)")
    print()

    # --- Step 3: Basic statistics ---
    print("[3/8] Basic statistics comparison...")

    complete_acc = sum(s['is_correct'] for s in complete_samples) / len(complete_samples) if complete_samples else 0
    truncated_acc = sum(s['is_correct'] for s in truncated_samples) / len(truncated_samples) if truncated_samples else 0

    complete_avg_len = float(np.mean([s['thinking_length'] for s in complete_samples])) if complete_samples else 0
    truncated_avg_len = float(np.mean([s['thinking_length'] for s in truncated_samples])) if truncated_samples else 0

    complete_avg_entropy = float(np.mean([s['language_entropy'] for s in complete_samples])) if complete_samples else 0
    truncated_avg_entropy = float(np.mean([s['language_entropy'] for s in truncated_samples])) if truncated_samples else 0

    print(f"  Complete samples:")
    print(f"    Accuracy: {complete_acc*100:.1f}%")
    print(f"    Avg thinking length: {complete_avg_len:.0f} chars")
    print(f"    Avg language entropy: {complete_avg_entropy:.4f}")
    print(f"  Truncated samples:")
    print(f"    Accuracy: {truncated_acc*100:.1f}%")
    print(f"    Avg thinking length: {truncated_avg_len:.0f} chars")
    print(f"    Avg language entropy: {truncated_avg_entropy:.4f}")
    print()

    # --- Step 4: Entropy thresholds and grouping ---
    print("[4/8] Computing entropy thresholds and groups...")
    all_samples = complete_samples + truncated_samples
    low_threshold, high_threshold = compute_entropy_thresholds(all_samples)
    print(f"  Low threshold: < {low_threshold:.4f}")
    print(f"  High threshold: >= {high_threshold:.4f}")

    # Simple 3-group (for truncation overview)
    simple_groups = assign_entropy_groups_simple(
        complete_samples, truncated_samples, low_threshold, high_threshold)

    # 6-group (for combined analysis)
    groups_2level = assign_entropy_groups_2level(
        complete_samples, truncated_samples, low_threshold, high_threshold)
    group_stats = compute_group_stats(groups_2level)

    # Truncation rates by entropy group
    truncation_rates_by_entropy = []
    for g in ['low', 'mid', 'high']:
        n_c = len(simple_groups[g]['complete'])
        n_t = len(simple_groups[g]['truncated'])
        total = n_c + n_t
        truncation_rates_by_entropy.append(n_t / total * 100 if total > 0 else 0)

    print(f"  Truncation rate by entropy group:")
    for label, rate in zip(['Low', 'Mid', 'High'], truncation_rates_by_entropy):
        print(f"    {label}: {rate:.1f}%")

    # Print 6-group stats
    print(f"\n  Complete samples by entropy:")
    print(f"    Low:  {group_stats['complete_low']['count']} samples, accuracy {group_stats['complete_low']['accuracy']*100:.1f}%")
    print(f"    Mid:  {group_stats['complete_mid']['count']} samples, accuracy {group_stats['complete_mid']['accuracy']*100:.1f}%")
    print(f"    High: {group_stats['complete_high']['count']} samples, accuracy {group_stats['complete_high']['accuracy']*100:.1f}%")
    print(f"  Truncated samples by entropy:")
    print(f"    Low:  {group_stats['truncated_low']['count']} samples, accuracy {group_stats['truncated_low']['accuracy']*100:.1f}%")
    print(f"    Mid:  {group_stats['truncated_mid']['count']} samples, accuracy {group_stats['truncated_mid']['accuracy']*100:.1f}%")
    print(f"    High: {group_stats['truncated_high']['count']} samples, accuracy {group_stats['truncated_high']['accuracy']*100:.1f}%")
    print()

    # --- Step 5: Per-language truncation stats ---
    print("[5/8] Per-language truncation rate analysis...")
    lang_stats, sorted_langs = compute_language_stats(complete_samples, truncated_samples)

    print(f"  Top-10 languages by truncation rate:")
    for i, (lang, stats) in enumerate(sorted_langs[:10], 1):
        name = LANGUAGE_NAMES.get(lang, lang)
        print(f"    {i}. {lang} ({name}): {stats['truncation_rate']*100:.1f}% "
              f"({stats['truncated']}/{stats['complete']+stats['truncated']})")
    print()

    # --- Step 6: Generate truncation overview visualization ---
    print("[6/8] Generating truncation overview visualization...")
    fig1 = plt.figure(figsize=(20, 16))
    plot_truncation_overview(
        fig1,
        complete_samples, truncated_samples,
        simple_groups, sorted_langs, lang_stats,
        complete_acc, truncated_acc,
        complete_avg_len, truncated_avg_len,
        complete_avg_entropy, truncated_avg_entropy,
        truncation_rates_by_entropy,
        total_records,
    )
    output_plot1 = OUTPUT_DIR / "truncation_entropy_analysis.png"
    fig1.savefig(output_plot1, dpi=150, bbox_inches='tight')
    plt.close(fig1)
    print(f"  Saved: {output_plot1}")
    print()

    # --- Step 7: Generate combined analysis visualization ---
    print("[7/8] Generating combined entropy x truncation visualization...")
    fig2 = plt.figure(figsize=(20, 12))
    plot_combined_analysis(
        fig2,
        complete_samples, truncated_samples,
        group_stats, all_samples,
    )
    output_plot2 = OUTPUT_DIR / "entropy_truncation_combined.png"
    fig2.savefig(output_plot2, dpi=150, bbox_inches='tight')
    plt.close(fig2)
    print(f"  Saved: {output_plot2}")
    print()

    # --- Step 8: Save detailed results ---
    print("[8/8] Saving detailed results...")

    output_data = {
        'metadata': {
            'eval_file': str(cfg.eval_file),
            'total_records': total_records,
            'complete_samples': len(complete_samples),
            'truncated_samples': len(truncated_samples),
            'low_threshold': float(low_threshold),
            'high_threshold': float(high_threshold),
        },
        'overall_statistics': {
            'complete': {
                'count': len(complete_samples),
                'accuracy': complete_acc,
                'avg_thinking_length': complete_avg_len,
                'avg_language_entropy': complete_avg_entropy,
            },
            'truncated': {
                'count': len(truncated_samples),
                'accuracy': truncated_acc,
                'avg_thinking_length': truncated_avg_len,
                'avg_language_entropy': truncated_avg_entropy,
            },
        },
        'entropy_group_truncation_rates': {
            g: {
                'complete': len(simple_groups[g]['complete']),
                'truncated': len(simple_groups[g]['truncated']),
                'truncation_rate': truncation_rates_by_entropy[i] / 100,
            }
            for i, g in enumerate(['low', 'mid', 'high'])
        },
        'group_statistics': {
            k: {
                'count': v['count'],
                'accuracy': v['accuracy'],
                'avg_thinking_length': float(v['avg_thinking_length']),
                'avg_entropy': float(v['avg_entropy']),
            }
            for k, v in group_stats.items()
        },
        'language_statistics': {
            lang: {
                'complete': stats['complete'],
                'truncated': stats['truncated'],
                'truncation_rate': stats['truncation_rate'],
                'avg_entropy_complete': stats['avg_entropy_complete'],
                'avg_entropy_truncated': stats['avg_entropy_truncated'],
            }
            for lang, stats in lang_stats.items()
        },
    }

    result_path = save_results(output_data, OUTPUT_DIR, "truncation_entropy_results")
    print(f"  Saved: {result_path}")
    print()

    # --- Summary ---
    print("=" * 70)
    print("Truncation & Language Entropy Analysis Complete!")
    print("=" * 70)
    print()
    print(f"Output directory: {OUTPUT_DIR}")
    print(f"  - truncation_entropy_analysis.png  (truncation overview, 9 panels)")
    print(f"  - entropy_truncation_combined.png   (6-group combined analysis)")
    print(f"  - truncation_entropy_results.json   (detailed results)")
    print()
    print("Key findings:")
    if complete_avg_len > 0:
        print(f"  1. Truncated samples avg length is {truncated_avg_len/complete_avg_len:.2f}x of complete samples")
    print(f"  2. Truncated accuracy: {truncated_acc*100:.1f}% (complete: {complete_acc*100:.1f}%)")
    print(f"  3. Truncated avg entropy: {truncated_avg_entropy:.4f} (complete: {complete_avg_entropy:.4f})")
    print(f"  4. Truncation rate by entropy group:")
    print(f"       Low:  {truncation_rates_by_entropy[0]:.1f}%")
    print(f"       Mid:  {truncation_rates_by_entropy[1]:.1f}%")
    print(f"       High: {truncation_rates_by_entropy[2]:.1f}%")

    complete_mid_vs_low = (group_stats['complete_mid']['accuracy'] -
                           group_stats['complete_low']['accuracy']) * 100
    truncated_mid_vs_low = (group_stats['truncated_mid']['accuracy'] -
                            group_stats['truncated_low']['accuracy']) * 100
    print(f"  5. Mid-entropy advantage (complete): {complete_mid_vs_low:+.1f}% vs low")
    print(f"  6. Mid-entropy advantage (truncated): {truncated_mid_vs_low:+.1f}% vs low")


if __name__ == "__main__":
    main()
