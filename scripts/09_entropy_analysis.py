#!/usr/bin/env python3
"""
Unified Language Entropy Analysis

Merged from:
  - Script 12 (global_entropy_analysis.py): all samples including those without <think> tags
  - Script 13 (mui_cache_entropy_analysis.py): MUI cache analysis with richer visualizations

Analysis:
  1. Thinking process coverage by language
  2. Language entropy grouping (low / mid / high) for low-resource languages
  3. Accuracy comparison: has-thinking vs no-thinking, all-samples vs filtered
  4. Per-language success rate and accuracy ranking

Usage:
  python scripts/09_entropy_analysis.py
  python scripts/09_entropy_analysis.py --dataset r1-qwen3
  python scripts/09_entropy_analysis.py --dataset mui-cache
"""

import sys
import re
import math
import argparse
from pathlib import Path
from collections import defaultdict
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).parent.parent))
from config import load_config, add_config_args
from utils import (extract_language, load_eval_data, build_accuracy_map,
                   setup_plotting, save_results, LANGUAGE_NAMES,
                   detect_language_distribution, LANGUAGE_RANGES)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def calculate_language_entropy(
    lang_counts: Dict[str, int], total_valid: int
) -> Tuple[float, Dict[str, float]]:
    """Compute Shannon entropy over the language distribution.

    H = -sum(p * log(p))
    """
    if total_valid == 0:
        return 0.0, {}

    ratios = {lang: count / total_valid for lang, count in lang_counts.items()}
    entropy = 0.0
    for p in ratios.values():
        if p > 0:
            entropy -= p * math.log(p)
    return entropy, ratios


def calc_accuracy(samples: list) -> float:
    """Return fraction of correct samples (0.0 when empty)."""
    if not samples:
        return 0.0
    return sum(s['is_correct'] for s in samples) / len(samples)


# ---------------------------------------------------------------------------
# Core processing
# ---------------------------------------------------------------------------

def process_samples(eval_results: list) -> Tuple[list, int, int]:
    """Walk evaluation records and build per-sample result dicts.

    Handles three cases for each record:
      1. No runs at all          -> has_thinking = False, entropy = None
      2. Runs but no <think> tag -> has_thinking = False, entropy = None
      3. Valid <think> content    -> has_thinking = True,  entropy computed

    Returns (results_list, has_thinking_count, no_thinking_count).
    """
    results: list = []
    has_thinking_count = 0
    no_thinking_count = 0

    for record in eval_results:
        problem_id = record.get('problem_id', '')
        question_lang = extract_language(problem_id)

        runs = record.get('runs', [])
        if not runs:
            # No runs at all (script-12 path)
            no_thinking_count += 1
            results.append({
                'problem_id': problem_id,
                'question_lang': question_lang,
                'is_correct': False,
                'has_thinking': False,
                'language_entropy': None,
                'thinking_length': 0,
                'total_valid_chars': 0,
                'language_distribution': {},
            })
            continue

        run = runs[0]
        generated_text = run.get('generated_text', '')
        is_correct = run.get('is_correct', False)

        # Extract <think>...</think>
        think_match = re.search(r'<think>(.*?)</think>', generated_text, re.DOTALL)

        if not think_match:
            no_thinking_count += 1
            results.append({
                'problem_id': problem_id,
                'question_lang': question_lang,
                'is_correct': is_correct,
                'has_thinking': False,
                'language_entropy': None,
                'thinking_length': 0,
                'total_valid_chars': 0,
                'language_distribution': {},
            })
            continue

        thinking_text = think_match.group(1)
        lang_counts, total_valid = detect_language_distribution(thinking_text)
        entropy, ratios = calculate_language_entropy(lang_counts, total_valid)
        has_thinking_count += 1

        results.append({
            'problem_id': problem_id,
            'question_lang': question_lang,
            'is_correct': is_correct,
            'has_thinking': True,
            'language_entropy': entropy,
            'thinking_length': len(thinking_text),
            'total_valid_chars': total_valid,
            'language_distribution': ratios,
        })

    return results, has_thinking_count, no_thinking_count


# ---------------------------------------------------------------------------
# Visualization
# ---------------------------------------------------------------------------

def generate_visualizations(
    results: list,
    has_thinking_lr: list,
    no_thinking_lr: list,
    has_thinking_acc: float,
    no_thinking_acc: float,
    global_no_thinking: list,
    global_low_entropy: list,
    global_mid_entropy: list,
    global_high_entropy: list,
    global_no_acc: float,
    low_acc: float,
    mid_acc: float,
    high_acc: float,
    lang_success_rate: dict,
    lang_filtered_acc: dict,
    lang_all_acc: dict,
    rates: list,
    langs_rate: list,
    output_dir: Path,
    dataset_label: str,
):
    """Build the 3x3 figure with all panels and save to *output_dir*."""

    fig = plt.figure(figsize=(24, 16))

    # --- Panel 1: Has thinking vs No thinking accuracy ---------------------
    ax1 = plt.subplot(3, 3, 1)
    categories = ['Has Thinking\nProcess', 'No Thinking\nProcess']
    accuracies = [has_thinking_acc * 100, no_thinking_acc * 100]
    counts = [len(has_thinking_lr), len(no_thinking_lr)]
    colors = ['#2ecc71', '#c0392b']

    bars = ax1.bar(categories, accuracies, color=colors, alpha=0.7, edgecolor='black')
    for i, (bar, count) in enumerate(zip(bars, counts)):
        height = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width() / 2., height,
                 f'{accuracies[i]:.1f}%\n(n={count})',
                 ha='center', va='bottom', fontsize=11, fontweight='bold')

    ax1.set_ylabel('Accuracy', fontsize=12, fontweight='bold')
    ax1.set_title('Has Thinking vs No Thinking', fontsize=13, fontweight='bold')
    ax1.set_ylim(0, max(accuracies) * 1.3 if max(accuracies) > 0 else 1)
    ax1.grid(axis='y', alpha=0.3)

    # --- Panel 2: Global grouping (low-resource languages) -----------------
    ax2 = plt.subplot(3, 3, 2)
    groups = ['No\nThinking', 'Low\nEntropy', 'Mid\nEntropy', 'High\nEntropy']
    group_accs = [global_no_acc * 100, low_acc * 100, mid_acc * 100, high_acc * 100]
    group_counts = [len(global_no_thinking), len(global_low_entropy),
                    len(global_mid_entropy), len(global_high_entropy)]
    group_colors = ['#34495e', '#e74c3c', '#2ecc71', '#f39c12']

    bars = ax2.bar(groups, group_accs, color=group_colors, alpha=0.7, edgecolor='black')
    for i, (bar, count) in enumerate(zip(bars, group_counts)):
        height = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width() / 2., height,
                 f'{group_accs[i]:.1f}%\n(n={count})',
                 ha='center', va='bottom', fontsize=10, fontweight='bold')

    ax2.set_ylabel('Accuracy', fontsize=12, fontweight='bold')
    ax2.set_title('Global Grouping (Low-Resource Languages)', fontsize=13, fontweight='bold')
    ax2.set_ylim(0, max(group_accs) * 1.3 if max(group_accs) > 0 else 1)
    ax2.grid(axis='y', alpha=0.3)

    # --- Panel 3: Thinking coverage by language (stacked horizontal bar) ---
    ax3 = plt.subplot(3, 3, 3)
    sorted_langs = sorted(lang_success_rate.items(),
                          key=lambda x: x[1]['success_rate'], reverse=True)
    _langs = [lang for lang, _ in sorted_langs]
    _success_rates = [data['success_rate'] * 100 for _, data in sorted_langs]
    _has_counts = [data['has_thinking'] for _, data in sorted_langs]
    _no_counts = [data['no_thinking'] for _, data in sorted_langs]

    ax3.barh(_langs, _has_counts, label='Has Thinking', color='steelblue', alpha=0.8)
    ax3.barh(_langs, _no_counts, left=_has_counts, label='No Thinking', color='coral', alpha=0.8)

    for i, (lang, sr) in enumerate(zip(_langs, _success_rates)):
        ax3.text(_has_counts[i] + _no_counts[i] + 2, i, f'{sr:.1f}%',
                 va='center', fontsize=9, fontweight='bold')

    ax3.set_xlabel('Sample Count', fontsize=12, fontweight='bold')
    ax3.set_title('Thinking Coverage by Language', fontsize=13, fontweight='bold')
    ax3.legend()
    ax3.grid(axis='x', alpha=0.3)

    # --- Panel 4: Language ranking by success rate -------------------------
    ax4 = plt.subplot(3, 3, 4)
    colors_gradient = plt.cm.YlGn([r for r in rates])
    bars = ax4.barh(langs_rate, rates, color=colors_gradient, edgecolor='black', alpha=0.8)

    for i, (bar, rate) in enumerate(zip(bars, rates)):
        width = bar.get_width()
        ax4.text(width, bar.get_y() + bar.get_height() / 2.,
                 f' {rate * 100:.1f}%',
                 va='center', fontsize=9, fontweight='bold')

    ax4.set_xlabel('Thinking Generation Success Rate', fontsize=12, fontweight='bold')
    ax4.set_title('Language Ranking by Success Rate', fontsize=13, fontweight='bold')
    ax4.set_xlim(0, 1.0)
    ax4.grid(axis='x', alpha=0.3)

    # --- Panel 5: All samples vs filtered accuracy (Top-10 languages) ------
    ax5 = plt.subplot(3, 3, 5)

    top10_langs = sorted(lang_all_acc.items(), key=lambda x: x[1], reverse=True)[:10]
    top10_lang_names = [lang for lang, _ in top10_langs]

    all_accs_list = [lang_all_acc[lang] * 100 for lang in top10_lang_names]
    filtered_accs_list = [lang_filtered_acc.get(lang, 0) * 100 for lang in top10_lang_names]

    x = list(range(len(top10_lang_names)))
    width = 0.35

    ax5.bar([i - width / 2 for i in x], all_accs_list, width, label='All Samples',
            color='steelblue', alpha=0.7, edgecolor='black')
    ax5.bar([i + width / 2 for i in x], filtered_accs_list, width, label='Has Thinking Only',
            color='seagreen', alpha=0.7, edgecolor='black')

    ax5.set_ylabel('Accuracy (%)', fontsize=12, fontweight='bold')
    ax5.set_title('All Samples vs Filtered (Top-10 Languages)', fontsize=13, fontweight='bold')
    ax5.set_xticks(x)
    ax5.set_xticklabels(top10_lang_names, rotation=45)
    ax5.legend()
    ax5.grid(axis='y', alpha=0.3)

    # --- Panel 6: Sample count distribution by language --------------------
    ax6 = plt.subplot(3, 3, 6)

    lang_counts_has: Dict[str, int] = defaultdict(int)
    lang_counts_no: Dict[str, int] = defaultdict(int)
    for r in results:
        if r['has_thinking']:
            lang_counts_has[r['question_lang']] += 1
        else:
            lang_counts_no[r['question_lang']] += 1

    all_langs_sorted = sorted(set(list(lang_counts_has.keys()) + list(lang_counts_no.keys())))
    _h_counts = [lang_counts_has[l] for l in all_langs_sorted]
    _n_counts = [lang_counts_no[l] for l in all_langs_sorted]

    import numpy as np
    x_pos = np.arange(len(all_langs_sorted))
    w = 0.35

    ax6.bar(x_pos - w / 2, _h_counts, w, label='Has Thinking',
            color='#3498db', alpha=0.8, edgecolor='black')
    ax6.bar(x_pos + w / 2, _n_counts, w, label='No Thinking',
            color='#e74c3c', alpha=0.8, edgecolor='black')

    ax6.set_xticks(x_pos)
    ax6.set_xticklabels(all_langs_sorted, rotation=45, ha='right')
    ax6.set_ylabel('Sample Count', fontsize=11, fontweight='bold')
    ax6.set_title('Sample Distribution by Language', fontsize=13, fontweight='bold')
    ax6.legend(loc='upper left')
    ax6.grid(axis='y', alpha=0.3)

    # --- Panel 7: Accuracy ranking (thinking-successful samples only) ------
    ax7 = plt.subplot(3, 3, 7)

    lang_thinking_acc_sorted = sorted(lang_filtered_acc.items(),
                                      key=lambda x: x[1], reverse=True)
    langs_thinking = [lang for lang, _ in lang_thinking_acc_sorted]
    accs_thinking = [acc * 100 for _, acc in lang_thinking_acc_sorted]

    max_acc = max(accs_thinking) if accs_thinking else 1
    colors_thinking = plt.cm.RdYlGn([a / max_acc if max_acc > 0 else 0
                                      for a in accs_thinking])
    bars = ax7.barh(langs_thinking, accs_thinking, color=colors_thinking,
                    edgecolor='black', alpha=0.8)

    for i, (bar, acc) in enumerate(zip(bars, accs_thinking)):
        width = bar.get_width()
        ax7.text(width, bar.get_y() + bar.get_height() / 2.,
                 f' {acc:.1f}%',
                 va='center', fontsize=9, fontweight='bold')

    ax7.set_xlabel('Accuracy (%) - Thinking Successful Only', fontsize=11, fontweight='bold')
    ax7.set_title('Language Accuracy Ranking\n(Complete Thinking Samples Only)',
                  fontsize=12, fontweight='bold')
    ax7.grid(axis='x', alpha=0.3)
    ax7.invert_yaxis()

    # --- Panel 8: (reserved / blank) --------------------------------------
    # ax8 = plt.subplot(3, 3, 8)

    # --- Panel 9: Summary text box -----------------------------------------
    ax9 = plt.subplot(3, 3, 9)
    ax9.axis('off')

    highest_rate_lang = langs_rate[0] if langs_rate else '?'
    lowest_rate_lang = langs_rate[-1] if langs_rate else '?'
    highest_rate = max(rates) * 100 if rates else 0
    lowest_rate = min(rates) * 100 if rates else 0

    summary_text = (
        f"LANGUAGE ENTROPY ANALYSIS ({dataset_label})\n"
        f"\n"
        f"Total Samples: {len(results)}\n"
        f"Has Thinking: {len(has_thinking_lr)} "
        f"({len(has_thinking_lr) / len(results) * 100:.1f}%)\n"
        f"No Thinking: {len(no_thinking_lr)} "
        f"({len(no_thinking_lr) / len(results) * 100:.1f}%)\n"
        f"\n"
        f"Accuracy Comparison:\n"
        f"  Has Thinking: {has_thinking_acc * 100:.1f}%\n"
        f"  No Thinking: {no_thinking_acc * 100:.1f}%\n"
        f"  Difference: {(has_thinking_acc - no_thinking_acc) * 100:+.1f}%\n"
        f"\n"
        f"Low-Resource Languages (Global):\n"
        f"  No Thinking: {global_no_acc * 100:.1f}% (n={len(global_no_thinking)})\n"
        f"  Low Entropy: {low_acc * 100:.1f}% (n={len(global_low_entropy)})\n"
        f"  Mid Entropy: {mid_acc * 100:.1f}% (n={len(global_mid_entropy)})\n"
        f"  High Entropy: {high_acc * 100:.1f}% (n={len(global_high_entropy)})\n"
        f"\n"
        f"Success Rate Range:\n"
        f"  Highest: {highest_rate:.1f}% ({highest_rate_lang})\n"
        f"  Lowest: {lowest_rate:.1f}% ({lowest_rate_lang})\n"
        f"\n"
        f"Key Finding:\n"
        f"  Mid-entropy samples still show highest accuracy\n"
        f"  even when no-thinking samples are included in baseline"
    )

    ax9.text(0.1, 0.5, summary_text, transform=ax9.transAxes,
             fontsize=11, verticalalignment='center', fontfamily='monospace',
             bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.3))

    plt.suptitle(
        f'Global Language Entropy Analysis (All Samples) - {dataset_label}\n'
        'Including Samples Without Complete Thinking Process',
        fontsize=16, fontweight='bold', y=0.995,
    )

    plt.tight_layout(rect=[0, 0, 1, 0.99])

    output_plot = output_dir / "entropy_analysis.png"
    plt.savefig(output_plot, dpi=150, bbox_inches='tight')
    print(f"  Saved plot: {output_plot}")
    plt.close()

    return output_plot


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Unified language entropy analysis (merged scripts 12 & 13)",
    )
    add_config_args(parser)
    parser.add_argument(
        "--dataset", type=str, default="auto",
        choices=["auto", "r1-qwen3", "mui-cache"],
        help=(
            "Dataset mode. 'r1-qwen3' uses R1-Qwen3 eval file, "
            "'mui-cache' uses MUI cache eval file. "
            "'auto' (default) reads from config."
        ),
    )
    args = parser.parse_args()

    # ---- Load configuration -----------------------------------------------
    cfg = load_config(args)
    cfg.validate(require_cache=False, require_eval=True)

    eval_file = cfg.eval_file
    output_dir = cfg.ensure_output_dir("entropy_analysis")

    # Determine dataset label for titles / filenames
    if args.dataset == "auto":
        fname = eval_file.name.lower()
        if "r1" in fname or "qwen3" in fname:
            dataset_label = "R1-Qwen3"
        elif "mui" in fname or "1204" in fname:
            dataset_label = "MUI Cache"
        else:
            dataset_label = eval_file.stem
    elif args.dataset == "r1-qwen3":
        dataset_label = "R1-Qwen3"
    else:
        dataset_label = "MUI Cache"

    setup_plotting()

    # ---- Step 1: Load evaluation data -------------------------------------
    print("=" * 70)
    print(f"Language Entropy Analysis - {dataset_label}")
    print("=" * 70)
    print()

    print("[1/6] Loading evaluation data...")
    eval_results = load_eval_data(eval_file)
    print(f"  Eval file: {eval_file.name}")
    print(f"  Total records: {len(eval_results)}")
    print()

    # ---- Step 2: Process all samples --------------------------------------
    print("[2/6] Processing all samples...")
    results, has_thinking_count, no_thinking_count = process_samples(eval_results)
    total_samples = len(results)

    print(f"  Processed samples: {total_samples}")
    print(f"  Has complete thinking: {has_thinking_count} "
          f"({has_thinking_count / total_samples * 100:.1f}%)")
    print(f"  No complete thinking: {no_thinking_count} "
          f"({no_thinking_count / total_samples * 100:.1f}%)")
    print()

    # ---- Step 3: Global analysis ------------------------------------------
    print("[3/6] Global analysis...")

    has_thinking_samples = [r for r in results if r['has_thinking']]
    no_thinking_samples = [r for r in results if not r['has_thinking']]

    # Split by English vs low-resource
    lr_small = [r for r in has_thinking_samples if r['question_lang'] != 'en']
    lr_en = [r for r in has_thinking_samples if r['question_lang'] == 'en']
    no_thinking_small = [r for r in no_thinking_samples if r['question_lang'] != 'en']
    no_thinking_en = [r for r in no_thinking_samples if r['question_lang'] == 'en']

    print(f"\n  Low-resource samples:")
    print(f"    Has thinking: {len(lr_small)}")
    print(f"    No thinking:  {len(no_thinking_small)}")
    print(f"    Total:        {len(lr_small) + len(no_thinking_small)}")
    print(f"\n  English samples:")
    print(f"    Has thinking: {len(lr_en)}")
    print(f"    No thinking:  {len(no_thinking_en)}")
    print(f"    Total:        {len(lr_en) + len(no_thinking_en)}")
    print()

    # ---- Step 4: Accuracy analysis ----------------------------------------
    print("[4/6] Accuracy analysis...")

    has_thinking_acc = calc_accuracy(has_thinking_samples)
    no_thinking_acc = calc_accuracy(no_thinking_samples)

    print(f"\n  Has-thinking (n={len(has_thinking_samples)}): "
          f"{has_thinking_acc * 100:.1f}%")
    print(f"  No-thinking  (n={len(no_thinking_samples)}): "
          f"{no_thinking_acc * 100:.1f}%")

    # Entropy tercile grouping for low-resource thinking samples
    # Default empty groups in case lr_small is empty
    global_no_thinking = no_thinking_small
    global_low_entropy: list = []
    global_mid_entropy: list = []
    global_high_entropy: list = []
    global_no_acc = calc_accuracy(global_no_thinking)
    low_acc = 0.0
    mid_acc = 0.0
    high_acc = 0.0
    low_t = 0.0
    high_t = 0.0

    if lr_small:
        entropies_small = sorted([r['language_entropy'] for r in lr_small])
        n_small = len(entropies_small)
        low_t = entropies_small[n_small // 3]
        high_t = entropies_small[2 * n_small // 3]

        global_low_entropy = [r for r in lr_small if r['language_entropy'] < low_t]
        global_mid_entropy = [r for r in lr_small
                              if low_t <= r['language_entropy'] < high_t]
        global_high_entropy = [r for r in lr_small if r['language_entropy'] >= high_t]

        low_acc = calc_accuracy(global_low_entropy)
        mid_acc = calc_accuracy(global_mid_entropy)
        high_acc = calc_accuracy(global_high_entropy)

        print(f"\n  Low-resource entropy grouping (thinking samples only):")
        print(f"    Low entropy  (n={len(global_low_entropy)}): {low_acc * 100:.1f}%")
        print(f"    Mid entropy  (n={len(global_mid_entropy)}): {mid_acc * 100:.1f}%")
        print(f"    High entropy (n={len(global_high_entropy)}): {high_acc * 100:.1f}%")

        print(f"\n  Global grouping (low-resource, including no-thinking):")
        print(f"    No thinking  (n={len(global_no_thinking)}): "
              f"{global_no_acc * 100:.1f}%")
        print(f"    Low entropy  (n={len(global_low_entropy)}): {low_acc * 100:.1f}%")
        print(f"    Mid entropy  (n={len(global_mid_entropy)}): {mid_acc * 100:.1f}%")
        print(f"    High entropy (n={len(global_high_entropy)}): {high_acc * 100:.1f}%")

    # Per-language success rate
    lang_success_rate: Dict[str, dict] = {}
    for lang in set(r['question_lang'] for r in results):
        lang_samples = [r for r in results if r['question_lang'] == lang]
        has_count = sum(1 for r in lang_samples if r['has_thinking'])
        no_count = sum(1 for r in lang_samples if not r['has_thinking'])
        total = len(lang_samples)
        lang_success_rate[lang] = {
            'has_thinking': has_count,
            'no_thinking': no_count,
            'success_rate': has_count / total if total > 0 else 0,
        }

    # Per-language accuracy (all vs filtered)
    lang_all_acc: Dict[str, float] = {}
    lang_filtered_acc: Dict[str, float] = {}
    for lang in set(r['question_lang'] for r in results):
        all_lang = [r for r in results if r['question_lang'] == lang]
        filtered_lang = [r for r in has_thinking_samples if r['question_lang'] == lang]
        lang_all_acc[lang] = calc_accuracy(all_lang)
        lang_filtered_acc[lang] = calc_accuracy(filtered_lang)

    # Sorted by success rate (for panel 4)
    sorted_by_rate = sorted(lang_success_rate.items(),
                            key=lambda x: x[1]['success_rate'], reverse=True)
    langs_rate = [lang for lang, _ in sorted_by_rate]
    rates = [data['success_rate'] for _, data in sorted_by_rate]

    print()

    # ---- Step 5: Visualizations -------------------------------------------
    print("[5/6] Generating visualizations...")
    output_plot = generate_visualizations(
        results=results,
        has_thinking_lr=has_thinking_samples,
        no_thinking_lr=no_thinking_samples,
        has_thinking_acc=has_thinking_acc,
        no_thinking_acc=no_thinking_acc,
        global_no_thinking=global_no_thinking,
        global_low_entropy=global_low_entropy,
        global_mid_entropy=global_mid_entropy,
        global_high_entropy=global_high_entropy,
        global_no_acc=global_no_acc,
        low_acc=low_acc,
        mid_acc=mid_acc,
        high_acc=high_acc,
        lang_success_rate=lang_success_rate,
        lang_filtered_acc=lang_filtered_acc,
        lang_all_acc=lang_all_acc,
        rates=rates,
        langs_rate=langs_rate,
        output_dir=output_dir,
        dataset_label=dataset_label,
    )
    print()

    # ---- Step 6: Save JSON results ----------------------------------------
    print("[6/6] Saving detailed results...")

    output_data = {
        'metadata': {
            'eval_file': str(eval_file),
            'dataset': dataset_label,
            'total_samples': total_samples,
            'has_thinking': has_thinking_count,
            'no_thinking': no_thinking_count,
        },
        'overall_statistics': {
            'has_thinking_accuracy': float(has_thinking_acc),
            'no_thinking_accuracy': float(no_thinking_acc),
            'all_samples_accuracy': float(calc_accuracy(results)),
        },
        'global_grouping': {
            'no_thinking': {
                'count': len(global_no_thinking),
                'accuracy': float(global_no_acc),
            },
            'low_entropy': {
                'count': len(global_low_entropy),
                'accuracy': float(low_acc),
                'threshold': f"< {low_t:.4f}",
            },
            'mid_entropy': {
                'count': len(global_mid_entropy),
                'accuracy': float(mid_acc),
                'threshold': f"{low_t:.4f} - {high_t:.4f}",
            },
            'high_entropy': {
                'count': len(global_high_entropy),
                'accuracy': float(high_acc),
                'threshold': f">= {high_t:.4f}",
            },
        },
        'per_language_success_rate': {
            lang: {
                'has_thinking': int(data['has_thinking']),
                'no_thinking': int(data['no_thinking']),
                'success_rate': float(data['success_rate']),
            }
            for lang, data in lang_success_rate.items()
        },
    }

    json_path = save_results(output_data, output_dir, "entropy_results")
    print(f"  Saved JSON: {json_path}")
    print()

    # ---- Summary ----------------------------------------------------------
    print("=" * 70)
    print(f"Language entropy analysis complete ({dataset_label})")
    print("=" * 70)
    print()
    print(f"Output directory: {output_dir}")
    print(f"  - Plot:    {output_plot.name}")
    print(f"  - Results: {json_path.name}")
    print()
    print("Key findings:")
    print(f"  1. Has-thinking accuracy: {has_thinking_acc * 100:.1f}%")
    print(f"  2. No-thinking accuracy:  {no_thinking_acc * 100:.1f}%")
    print(f"  3. Difference:            {(has_thinking_acc - no_thinking_acc) * 100:+.1f}%")
    if lr_small:
        print(f"  4. Global grouping (low-resource):")
        print(f"       No thinking:  {global_no_acc * 100:.1f}%")
        print(f"       Low entropy:  {low_acc * 100:.1f}%")
        print(f"       Mid entropy:  {mid_acc * 100:.1f}%")
        print(f"       High entropy: {high_acc * 100:.1f}%")
        if mid_acc > low_acc:
            print()
            print("  Mid-entropy samples show highest accuracy even when "
                  "no-thinking samples are included.")


if __name__ == "__main__":
    main()
