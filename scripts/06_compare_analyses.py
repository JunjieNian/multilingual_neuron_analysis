#!/usr/bin/env python3
"""
Compare two multilingual accuracy analyses.

Compares:
1. Script 01 (basic language-accuracy statistics)
2. Scripts 07-08 (Code-Switch analysis)

Produces scatter plots, bar charts, ranking changes, script-type
comparisons, and a detailed JSON report.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

sys.path.insert(0, str(Path(__file__).parent.parent))
from config import load_config, add_config_args
from utils import (extract_language, extract_problem_number, load_meta,
                   load_eval_data, build_accuracy_map, setup_plotting, save_results)


def main():
    parser = argparse.ArgumentParser(
        description="Compare two multilingual accuracy analyses")
    add_config_args(parser)
    # Provide defaults so load_config does not fail when cache/eval are unused
    parser.set_defaults(cache_root=".", eval_file=".")
    args = parser.parse_args()

    cfg = load_config(args)
    cfg.validate(require_cache=False, require_eval=False)
    output_dir = cfg.ensure_output_dir("analysis_comparison")

    print("=" * 70)
    print("Two Multilingual Accuracy Analyses Comparison")
    print("=" * 70)

    # 1. Load data
    print("\n[1/4] Loading analysis results...")
    analysis1_file = cfg.output_dir / "language_accuracy" / "accuracy_by_language.json"
    analysis2_file = cfg.output_dir / "codeswitch_analysis" / "codeswitch_analysis_results.json"

    with open(analysis1_file, 'r') as f:
        analysis1 = json.load(f)

    with open(analysis2_file, 'r') as f:
        analysis2 = json.load(f)

    print(f"  Analysis 1: {analysis1_file.name}")
    print(f"  - Source: eval_polymath-top_FLASH_ATTN_20251204_062353.json")
    print(f"  - Total samples: {analysis1['total_samples']}")

    print(f"\n  Analysis 2: {analysis2_file.name}")
    print(f"  - Source: eval_polymath-top_FLASH_ATTN_20251205_024128_no_logprobs.json")
    print(f"  - Total samples: {analysis2['overall_stats']['total_samples']}")

    # 2. Extract language accuracy data
    print("\n[2/4] Extracting and comparing accuracy...")

    # From analysis 1
    langs1 = list(analysis1['language_stats'].keys())
    acc1 = {lang: analysis1['language_stats'][lang]['accuracy'] for lang in langs1}
    count1 = {lang: analysis1['language_stats'][lang]['count'] for lang in langs1}

    # From analysis 2
    acc2 = {}
    count2 = {}
    for lang, stats in analysis2['per_language_stats'].items():
        acc2[lang] = stats['accuracy']
        count2[lang] = stats['total']

    # Common languages
    common_langs = sorted(set(acc1.keys()) & set(acc2.keys()))
    print(f"\n  Common languages: {len(common_langs)}")

    # Compute differences
    acc_diff = {lang: acc2.get(lang, 0) - acc1.get(lang, 0) for lang in common_langs}
    count_diff = {lang: count2.get(lang, 0) - count1.get(lang, 0) for lang in common_langs}

    # Sort by analysis 1 accuracy
    langs_sorted = sorted(common_langs, key=lambda x: acc1[x], reverse=True)

    # Statistics
    print(f"\n  Accuracy difference statistics:")
    print(f"  Mean difference: {np.mean(list(acc_diff.values())):.1%}")
    print(f"  Largest drop: {min(acc_diff.values()):.1%} ({min(acc_diff, key=acc_diff.get)})")
    print(f"  Smallest drop: {max(acc_diff.values()):.1%} ({max(acc_diff, key=acc_diff.get)})")

    # Detailed comparison table
    print(f"\n{'Language':<6} {'Analysis 1 Acc':>14} {'Analysis 2 Acc':>14} {'Diff':>10} {'Count Diff':>12}")
    print("-" * 70)
    for lang in langs_sorted:
        print(f"{lang:<6} {acc1[lang]:>13.1%} {acc2.get(lang, 0):>13.1%} "
              f"{acc_diff[lang]:>9.1%} {count_diff[lang]:>12}")

    # 3. Generate visualizations
    print("\n[3/4] Generating visualizations...")

    # Define Latin vs non-Latin script groups
    latin_script_langs = {'en', 'es', 'fr', 'de', 'it', 'pt', 'id', 'ms', 'sw', 'vi'}
    non_latin_langs = {'ar', 'bn', 'ja', 'ko', 'ru', 'te', 'th', 'zh'}

    def get_lang_type(lang):
        if lang in latin_script_langs:
            return 'Latin'
        elif lang in non_latin_langs:
            return 'Non-Latin'
        else:
            return 'Other'

    # Color mapping
    colors_by_type = {
        'Latin': '#3498db',      # Blue
        'Non-Latin': '#e74c3c',  # Red
        'Other': '#95a5a6'       # Grey
    }

    fig = plt.figure(figsize=(20, 12))

    # ============ Chart 1: Accuracy comparison scatter plot ============
    ax1 = plt.subplot(2, 3, 1)

    for lang in common_langs:
        lang_type = get_lang_type(lang)
        color = colors_by_type[lang_type]
        ax1.scatter(acc1[lang], acc2.get(lang, 0),
                    color=color, alpha=0.7, s=100, edgecolors='black', linewidth=1)
        ax1.text(acc1[lang], acc2.get(lang, 0), f' {lang}',
                 fontsize=8, va='center')

    # Diagonal y=x
    max_acc = max(max(acc1.values()), max(acc2.values()))
    ax1.plot([0, max_acc], [0, max_acc], 'k--', alpha=0.3, linewidth=2, label='y=x (Equal)')

    ax1.set_xlabel('Analysis 1 Accuracy (Dec 4)', fontsize=12, fontweight='bold')
    ax1.set_ylabel('Analysis 2 Accuracy (Dec 5)', fontsize=12, fontweight='bold')
    ax1.set_title('Accuracy Comparison Scatter Plot', fontsize=14, fontweight='bold')
    ax1.grid(True, alpha=0.3)
    ax1.legend(loc='upper left')

    # Add legend (language type)
    legend_elements = [Patch(facecolor=colors_by_type['Latin'], label='Latin Script'),
                       Patch(facecolor=colors_by_type['Non-Latin'], label='Non-Latin Script')]
    ax1.legend(handles=legend_elements, loc='lower right', fontsize=9)

    # ============ Chart 2: Accuracy difference bar chart ============
    ax2 = plt.subplot(2, 3, 2)

    # Sort by difference
    langs_by_diff = sorted(common_langs, key=lambda x: acc_diff[x], reverse=True)
    x_pos = np.arange(len(langs_by_diff))
    diffs = [acc_diff[lang] for lang in langs_by_diff]
    bar_colors = [colors_by_type[get_lang_type(lang)] for lang in langs_by_diff]

    bars = ax2.barh(x_pos, diffs, color=bar_colors, alpha=0.7, edgecolor='black', linewidth=1)
    ax2.set_yticks(x_pos)
    ax2.set_yticklabels(langs_by_diff)
    ax2.set_xlabel('Accuracy Difference (Analysis 2 - Analysis 1)', fontsize=11, fontweight='bold')
    ax2.set_title('Accuracy Changes by Language', fontsize=14, fontweight='bold')
    ax2.axvline(x=0, color='black', linestyle='--', linewidth=2, alpha=0.5)
    ax2.grid(True, alpha=0.3, axis='x')
    ax2.invert_yaxis()

    # Annotate values
    for i, (lang, diff) in enumerate(zip(langs_by_diff, diffs)):
        ax2.text(diff - 0.01 if diff < 0 else diff + 0.01, i,
                 f'{diff:.1%}', va='center',
                 ha='right' if diff < 0 else 'left', fontsize=8, fontweight='bold')

    # ============ Chart 3: Sample count comparison ============
    ax3 = plt.subplot(2, 3, 3)

    langs_by_count_diff = sorted(common_langs, key=lambda x: count_diff[x], reverse=False)
    x_pos = np.arange(len(langs_by_count_diff))
    counts1_arr = [count1[lang] for lang in langs_by_count_diff]
    counts2_arr = [count2[lang] for lang in langs_by_count_diff]

    width = 0.35
    ax3.barh(x_pos - width/2, counts1_arr, width, label='Analysis 1 (Dec 4)',
             color='#3498db', alpha=0.7, edgecolor='black')
    ax3.barh(x_pos + width/2, counts2_arr, width, label='Analysis 2 (Dec 5)',
             color='#e74c3c', alpha=0.7, edgecolor='black')

    ax3.set_yticks(x_pos)
    ax3.set_yticklabels(langs_by_count_diff)
    ax3.set_xlabel('Sample Count', fontsize=11, fontweight='bold')
    ax3.set_title('Sample Distribution Comparison', fontsize=14, fontweight='bold')
    ax3.legend(loc='lower right')
    ax3.grid(True, alpha=0.3, axis='x')
    ax3.invert_yaxis()

    # Annotate differences
    for i, lang in enumerate(langs_by_count_diff):
        diff = count_diff[lang]
        if diff != 0:
            ax3.text(max(counts1_arr[i], counts2_arr[i]) + 2, i,
                     f'{diff:+d}', va='center', fontsize=8,
                     color='red' if diff < 0 else 'green', fontweight='bold')

    # ============ Chart 4: Ranking changes ============
    ax4 = plt.subplot(2, 3, 4)

    # Compute rankings
    rank1 = {lang: i+1 for i, lang in enumerate(sorted(common_langs, key=lambda x: acc1[x], reverse=True))}
    rank2 = {lang: i+1 for i, lang in enumerate(sorted(common_langs, key=lambda x: acc2.get(x, 0), reverse=True))}

    rank_changes = {lang: rank2[lang] - rank1[lang] for lang in common_langs}
    langs_by_rank_change = sorted(common_langs, key=lambda x: rank_changes[x], reverse=True)

    x_pos = np.arange(len(langs_by_rank_change))
    changes = [rank_changes[lang] for lang in langs_by_rank_change]
    bar_colors_rank = ['green' if c < 0 else 'red' if c > 0 else 'gray' for c in changes]

    ax4.barh(x_pos, changes, color=bar_colors_rank, alpha=0.7, edgecolor='black', linewidth=1)
    ax4.set_yticks(x_pos)
    ax4.set_yticklabels(langs_by_rank_change)
    ax4.set_xlabel('Rank Change (Positive = Worse)', fontsize=11, fontweight='bold')
    ax4.set_title('Language Ranking Changes', fontsize=14, fontweight='bold')
    ax4.axvline(x=0, color='black', linestyle='--', linewidth=2, alpha=0.5)
    ax4.grid(True, alpha=0.3, axis='x')
    ax4.invert_yaxis()

    # Annotate
    for i, (lang, change) in enumerate(zip(langs_by_rank_change, changes)):
        if change != 0:
            ax4.text(change + 0.3 if change > 0 else change - 0.3, i,
                     f'{change:+d}', va='center', ha='left' if change > 0 else 'right',
                     fontsize=8, fontweight='bold')

    # ============ Chart 5: Latin vs non-Latin comparison ============
    ax5 = plt.subplot(2, 3, 5)

    # Group statistics
    latin_acc1 = np.mean([acc1[lang] for lang in common_langs if get_lang_type(lang) == 'Latin'])
    latin_acc2 = np.mean([acc2[lang] for lang in common_langs if get_lang_type(lang) == 'Latin'])
    nonlatin_acc1 = np.mean([acc1[lang] for lang in common_langs if get_lang_type(lang) == 'Non-Latin'])
    nonlatin_acc2 = np.mean([acc2[lang] for lang in common_langs if get_lang_type(lang) == 'Non-Latin'])

    categories = ['Latin\nScript', 'Non-Latin\nScript']
    analysis1_means = [latin_acc1, nonlatin_acc1]
    analysis2_means = [latin_acc2, nonlatin_acc2]

    x_pos = np.arange(len(categories))
    width = 0.35

    bars1 = ax5.bar(x_pos - width/2, analysis1_means, width, label='Analysis 1 (Dec 4)',
                    color='#3498db', alpha=0.7, edgecolor='black', linewidth=2)
    bars2 = ax5.bar(x_pos + width/2, analysis2_means, width, label='Analysis 2 (Dec 5)',
                    color='#e74c3c', alpha=0.7, edgecolor='black', linewidth=2)

    ax5.set_ylabel('Average Accuracy', fontsize=11, fontweight='bold')
    ax5.set_title('Script Type Comparison', fontsize=14, fontweight='bold')
    ax5.set_xticks(x_pos)
    ax5.set_xticklabels(categories)
    ax5.legend()
    ax5.grid(True, alpha=0.3, axis='y')

    # Annotate values
    for i, (v1, v2) in enumerate(zip(analysis1_means, analysis2_means)):
        ax5.text(i - width/2, v1 + 0.005, f'{v1:.1%}', ha='center', va='bottom', fontsize=10, fontweight='bold')
        ax5.text(i + width/2, v2 + 0.005, f'{v2:.1%}', ha='center', va='bottom', fontsize=10, fontweight='bold')

    # ============ Chart 6: Key statistics text panel ============
    ax6 = plt.subplot(2, 3, 6)
    ax6.axis('off')

    # Prepare text
    stats_text = f"""
KEY STATISTICS COMPARISON

Overall Accuracy:
  Analysis 1 (Dec 4):  {np.mean(list(acc1.values())):.1%}
  Analysis 2 (Dec 5):  {np.mean(list(acc2.values())):.1%}
  Difference:          {np.mean(list(acc2.values())) - np.mean(list(acc1.values())):.1%}

English Performance:
  Analysis 1: {acc1.get('en', 0):.1%} (Rank #{rank1.get('en', 'N/A')})
  Analysis 2: {acc2.get('en', 0):.1%} (Rank #{rank2.get('en', 'N/A')})

Top Language:
  Analysis 1: {max(acc1, key=acc1.get)} ({acc1[max(acc1, key=acc1.get)]:.1%})
  Analysis 2: {max(acc2, key=acc2.get)} ({acc2[max(acc2, key=acc2.get)]:.1%})

Bottom Language:
  Analysis 1: {min(acc1, key=acc1.get)} ({acc1[min(acc1, key=acc1.get)]:.1%})
  Analysis 2: {min(acc2, key=acc2.get)} ({acc2[min(acc2, key=acc2.get)]:.1%})

Biggest Drop:
  {min(acc_diff, key=acc_diff.get)}: {acc_diff[min(acc_diff, key=acc_diff.get)]:.1%}

Sample Distribution:
  Analysis 1: Balanced (125 per language)
  Analysis 2: Unbalanced (60-108 range)

Key Differences:
  - Different eval files (Dec 4 vs Dec 5)
  - Different model/config (no_logprobs)
  - Overall accuracy -8 percentage points
  - English became #1 (was #13)
  - Korean dropped from #1 to #16
"""

    ax6.text(0.05, 0.95, stats_text, transform=ax6.transAxes,
             fontsize=10, verticalalignment='top', fontfamily='monospace',
             bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.3))

    plt.suptitle('Multilingual Accuracy Analysis Comparison\nDec 4 vs Dec 5 Evaluation Results',
                 fontsize=16, fontweight='bold', y=0.98)

    plt.tight_layout(rect=[0, 0, 1, 0.96])

    # Save
    output_file = output_dir / "comparison_visualization.png"
    plt.savefig(output_file, dpi=150, bbox_inches='tight')
    print(f"\n  Saved visualization: {output_file}")

    plt.close()

    # 4. Generate detailed comparison JSON
    print("\n[4/4] Generating detailed comparison data...")

    comparison_data = {
        "metadata": {
            "analysis1_file": str(analysis1_file),
            "analysis2_file": str(analysis2_file),
            "analysis1_source": "eval_polymath-top_FLASH_ATTN_20251204_062353.json",
            "analysis2_source": "eval_polymath-top_FLASH_ATTN_20251205_024128_no_logprobs.json",
            "common_languages": len(common_langs)
        },
        "overall_comparison": {
            "analysis1_mean_accuracy": float(np.mean(list(acc1.values()))),
            "analysis2_mean_accuracy": float(np.mean(list(acc2.values()))),
            "mean_difference": float(np.mean(list(acc2.values())) - np.mean(list(acc1.values()))),
            "latin_script_mean_diff": float(latin_acc2 - latin_acc1),
            "non_latin_script_mean_diff": float(nonlatin_acc2 - nonlatin_acc1)
        },
        "per_language_comparison": {}
    }

    for lang in common_langs:
        comparison_data["per_language_comparison"][lang] = {
            "analysis1": {
                "accuracy": float(acc1[lang]),
                "rank": rank1[lang],
                "sample_count": count1[lang]
            },
            "analysis2": {
                "accuracy": float(acc2.get(lang, 0)),
                "rank": rank2[lang],
                "sample_count": count2.get(lang, 0)
            },
            "differences": {
                "accuracy_diff": float(acc_diff[lang]),
                "rank_change": rank_changes[lang],
                "sample_count_diff": count_diff[lang]
            },
            "script_type": get_lang_type(lang)
        }

    result_path = save_results(comparison_data, output_dir, "detailed_comparison")
    print(f"  Saved detailed data: {result_path}")

    print("\n" + "=" * 70)
    print("Comparison analysis complete!")
    print("=" * 70)
    print(f"\nOutput directory: {output_dir}")
    print(f"  - Visualization: {output_file.name}")
    print(f"  - Detailed data: detailed_comparison.json")

    print("\nKey findings:")
    print(f"  1. Overall accuracy change: {np.mean(list(acc2.values())) - np.mean(list(acc1.values())):.1%}")
    print(f"  2. English ranking change: #{rank1.get('en')} -> #{rank2.get('en')}")
    print(f"  3. Largest drop language: {min(acc_diff, key=acc_diff.get)} ({acc_diff[min(acc_diff, key=acc_diff.get)]:.1%})")
    print(f"  4. Sample distribution: balanced -> unbalanced")


if __name__ == "__main__":
    main()
