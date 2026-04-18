#!/usr/bin/env python3
"""
Generate comprehensive comparison visualization for all 13 selectors.

Combines results from the existing 8 selectors and 5 novel selectors,
producing charts, statistics, and a correlation analysis.
"""

import argparse
import json
import sys
from pathlib import Path
from collections import defaultdict

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

sys.path.insert(0, str(Path(__file__).parent.parent))
from config import load_config, add_config_args
from utils import (extract_language, extract_problem_number, load_meta,
                   load_eval_data, build_accuracy_map, setup_plotting, save_results)


def main():
    parser = argparse.ArgumentParser(
        description="Generate comprehensive comparison of all selectors")
    add_config_args(parser)
    # Provide defaults so load_config does not fail when cache/eval are unused
    parser.set_defaults(cache_root=".", eval_file=".")
    args = parser.parse_args()

    cfg = load_config(args)
    cfg.validate(require_cache=False, require_eval=False)
    output_dir = cfg.ensure_output_dir("comprehensive_comparison")

    print("=" * 60)
    print("Comprehensive Selector Comparison Visualization")
    print("=" * 60)

    # [1/3] Load selector results
    print("\n[1/3] Loading selector results...")
    existing_file = cfg.output_dir / "selector_evaluation" / "selector_evaluation_results.json"
    novel_file = cfg.output_dir / "novel_selectors" / "novel_selector_results.json"

    with open(existing_file, 'r') as f:
        existing_data = json.load(f)

    with open(novel_file, 'r') as f:
        novel_data = json.load(f)

    # Merge data
    all_selector_accuracy = {}
    all_selector_stats = {}

    # Existing selectors
    for name, acc in existing_data['selector_accuracy'].items():
        all_selector_accuracy[name] = acc
        all_selector_stats[name] = {
            **existing_data['selector_stats'][name],
            'type': 'existing'
        }

    # Novel selectors
    for name, acc in novel_data['selector_accuracy'].items():
        all_selector_accuracy[name] = acc
        all_selector_stats[name] = {
            **novel_data['selector_stats'][name],
            'type': 'novel'
        }

    print(f"  Loaded {len(all_selector_accuracy)} selector results")

    # [2/3] Prepare visualization data
    print("\n[2/3] Preparing visualization data...")

    # Sort by accuracy
    sorted_selectors = sorted(all_selector_accuracy.items(), key=lambda x: -x[1])
    selector_names = [name for name, _ in sorted_selectors]
    accuracies = [acc for _, acc in sorted_selectors]

    # Distinguish types
    selector_types = [all_selector_stats[name]['type'] for name in selector_names]
    colors = ['#2ecc71' if t == 'novel' else '#3498db' for t in selector_types]

    # [3/3] Generate visualizations
    print("\n[3/3] Generating visualizations...")

    fig = plt.figure(figsize=(20, 14))
    gs = fig.add_gridspec(3, 2, hspace=0.3, wspace=0.3)

    # ============================================================
    # Chart 1: Accuracy ranking bar chart
    # ============================================================
    ax1 = fig.add_subplot(gs[0, :])

    bars = ax1.barh(range(len(selector_names)), accuracies, color=colors, alpha=0.8, edgecolor='black', linewidth=1)

    # Add value labels
    for i, (name, acc) in enumerate(zip(selector_names, accuracies)):
        correct = all_selector_stats[name]['correct_selections']
        total = all_selector_stats[name]['total_selections']
        ax1.text(acc + 0.005, i, f'{acc:.1%} ({correct}/{total})',
                 va='center', fontsize=10, fontweight='bold')

    ax1.set_yticks(range(len(selector_names)))
    ax1.set_yticklabels(selector_names, fontsize=11)
    ax1.set_xlabel('Accuracy', fontsize=12, fontweight='bold')
    ax1.set_title('All Selectors Accuracy Ranking (Green=Novel, Blue=Existing)', fontsize=14, fontweight='bold')
    ax1.set_xlim([0, max(accuracies) * 1.15])
    ax1.invert_yaxis()
    ax1.grid(True, alpha=0.3, axis='x')

    # Add baseline
    baseline_acc = all_selector_accuracy['Baseline']
    ax1.axvline(baseline_acc, color='red', linestyle='--', linewidth=2, alpha=0.7, label=f'Baseline ({baseline_acc:.1%})')
    ax1.legend(fontsize=10)

    # ============================================================
    # Chart 2: Existing vs novel box plot
    # ============================================================
    ax2 = fig.add_subplot(gs[1, 0])

    existing_accs = [acc for name, acc in all_selector_accuracy.items() if all_selector_stats[name]['type'] == 'existing']
    novel_accs = [acc for name, acc in all_selector_accuracy.items() if all_selector_stats[name]['type'] == 'novel']

    bp = ax2.boxplot([existing_accs, novel_accs],
                      labels=['Existing Selectors\n(n=8)', 'Novel Selectors\n(n=5)'],
                      patch_artist=True,
                      widths=0.6)

    bp['boxes'][0].set_facecolor('#3498db')
    bp['boxes'][1].set_facecolor('#2ecc71')

    for box in bp['boxes']:
        box.set_alpha(0.7)
        box.set_edgecolor('black')
        box.set_linewidth(2)

    for whisker in bp['whiskers']:
        whisker.set(linewidth=1.5, color='black')

    for cap in bp['caps']:
        cap.set(linewidth=1.5, color='black')

    for median in bp['medians']:
        median.set(linewidth=2.5, color='red')

    ax2.set_ylabel('Accuracy', fontsize=12, fontweight='bold')
    ax2.set_title('Existing vs Novel Selector Performance', fontsize=12, fontweight='bold')
    ax2.grid(True, alpha=0.3, axis='y')

    # Add statistics
    existing_mean = np.mean(existing_accs)
    novel_mean = np.mean(novel_accs)
    ax2.text(0.5, 0.95, f'Existing mean: {existing_mean:.1%}\nNovel mean: {novel_mean:.1%}',
             transform=ax2.transAxes, fontsize=10, verticalalignment='top',
             bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

    # ============================================================
    # Chart 3: Top-5 selectors language distribution
    # ============================================================
    ax3 = fig.add_subplot(gs[1, 1])

    top5_names = selector_names[:5]
    all_languages = sorted(set(lang for name in top5_names
                              for lang in all_selector_stats[name]['language_counts'].keys()))

    # Prepare stacked data
    lang_data = {lang: [] for lang in all_languages}
    for name in top5_names:
        lang_counts = all_selector_stats[name]['language_counts']
        for lang in all_languages:
            lang_data[lang].append(lang_counts.get(lang, 0))

    # Draw stacked bar chart
    bottom = np.zeros(len(top5_names))
    colors_lang = plt.cm.tab20(np.linspace(0, 1, len(all_languages)))

    for i, lang in enumerate(all_languages):
        counts = lang_data[lang]
        ax3.barh(range(len(top5_names)), counts, left=bottom,
                label=lang, color=colors_lang[i], alpha=0.8)
        bottom += counts

    ax3.set_yticks(range(len(top5_names)))
    ax3.set_yticklabels(top5_names, fontsize=10)
    ax3.set_xlabel('Selection Count', fontsize=11, fontweight='bold')
    ax3.set_title('Top-5 Selectors Language Distribution', fontsize=12, fontweight='bold')
    ax3.invert_yaxis()
    ax3.legend(loc='center left', bbox_to_anchor=(1, 0.5), ncol=1, fontsize=8, title='Language')

    # ============================================================
    # Chart 4: Language diversity bar chart
    # ============================================================
    ax4 = fig.add_subplot(gs[2, 0])

    # Compute Herfindahl-Hirschman Index for each selector
    diversity_scores = []
    for name in selector_names:
        lang_counts = all_selector_stats[name]['language_counts']
        total = all_selector_stats[name]['total_selections']
        if total > 0:
            proportions = np.array([count / total for count in lang_counts.values()])
            hhi = np.sum(proportions ** 2)  # Closer to 1 = concentrated; closer to 0 = dispersed
            diversity_scores.append(1 - hhi)  # Convert to diversity score
        else:
            diversity_scores.append(0)

    # Draw bar chart
    bars = ax4.barh(range(len(selector_names)), diversity_scores,
                    color=colors, alpha=0.8, edgecolor='black', linewidth=1)

    ax4.set_yticks(range(len(selector_names)))
    ax4.set_yticklabels(selector_names, fontsize=9)
    ax4.set_xlabel('Language Diversity Score (0=Single language, 1=Perfectly balanced)', fontsize=11, fontweight='bold')
    ax4.set_title('Selector Language Diversity', fontsize=12, fontweight='bold')
    ax4.set_xlim([0, 1])
    ax4.invert_yaxis()
    ax4.grid(True, alpha=0.3, axis='x')

    # Add value labels
    for i, score in enumerate(diversity_scores):
        ax4.text(score + 0.02, i, f'{score:.2f}', va='center', fontsize=8)

    # ============================================================
    # Chart 5: Accuracy vs language diversity scatter plot
    # ============================================================
    ax5 = fig.add_subplot(gs[2, 1])

    scatter_colors = ['#2ecc71' if all_selector_stats[name]['type'] == 'novel' else '#3498db'
                     for name in selector_names]

    ax5.scatter(diversity_scores, accuracies, c=scatter_colors, s=200, alpha=0.7, edgecolors='black', linewidth=1.5)

    # Add labels
    for i, (name, div, acc) in enumerate(zip(selector_names, diversity_scores, accuracies)):
        if acc > 0.23 or div < 0.1 or name == 'LanguageDiversity':  # Label important points only
            ax5.annotate(name, (div, acc),
                        xytext=(5, 5), textcoords='offset points',
                        fontsize=8, alpha=0.8,
                        bbox=dict(boxstyle='round,pad=0.3', facecolor='yellow', alpha=0.3))

    ax5.set_xlabel('Language Diversity Score', fontsize=11, fontweight='bold')
    ax5.set_ylabel('Accuracy', fontsize=11, fontweight='bold')
    ax5.set_title('Accuracy vs Language Diversity (Correlation Analysis)', fontsize=12, fontweight='bold')
    ax5.grid(True, alpha=0.3)

    # Compute correlation coefficient
    correlation = np.corrcoef(diversity_scores, accuracies)[0, 1]
    ax5.text(0.05, 0.95, f'Pearson r: {correlation:.3f}',
             transform=ax5.transAxes, fontsize=10, verticalalignment='top',
             bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.7))

    # Add trend line
    z = np.polyfit(diversity_scores, accuracies, 1)
    p = np.poly1d(z)
    x_trend = np.linspace(min(diversity_scores), max(diversity_scores), 100)
    ax5.plot(x_trend, p(x_trend), "r--", alpha=0.5, linewidth=2, label=f'Trend: y={z[0]:.3f}x+{z[1]:.3f}')
    ax5.legend(fontsize=9)

    # Save
    plt.suptitle('Multilingual Neuron Analysis - 13 Selectors Comprehensive Comparison', fontsize=16, fontweight='bold', y=0.995)
    output_png = output_dir / "comprehensive_selector_comparison.png"
    plt.savefig(output_png, bbox_inches='tight', dpi=150)
    print(f"  Saved visualization: {output_png}")
    plt.close()

    # Save summary statistics
    print("\n  Generating summary statistics...")
    summary = {
        "total_selectors": len(all_selector_accuracy),
        "existing_selectors": len([s for s in all_selector_stats.values() if s['type'] == 'existing']),
        "novel_selectors": len([s for s in all_selector_stats.values() if s['type'] == 'novel']),
        "best_selector": {
            "name": selector_names[0],
            "accuracy": accuracies[0],
            "type": all_selector_stats[selector_names[0]]['type']
        },
        "worst_selector": {
            "name": selector_names[-1],
            "accuracy": accuracies[-1],
            "type": all_selector_stats[selector_names[-1]]['type']
        },
        "existing_stats": {
            "mean": float(np.mean(existing_accs)),
            "median": float(np.median(existing_accs)),
            "std": float(np.std(existing_accs)),
            "min": float(np.min(existing_accs)),
            "max": float(np.max(existing_accs))
        },
        "novel_stats": {
            "mean": float(np.mean(novel_accs)),
            "median": float(np.median(novel_accs)),
            "std": float(np.std(novel_accs)),
            "min": float(np.min(novel_accs)),
            "max": float(np.max(novel_accs))
        },
        "diversity_correlation": float(correlation),
        "baseline_accuracy": float(baseline_acc)
    }

    summary_path = save_results(summary, output_dir, "comparison_summary")
    print(f"  Saved summary: {summary_path}")

    # Print key findings
    print("\n" + "=" * 60)
    print("Key Findings")
    print("=" * 60)
    print(f"Best selector: {summary['best_selector']['name']} ({summary['best_selector']['accuracy']:.1%})")
    print(f"Type: {summary['best_selector']['type']}")
    print(f"\nExisting selectors mean accuracy: {summary['existing_stats']['mean']:.1%}")
    print(f"Novel selectors mean accuracy: {summary['novel_stats']['mean']:.1%}")
    print(f"Difference: {(summary['novel_stats']['mean'] - summary['existing_stats']['mean']):.1%}")
    print(f"\nAccuracy vs language diversity correlation: {summary['diversity_correlation']:.3f}")

    if abs(summary['diversity_correlation']) < 0.3:
        print("  -> Weak correlation: language diversity has little effect on accuracy")
    elif summary['diversity_correlation'] > 0:
        print("  -> Positive correlation: higher language diversity tends to yield higher accuracy")
    else:
        print("  -> Negative correlation: language concentration may help accuracy")

    print("\n" + "=" * 60)
    print("Comprehensive comparison complete!")
    print("=" * 60)
    print(f"Output directory: {output_dir}")
    print(f"- Visualization: comprehensive_selector_comparison.png")
    print(f"- Summary: comparison_summary.json")


if __name__ == "__main__":
    main()
