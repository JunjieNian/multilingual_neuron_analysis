#!/usr/bin/env python3
"""Extract language information and accuracy data from multilingual dataset.

Parses language codes from problem_id, loads accuracy from evaluation JSON,
performs statistical analysis and generates visualizations.
"""

import argparse
import json
import sys
from pathlib import Path
from collections import defaultdict, Counter

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

sys.path.insert(0, str(Path(__file__).parent.parent))
from config import load_config, add_config_args
from utils import (extract_language, extract_problem_number, load_meta,
                   load_eval_data, build_accuracy_map, setup_plotting, save_results)


def main():
    parser = argparse.ArgumentParser(description="Language-accuracy analysis")
    add_config_args(parser)
    args = parser.parse_args()

    cfg = load_config(args)
    cfg.validate()
    output_dir = cfg.ensure_output_dir("language_accuracy")

    print("=" * 60)
    print("Multilingual Dataset - Language & Accuracy Analysis")
    print("=" * 60)

    # 1. Load meta.json to extract problem_id
    print("\n[1/5] Loading cache metadata...")
    meta = load_meta(cfg.cache_root)
    print(f"  Total samples: {meta['total_samples']}")

    # 2. Extract language information
    print("\n[2/5] Extracting language from problem_id...")

    # Build problem_id to index mapping
    problem_to_idx = {}
    idx_to_problem = {}
    idx_to_language = {}

    for idx, sample in enumerate(meta['samples']):
        problem_id = sample['problem_id']
        problem_to_idx[problem_id] = idx
        idx_to_problem[idx] = problem_id
        idx_to_language[idx] = extract_language(problem_id)

    # Count language distribution
    language_counts = Counter(idx_to_language.values())
    print(f"\n  Found {len(language_counts)} languages:")
    for lang, count in sorted(language_counts.items(), key=lambda x: -x[1]):
        print(f"  {lang}: {count} samples")

    # 3. Load evaluation data
    print("\n[3/5] Loading evaluation results...")
    eval_data = load_eval_data(cfg.eval_file)
    print(f"  Evaluation records: {len(eval_data)}")

    # Build problem_id to accuracy mapping
    problem_to_accuracy = build_accuracy_map(eval_data)
    print(f"  Matched {len(problem_to_accuracy)} problems with accuracy")

    # 4. Associate language and accuracy
    print("\n[4/5] Associating language with accuracy...")
    language_accuracy = defaultdict(list)

    for idx, lang in idx_to_language.items():
        problem_id = idx_to_problem[idx]
        if problem_id in problem_to_accuracy:
            acc = problem_to_accuracy[problem_id]
            language_accuracy[lang].append(acc)

    # Compute per-language accuracy statistics
    language_stats = {}
    for lang, accs in language_accuracy.items():
        if accs:
            language_stats[lang] = {
                "count": len(accs),
                "accuracy": float(np.mean(accs)),
                "std": float(np.std(accs)),
                "correct": sum(accs),
                "total": len(accs)
            }

    print(f"\n  Language-accuracy statistics:")
    print(f"{'Language':<12} {'Count':>8} {'Accuracy':>10} {'Std':>8} {'Correct':>8}")
    print("-" * 60)
    for lang in sorted(language_stats.keys(), key=lambda x: -language_stats[x]['accuracy']):
        stats = language_stats[lang]
        print(f"{lang:<12} {stats['count']:>8} {stats['accuracy']:>9.1%} {stats['std']:>8.3f} {stats['correct']:>8}/{stats['total']}")

    # Save JSON results
    result_path = save_results({
        "language_counts": dict(language_counts),
        "language_stats": language_stats,
        "language_accuracy_raw": {k: v for k, v in language_accuracy.items()},
        "total_samples": meta['total_samples'],
        "matched_samples": len([p for p in problem_to_accuracy if p in problem_to_idx])
    }, output_dir, "accuracy_by_language")
    print(f"\n  Saved results: {result_path}")

    # 5. Generate visualizations
    print("\n[5/5] Generating visualizations...")

    setup_plotting()

    # Figure 1: Multi-panel accuracy analysis
    fig, axes = plt.subplots(2, 2, figsize=(16, 10))

    # Prepare data
    langs = sorted(language_stats.keys(), key=lambda x: -language_stats[x]['accuracy'])
    mean_accs = [language_stats[lang]['accuracy'] for lang in langs]
    counts = [language_stats[lang]['count'] for lang in langs]
    correct_counts = [language_stats[lang]['correct'] for lang in langs]
    wrong_counts = [language_stats[lang]['total'] - language_stats[lang]['correct'] for lang in langs]

    # Panel 1: Accuracy bar chart (sorted descending)
    ax = axes[0, 0]
    colors = plt.cm.RdYlGn([acc for acc in mean_accs])
    bars = ax.barh(range(len(langs)), mean_accs, color=colors, alpha=0.8)
    ax.set_yticks(range(len(langs)))
    ax.set_yticklabels(langs)
    ax.set_xlabel('Accuracy')
    ax.set_title('Accuracy by Language (Sorted)', fontsize=12, fontweight='bold')
    ax.set_xlim([0, 1])
    ax.invert_yaxis()
    for i, (lang, acc) in enumerate(zip(langs, mean_accs)):
        ax.text(acc + 0.02, i, f'{acc:.1%}', va='center', fontsize=8)
    ax.grid(True, alpha=0.3, axis='x')

    # Panel 2: Stacked bar chart (correct vs wrong, horizontal)
    ax = axes[0, 1]
    ax.barh(range(len(langs)), correct_counts, color='#2ecc71', alpha=0.8, label='Correct')
    ax.barh(range(len(langs)), wrong_counts, left=correct_counts, color='#e74c3c', alpha=0.8, label='Wrong')
    ax.set_yticks(range(len(langs)))
    ax.set_yticklabels(langs)
    ax.set_xlabel('Sample Count')
    ax.set_title('Correct vs Wrong Answers', fontsize=12, fontweight='bold')
    ax.invert_yaxis()
    ax.legend(loc='lower right')
    for i, (correct, wrong) in enumerate(zip(correct_counts, wrong_counts)):
        total = correct + wrong
        ax.text(correct/2, i, f'{int(correct)}', ha='center', va='center', fontsize=8, color='white', fontweight='bold')
        ax.text(correct + wrong/2, i, f'{int(wrong)}', ha='center', va='center', fontsize=8, color='white', fontweight='bold')
    ax.grid(True, alpha=0.3, axis='x')

    # Panel 3: Accuracy vs sample count comparison
    ax = axes[1, 0]
    x_pos = np.arange(len(langs))
    width = 0.35
    ax2 = ax.twinx()
    bars1 = ax.bar(x_pos - width/2, mean_accs, width, label='Accuracy', color='steelblue', alpha=0.7)
    bars2 = ax2.bar(x_pos + width/2, counts, width, label='Sample Count', color='coral', alpha=0.7)
    ax.set_ylabel('Accuracy', color='steelblue')
    ax2.set_ylabel('Sample Count', color='coral')
    ax.set_xlabel('Language')
    ax.set_title('Accuracy vs Sample Count', fontsize=12, fontweight='bold')
    ax.set_xticks(x_pos)
    ax.set_xticklabels(langs, rotation=45, ha='right')
    ax.set_ylim([0, 1])
    ax.tick_params(axis='y', labelcolor='steelblue')
    ax2.tick_params(axis='y', labelcolor='coral')
    ax.grid(True, alpha=0.3, axis='y')
    lines1, labels1 = ax.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax.legend(lines1 + lines2, labels1 + labels2, loc='upper left')

    # Panel 4: Language performance ranking (colored heatmap style)
    ax = axes[1, 1]
    ranks = list(range(1, len(langs) + 1))
    colors_rank = plt.cm.RdYlGn_r(np.linspace(0.2, 0.8, len(langs)))
    bars = ax.barh(range(len(langs)), ranks, color=colors_rank, alpha=0.8)
    ax.set_yticks(range(len(langs)))
    ax.set_yticklabels(langs)
    ax.set_xlabel('Rank (1 = Best)')
    ax.set_title('Language Performance Ranking', fontsize=12, fontweight='bold')
    ax.invert_yaxis()
    ax.invert_xaxis()
    for i, (rank, acc) in enumerate(zip(ranks, mean_accs)):
        ax.text(rank - 0.5, i, f'#{rank} ({acc:.1%})', va='center', fontsize=8, fontweight='bold')
    ax.grid(True, alpha=0.3, axis='x')

    plt.tight_layout()
    output_png = output_dir / "accuracy_distribution.png"
    plt.savefig(output_png, bbox_inches='tight')
    print(f"  Saved chart: {output_png}")
    plt.close()

    # Figure 2: Correlation heatmap (if enough languages)
    if len(langs) > 1:
        fig, ax = plt.subplots(figsize=(10, 8))

        # Build cross-language correlation matrix based on accuracy patterns
        max_len = max(len(language_accuracy[lang]) for lang in langs)
        padded_data = []
        for lang in langs:
            accs = language_accuracy[lang]
            # Pad to equal length
            padded = accs + [-1] * (max_len - len(accs))
            padded_data.append(padded[:min(100, max_len)])  # Limit length

        # Compute correlation (ignoring padding)
        corr_matrix = np.corrcoef(padded_data)

        sns.heatmap(corr_matrix, annot=True, fmt='.2f',
                    xticklabels=langs, yticklabels=langs,
                    cmap='coolwarm', center=0, ax=ax, vmin=-1, vmax=1)
        ax.set_title('Language Correlation (Accuracy Pattern)')

        output_corr = output_dir / "language_correlation.png"
        plt.savefig(output_corr, bbox_inches='tight')
        print(f"  Saved correlation chart: {output_corr}")
        plt.close()

    print("\n" + "=" * 60)
    print("Analysis complete!")
    print("=" * 60)
    print(f"Output directory: {output_dir}")
    print(f"- Data file: accuracy_by_language.json")
    print(f"- Visualization: accuracy_distribution.png")
    if len(langs) > 1:
        print(f"- Correlation: language_correlation.png")


if __name__ == "__main__":
    main()
