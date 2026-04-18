#!/usr/bin/env python3
"""Test NAD_Next's 8 built-in selectors on the multilingual dataset.

For each selector, runs the selection algorithm on every problem group,
records the selected sample's language and accuracy, and analyzes
language preference patterns.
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
    parser = argparse.ArgumentParser(
        description="Test NAD_Next selectors on the multilingual dataset."
    )
    add_config_args(parser)
    args = parser.parse_args()

    cfg = load_config(args)
    cfg.validate()

    output_dir = cfg.ensure_output_dir("selector_evaluation")

    print("=" * 60)
    print("Multilingual Dataset - Selector Evaluation")
    print("=" * 60)

    # 1. Load meta.json and build problem groups
    print("\n[1/6] Loading cache metadata and problem groups...")
    meta = load_meta(cfg.cache_root)

    print(f"  Total samples: {meta['total_samples']}")

    # Build mappings
    idx_to_problem = {}
    idx_to_language = {}
    problem_groups = defaultdict(list)  # problem_number -> [sample_indices]

    for idx, sample in enumerate(meta['samples']):
        problem_id = sample['problem_id']
        idx_to_problem[idx] = problem_id
        idx_to_language[idx] = extract_language(problem_id)

        # Group by problem number (cross-language)
        problem_num = extract_problem_number(problem_id)
        problem_groups[problem_num].append(idx)

    print(f"  Found {len(problem_groups)} problem groups")
    print(f"  Average {np.mean([len(v) for v in problem_groups.values()]):.1f} samples per problem")

    # 2. Load evaluation data
    print("\n[2/6] Loading evaluation data...")
    eval_data = load_eval_data(cfg.eval_file)
    problem_to_accuracy = build_accuracy_map(eval_data)

    print(f"  Loaded accuracy data for {len(problem_to_accuracy)} problems")

    # 3. Initialize selectors
    print("\n[3/6] Initializing 8 selectors...")

    cfg.setup_nad_path()
    try:
        from nad.core.views.reader import CacheReader, ViewSpec, CutSpec, CutType, Order
        from nad.core.distance.engine import DistanceEngine, DistanceSpec
        from nad.core.selectors.impl import (
            MinActivationSelector, MaxActivationSelector, MedoidSelector,
            KNNMedoidSelector, DBSCANMedoidSelector, ConsensusMinSelector,
            ConsensusMaxSelector, BaselineSelector
        )
    except ImportError:
        raise ImportError("NAD_Next is required. Set nad_next_path in config.yaml.")

    selectors = [
        ("MinActivation", MinActivationSelector()),
        ("MaxActivation", MaxActivationSelector()),
        ("Medoid", MedoidSelector()),
        ("KNNMedoid", KNNMedoidSelector(k=3)),
        ("DBSCANMedoid", DBSCANMedoidSelector(eps=None, min_samples=3)),  # eps=None for auto
        ("ConsensusMin", ConsensusMinSelector(k=3, eps=0.3, min_samples=3)),
        ("ConsensusMax", ConsensusMaxSelector(k=3, eps=0.3, min_samples=3)),
        ("Baseline", BaselineSelector()),
    ]

    print(f"  Initialized {len(selectors)} selectors")

    # 4. Load cache
    print("\n[4/6] Loading neuron activation cache...")
    reader = CacheReader(str(cfg.cache_root))
    print(f"  Cache loaded: {reader.num_runs()} runs")

    # 5. Run selectors on each problem group
    print("\n[5/6] Running selectors on each problem group...")
    print(f"  {len(problem_groups)} problem groups to process\n")

    # Storage
    selector_selections = defaultdict(list)  # selector_name -> [(problem_id, selected_idx, language, accuracy)]
    selector_stats = defaultdict(lambda: {
        "total_selections": 0,
        "correct_selections": 0,
        "language_counts": Counter(),
        "accuracy_by_language": defaultdict(list),
    })

    # ViewSpec and DistanceSpec configuration
    vspec = ViewSpec(agg='sum', cut=CutSpec(CutType.MASS, 1.0), order=Order.BY_KEY)
    dspec = DistanceSpec(name='ja', num_threads=16, ja_backend='auto')
    distance_engine = DistanceEngine(dspec)

    # Process each problem group
    processed_count = 0
    for problem_id, sample_indices in problem_groups.items():
        if len(sample_indices) < 2:
            # Skip problem groups with only 1 sample
            continue

        processed_count += 1
        if processed_count % 50 == 0:
            print(f"  Progress: {processed_count}/{len(problem_groups)} problem groups")

        # Get activation views for all samples in this group
        views = []
        lengths = []
        for idx in sample_indices:
            v = reader.get_run_view(idx, vspec)
            views.append(v)
            lengths.append(len(v.keys))

        lengths = np.asarray(lengths, dtype=np.int32)

        # Compute distance matrix
        D = distance_engine.dense_matrix(views)

        # Prepare run_stats
        run_stats = {
            "lengths": lengths,
            "views": views
        }

        # Run each selector
        for selector_name, selector in selectors:
            try:
                # Selector returns an in-group index (0 to n-1)
                chosen_idx = selector.select(D, run_stats)

                # Map to global sample index
                selected_sample_idx = sample_indices[chosen_idx]
                selected_language = idx_to_language[selected_sample_idx]
                selected_problem_id = idx_to_problem[selected_sample_idx]
                selected_accuracy = problem_to_accuracy.get(selected_problem_id, -1)

                # Record result
                selector_selections[selector_name].append({
                    "problem_id": problem_id,
                    "selected_idx": selected_sample_idx,
                    "language": selected_language,
                    "accuracy": selected_accuracy,
                })

                # Update stats
                selector_stats[selector_name]["total_selections"] += 1
                if selected_accuracy == 1:
                    selector_stats[selector_name]["correct_selections"] += 1
                selector_stats[selector_name]["language_counts"][selected_language] += 1
                selector_stats[selector_name]["accuracy_by_language"][selected_language].append(selected_accuracy)

            except Exception as e:
                print(f"  Warning: problem {problem_id}, selector {selector_name} failed: {e}")
                continue

    print(f"\n  Processing complete: {processed_count} problem groups")

    # 6. Analysis and visualization
    print("\n[6/6] Generating statistics and visualizations...")

    # Compute accuracy for each selector
    selector_accuracy = {}
    for selector_name in selector_stats.keys():
        stats = selector_stats[selector_name]
        if stats["total_selections"] > 0:
            accuracy = stats["correct_selections"] / stats["total_selections"]
            selector_accuracy[selector_name] = accuracy
        else:
            selector_accuracy[selector_name] = 0.0

    # Print summary table
    print(f"\n{'='*80}")
    print("Selector Performance Summary")
    print(f"{'='*80}")
    print(f"{'Selector':<20} {'Total':>8} {'Correct':>8} {'Accuracy':>10} {'Top-3 Languages':>30}")
    print("-" * 80)

    for selector_name in sorted(selector_accuracy.keys(), key=lambda x: -selector_accuracy[x]):
        stats = selector_stats[selector_name]
        acc = selector_accuracy[selector_name]
        total = stats["total_selections"]
        correct = stats["correct_selections"]

        # Top-3 languages
        top_langs = stats["language_counts"].most_common(3)
        top_langs_str = ", ".join([f"{lang}({count})" for lang, count in top_langs])

        print(f"{selector_name:<20} {total:>8} {correct:>8} {acc:>9.1%} {top_langs_str:>30}")

    # Save JSON results
    results = {
        "selector_accuracy": selector_accuracy,
        "selector_stats": {
            name: {
                "total_selections": stats["total_selections"],
                "correct_selections": stats["correct_selections"],
                "accuracy": selector_accuracy[name],
                "language_counts": dict(stats["language_counts"]),
                "accuracy_by_language": {
                    lang: {
                        "count": len(accs),
                        "mean": float(np.mean(accs)) if accs else 0.0,
                        "correct": sum(accs),
                    }
                    for lang, accs in stats["accuracy_by_language"].items()
                }
            }
            for name, stats in selector_stats.items()
        },
        "selector_selections": {
            name: selections
            for name, selections in selector_selections.items()
        }
    }

    results_path = save_results(results, output_dir, "selector_evaluation_results")
    print(f"\n  Saved results: {results_path}")

    # Generate visualizations
    print("\nGenerating visualizations...")

    setup_plotting()

    # Figure: 4-panel selector analysis
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))

    # Chart 1: Selector accuracy bar chart
    ax = axes[0, 0]
    selector_names = sorted(selector_accuracy.keys(), key=lambda x: -selector_accuracy[x])
    accuracies = [selector_accuracy[name] for name in selector_names]
    colors = plt.cm.RdYlGn([acc for acc in accuracies])

    bars = ax.barh(range(len(selector_names)), accuracies, color=colors, alpha=0.8)
    ax.set_yticks(range(len(selector_names)))
    ax.set_yticklabels(selector_names)
    ax.set_xlabel('Accuracy')
    ax.set_title('Selector Accuracy Comparison', fontsize=12, fontweight='bold')
    ax.set_xlim([0, 1])
    ax.invert_yaxis()

    for i, (name, acc) in enumerate(zip(selector_names, accuracies)):
        ax.text(acc + 0.02, i, f'{acc:.1%}', va='center', fontsize=9)
    ax.grid(True, alpha=0.3, axis='x')

    # Chart 2: Language distribution stacked bar chart
    ax = axes[0, 1]
    all_languages = sorted(set(lang for stats in selector_stats.values()
                               for lang in stats["language_counts"].keys()))

    # Prepare data
    lang_data = {lang: [] for lang in all_languages}
    for name in selector_names:
        lang_counts = selector_stats[name]["language_counts"]
        for lang in all_languages:
            lang_data[lang].append(lang_counts.get(lang, 0))

    # Draw stacked bar chart
    bottom = np.zeros(len(selector_names))
    colors_lang = plt.cm.tab20(np.linspace(0, 1, len(all_languages)))

    for i, lang in enumerate(all_languages):
        counts = lang_data[lang]
        ax.barh(range(len(selector_names)), counts, left=bottom,
                label=lang, color=colors_lang[i], alpha=0.8)
        bottom += counts

    ax.set_yticks(range(len(selector_names)))
    ax.set_yticklabels(selector_names)
    ax.set_xlabel('Selection Count')
    ax.set_title('Language Distribution by Selector', fontsize=12, fontweight='bold')
    ax.invert_yaxis()
    ax.legend(loc='center left', bbox_to_anchor=(1, 0.5), ncol=1, fontsize=8)

    # Chart 3: Accuracy vs selection count
    ax = axes[1, 0]
    x_pos = np.arange(len(selector_names))
    total_counts = [selector_stats[name]["total_selections"] for name in selector_names]

    ax2 = ax.twinx()
    bars1 = ax.bar(x_pos - 0.2, accuracies, 0.4, label='Accuracy', color='steelblue', alpha=0.7)
    bars2 = ax2.bar(x_pos + 0.2, total_counts, 0.4, label='Selection Count', color='coral', alpha=0.7)

    ax.set_ylabel('Accuracy', color='steelblue')
    ax2.set_ylabel('Selection Count', color='coral')
    ax.set_xlabel('Selector')
    ax.set_title('Accuracy vs Selection Count', fontsize=12, fontweight='bold')
    ax.set_xticks(x_pos)
    ax.set_xticklabels(selector_names, rotation=45, ha='right', fontsize=9)
    ax.set_ylim([0, 1])
    ax.tick_params(axis='y', labelcolor='steelblue')
    ax2.tick_params(axis='y', labelcolor='coral')
    ax.grid(True, alpha=0.3, axis='y')

    lines1, labels1 = ax.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax.legend(lines1 + lines2, labels1 + labels2, loc='upper left')

    # Chart 4: Language preference heatmap
    ax = axes[1, 1]
    # Compute selection proportion per selector per language
    lang_preference_matrix = []
    for name in selector_names:
        total = selector_stats[name]["total_selections"]
        lang_counts = selector_stats[name]["language_counts"]
        row = [lang_counts.get(lang, 0) / total if total > 0 else 0
               for lang in all_languages]
        lang_preference_matrix.append(row)

    lang_preference_matrix = np.array(lang_preference_matrix)

    im = ax.imshow(lang_preference_matrix, cmap='YlOrRd', aspect='auto')
    ax.set_xticks(range(len(all_languages)))
    ax.set_xticklabels(all_languages, rotation=45, ha='right', fontsize=8)
    ax.set_yticks(range(len(selector_names)))
    ax.set_yticklabels(selector_names, fontsize=9)
    ax.set_title('Language Preference Heatmap', fontsize=12, fontweight='bold')

    # Add value annotations
    for i in range(len(selector_names)):
        for j in range(len(all_languages)):
            value = lang_preference_matrix[i, j]
            if value > 0:
                text = ax.text(j, i, f'{value:.2f}', ha='center', va='center',
                              color='white' if value > 0.1 else 'black', fontsize=6)

    plt.colorbar(im, ax=ax, label='Selection Proportion')

    plt.tight_layout()
    output_png = output_dir / "selector_evaluation.png"
    plt.savefig(output_png, bbox_inches='tight', dpi=150)
    print(f"  Saved visualization: {output_png}")
    plt.close()

    print("\n" + "=" * 60)
    print("Selector evaluation complete!")
    print("=" * 60)
    print(f"Output directory: {output_dir}")
    print(f"- Data:          selector_evaluation_results.json")
    print(f"- Visualization: selector_evaluation.png")


if __name__ == "__main__":
    main()
