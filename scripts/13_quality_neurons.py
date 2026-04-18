#!/usr/bin/env python3
"""
Identify High-Quality Reasoning Neurons.

Identifies neurons that contribute to Spanish's superior performance and
analyzes whether these neurons represent general "reasoning quality" indicators.

Analysis includes:
1. Spanish-enriched neurons (highly activated in Spanish samples)
2. Correlation of neuron activation with correctness across all languages
3. Cross-language validation of "quality neurons"
4. Comparison between correct vs incorrect samples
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
    """Load evaluation data and build correctness/completeness mappings."""
    print("Loading evaluation data...")
    eval_results = load_eval_data(cfg.eval_file)

    problem_correctness = {}
    problem_completeness = {}

    for record in eval_results:
        problem_id = record['problem_id']

        runs = record.get('runs', [])
        if not runs:
            continue

        run = runs[0]
        is_correct = run.get('is_correct', False)
        generated_text = run.get('generated_text', '')

        has_complete_think = bool(
            re.search(r'<think>.*?</think>', generated_text, re.DOTALL)
        )

        problem_correctness[problem_id] = is_correct
        problem_completeness[problem_id] = has_complete_think

    print(f"Loaded {len(problem_correctness)} evaluation records")
    return problem_correctness, problem_completeness


# ---------------------------------------------------------------------------
# Neuron extraction
# ---------------------------------------------------------------------------

def extract_neurons_by_correctness(cache, meta, problem_correctness,
                                   problem_completeness):
    """Extract neuron activation data grouped by correctness and language."""
    print("\nExtracting neurons by correctness and language...")

    problem_to_run = {}
    for idx, sample in enumerate(meta['samples']):
        problem_id = sample['problem_id']
        problem_to_run[problem_id] = idx

    lang_neuron_data = defaultdict(lambda: {
        'correct': defaultdict(int),
        'incorrect': defaultdict(int),
        'correct_samples': 0,
        'incorrect_samples': 0
    })

    row_ptr = cache.row_ptr
    keys = cache.keys

    for problem_id, run_idx in problem_to_run.items():
        lang = extract_language(problem_id)

        if not problem_completeness.get(problem_id, False):
            continue

        is_correct = problem_correctness.get(problem_id, False)
        category = 'correct' if is_correct else 'incorrect'

        start, end = row_ptr[run_idx], row_ptr[run_idx + 1]
        activated_neurons = keys[start:end]

        for neuron_id in activated_neurons:
            lang_neuron_data[lang][category][int(neuron_id)] += 1

        lang_neuron_data[lang][f'{category}_samples'] += 1

    print(f"Processed {len(lang_neuron_data)} languages")
    for lang, data in sorted(lang_neuron_data.items()):
        print(f"  {lang}: {data['correct_samples']} correct, "
              f"{data['incorrect_samples']} incorrect")

    return lang_neuron_data


# ---------------------------------------------------------------------------
# Spanish-enriched neuron identification
# ---------------------------------------------------------------------------

def identify_spanish_enriched_neurons(lang_neuron_data, top_k=500):
    """Identify top-K Spanish-enriched neurons."""
    print(f"\nIdentifying top {top_k} Spanish-enriched neurons...")

    if 'es' not in lang_neuron_data:
        print("Warning: Spanish data not found")
        return set(), {}

    spanish_data = lang_neuron_data['es']

    enrichment_scores = {}
    correct_samples = spanish_data['correct_samples']
    incorrect_samples = spanish_data['incorrect_samples']

    if correct_samples == 0 or incorrect_samples == 0:
        print("Warning: Spanish has no correct or incorrect samples")
        return set(), {}

    all_neurons = (set(spanish_data['correct'].keys())
                   | set(spanish_data['incorrect'].keys()))

    for neuron_id in all_neurons:
        correct_freq = spanish_data['correct'][neuron_id] / correct_samples
        incorrect_freq = spanish_data['incorrect'][neuron_id] / incorrect_samples
        enrichment = correct_freq - incorrect_freq
        enrichment_scores[neuron_id] = enrichment

    sorted_neurons = sorted(enrichment_scores.items(),
                            key=lambda x: x[1], reverse=True)
    top_neurons = set([n for n, _ in sorted_neurons[:top_k]])

    print(f"Spanish enrichment scores:")
    print(f"  Top neuron: {sorted_neurons[0][0]} "
          f"(score: {sorted_neurons[0][1]:.4f})")
    print(f"  Median neuron: {sorted_neurons[len(sorted_neurons)//2][0]} "
          f"(score: {sorted_neurons[len(sorted_neurons)//2][1]:.4f})")
    print(f"  Bottom neuron: {sorted_neurons[-1][0]} "
          f"(score: {sorted_neurons[-1][1]:.4f})")

    return top_neurons, enrichment_scores


# ---------------------------------------------------------------------------
# Cross-language validation
# ---------------------------------------------------------------------------

def validate_neurons_across_languages(lang_neuron_data, quality_neurons):
    """Validate quality neurons across all languages."""
    print(f"\nValidating {len(quality_neurons)} quality neurons across languages...")

    validation_results = {}

    for lang, data in lang_neuron_data.items():
        correct_samples = data['correct_samples']
        incorrect_samples = data['incorrect_samples']

        if correct_samples == 0 or incorrect_samples == 0:
            continue

        correct_activations = (
            sum(data['correct'][n] for n in quality_neurons) / correct_samples
        )
        incorrect_activations = (
            sum(data['incorrect'][n] for n in quality_neurons) / incorrect_samples
        )
        accuracy = correct_samples / (correct_samples + incorrect_samples)

        validation_results[lang] = {
            'correct_activation': correct_activations,
            'incorrect_activation': incorrect_activations,
            'activation_diff': correct_activations - incorrect_activations,
            'accuracy': accuracy,
            'n_correct': correct_samples,
            'n_incorrect': incorrect_samples
        }

    langs = list(validation_results.keys())
    activation_diffs = [validation_results[l]['activation_diff'] for l in langs]
    accuracies = [validation_results[l]['accuracy'] for l in langs]

    r, p = stats.pearsonr(activation_diffs, accuracies)
    print(f"\nCorrelation: Quality neuron activation difference vs Accuracy")
    print(f"  r = {r:+.4f}, p = {p:.6f}")

    return validation_results, r, p


# ---------------------------------------------------------------------------
# Specialization analysis
# ---------------------------------------------------------------------------

def analyze_neuron_specialization(lang_neuron_data, quality_neurons):
    """Analyze language specificity of quality neurons."""
    print("\nAnalyzing neuron specialization...")

    neuron_language_count = defaultdict(set)

    for lang, data in lang_neuron_data.items():
        for neuron_id in quality_neurons:
            if data['correct'][neuron_id] > 0 or data['incorrect'][neuron_id] > 0:
                neuron_language_count[neuron_id].add(lang)

    universal_neurons = [n for n, langs in neuron_language_count.items()
                         if len(langs) >= 15]
    specialized_neurons = [n for n, langs in neuron_language_count.items()
                           if len(langs) <= 5]
    moderate_neurons = [n for n in quality_neurons
                        if n not in universal_neurons
                        and n not in specialized_neurons]

    print(f"  Universal neurons (>=15 languages): {len(universal_neurons)}")
    print(f"  Moderate neurons (6-14 languages): {len(moderate_neurons)}")
    print(f"  Specialized neurons (<=5 languages): {len(specialized_neurons)}")

    return {
        'universal': universal_neurons,
        'moderate': moderate_neurons,
        'specialized': specialized_neurons,
        'language_counts': {n: len(langs)
                            for n, langs in neuron_language_count.items()}
    }


# ---------------------------------------------------------------------------
# Visualization
# ---------------------------------------------------------------------------

def create_visualizations(validation_results, specialization_results,
                          enrichment_scores, r, p, output_dir):
    """Generate visualizations."""
    print("\nGenerating visualizations...")

    fig = plt.figure(figsize=(20, 12))

    # 1. Activation difference vs Accuracy scatter plot
    ax1 = plt.subplot(2, 3, 1)
    langs = list(validation_results.keys())
    x = [validation_results[l]['activation_diff'] for l in langs]
    y = [validation_results[l]['accuracy'] for l in langs]

    ax1.scatter(x, y, s=100, alpha=0.6)
    for i, lang in enumerate(langs):
        ax1.annotate(lang, (x[i], y[i]), fontsize=8, ha='center', va='bottom')

    z = np.polyfit(x, y, 1)
    p_line = np.poly1d(z)
    x_line = np.linspace(min(x), max(x), 100)
    ax1.plot(x_line, p_line(x_line), "r--", alpha=0.8, linewidth=2)

    ax1.set_xlabel('Quality Neuron Activation Difference\n(Correct - Incorrect)',
                   fontsize=10)
    ax1.set_ylabel('Accuracy (Complete Thinking Only)', fontsize=10)
    ax1.set_title(f'Quality Neurons Predict Accuracy\n'
                  f'r = {r:+.3f}, p = {p:.4f}',
                  fontsize=12, fontweight='bold')
    ax1.grid(True, alpha=0.3)

    # 2. Language ranking by activation difference
    ax2 = plt.subplot(2, 3, 2)
    sorted_langs = sorted(validation_results.items(),
                          key=lambda x: x[1]['activation_diff'], reverse=True)
    langs_sorted = [l for l, _ in sorted_langs]
    diffs_sorted = [data['activation_diff'] for _, data in sorted_langs]
    accs_sorted = [data['accuracy'] for _, data in sorted_langs]

    y_pos = np.arange(len(langs_sorted))
    bars = ax2.barh(y_pos, diffs_sorted)

    norm = plt.Normalize(vmin=min(accs_sorted), vmax=max(accs_sorted))
    colors = plt.cm.RdYlGn(norm(accs_sorted))
    for bar, color in zip(bars, colors):
        bar.set_color(color)

    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(langs_sorted, fontsize=8)
    ax2.set_xlabel('Activation Difference (Correct - Incorrect)', fontsize=10)
    ax2.set_title('Language Ranking by Quality Neuron Usage',
                  fontsize=12, fontweight='bold')
    ax2.axvline(x=0, color='black', linestyle='-', linewidth=0.8)
    ax2.grid(True, alpha=0.3, axis='x')

    # 3. Neuron specialization distribution
    ax3 = plt.subplot(2, 3, 3)
    specialization_counts = [
        len(specialization_results['universal']),
        len(specialization_results['moderate']),
        len(specialization_results['specialized'])
    ]
    labels = ['Universal\n(>=15 langs)', 'Moderate\n(6-14 langs)',
              'Specialized\n(<=5 langs)']
    colors_pie = ['#2ecc71', '#f39c12', '#e74c3c']

    wedges, texts, autotexts = ax3.pie(
        specialization_counts, labels=labels, autopct='%1.1f%%',
        colors=colors_pie, startangle=90, textprops={'fontsize': 10}
    )
    for autotext in autotexts:
        autotext.set_color('white')
        autotext.set_fontweight('bold')

    ax3.set_title('Quality Neuron Specialization',
                  fontsize=12, fontweight='bold')

    # 4. Top 20 enrichment scores
    ax4 = plt.subplot(2, 3, 4)
    sorted_enrichment = sorted(enrichment_scores.items(),
                               key=lambda x: x[1], reverse=True)[:20]
    neurons = [f"N{n}" for n, _ in sorted_enrichment]
    scores = [s for _, s in sorted_enrichment]

    y_pos = np.arange(len(neurons))
    ax4.barh(y_pos, scores, color='steelblue', alpha=0.7)
    ax4.set_yticks(y_pos)
    ax4.set_yticklabels(neurons, fontsize=7)
    ax4.set_xlabel('Enrichment Score', fontsize=10)
    ax4.set_title('Top 20 Spanish-Enriched Neurons',
                  fontsize=12, fontweight='bold')
    ax4.grid(True, alpha=0.3, axis='x')

    # 5. Correct vs Incorrect activation heatmap (top 10 languages)
    ax5 = plt.subplot(2, 3, 5)
    top_10_langs = sorted_langs[:10]
    heatmap_data = []
    heatmap_labels = []

    for lang, data in top_10_langs:
        heatmap_data.append([data['correct_activation'],
                             data['incorrect_activation']])
        heatmap_labels.append(f"{lang}\n({data['accuracy']:.1%})")

    heatmap_array = np.array(heatmap_data)
    sns.heatmap(heatmap_array, ax=ax5, annot=True, fmt='.1f', cmap='YlOrRd',
                xticklabels=['Correct', 'Incorrect'],
                yticklabels=heatmap_labels,
                cbar_kws={'label': 'Avg Activations'})
    ax5.set_title('Quality Neuron Activations\n(Top 10 Languages by Usage)',
                  fontsize=12, fontweight='bold')

    # 6. Distribution of language coverage per neuron
    ax6 = plt.subplot(2, 3, 6)
    lang_counts = list(specialization_results['language_counts'].values())
    ax6.hist(lang_counts, bins=18, color='purple', alpha=0.6, edgecolor='black')
    ax6.axvline(x=np.mean(lang_counts), color='red', linestyle='--',
                linewidth=2, label=f'Mean = {np.mean(lang_counts):.1f}')
    ax6.axvline(x=np.median(lang_counts), color='orange', linestyle='--',
                linewidth=2, label=f'Median = {np.median(lang_counts):.1f}')
    ax6.set_xlabel('Number of Languages Activating Neuron', fontsize=10)
    ax6.set_ylabel('Number of Neurons', fontsize=10)
    ax6.set_title('Language Coverage Distribution',
                  fontsize=12, fontweight='bold')
    ax6.legend()
    ax6.grid(True, alpha=0.3, axis='y')

    plt.tight_layout()

    output_path = output_dir / "quality_neurons_analysis.png"
    plt.savefig(str(output_path), dpi=300, bbox_inches='tight')
    print(f"Saved visualization to {output_path}")
    plt.close()


# ---------------------------------------------------------------------------
# Save results
# ---------------------------------------------------------------------------

def save_analysis_results(quality_neurons, enrichment_scores,
                          validation_results, specialization_results,
                          r, p, output_dir):
    """Save analysis results to JSON and text report."""
    print("\nSaving results...")

    results = {
        'quality_neurons': {
            'count': len(quality_neurons),
            'neuron_ids': sorted(list(quality_neurons)),
            'top_100_enrichment': sorted(
                [(int(n), float(s)) for n, s in enrichment_scores.items()],
                key=lambda x: x[1],
                reverse=True
            )[:100]
        },
        'validation': {
            'correlation_r': float(r),
            'correlation_p': float(p),
            'languages': {
                lang: {
                    'correct_activation': float(data['correct_activation']),
                    'incorrect_activation': float(data['incorrect_activation']),
                    'activation_diff': float(data['activation_diff']),
                    'accuracy': float(data['accuracy']),
                    'n_correct': int(data['n_correct']),
                    'n_incorrect': int(data['n_incorrect'])
                }
                for lang, data in validation_results.items()
            }
        },
        'specialization': {
            'universal_count': len(specialization_results['universal']),
            'moderate_count': len(specialization_results['moderate']),
            'specialized_count': len(specialization_results['specialized']),
            'universal_neurons': sorted(
                [int(n) for n in specialization_results['universal']]
            )[:50],
            'specialized_neurons': sorted(
                [int(n) for n in specialization_results['specialized']]
            )[:50]
        }
    }

    output_path = output_dir / "quality_neurons_results.json"
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"Saved results to {output_path}")

    generate_report(results, output_dir)


def generate_report(results, output_dir):
    """Generate text analysis report."""
    report_path = output_dir / "quality_neurons_report.txt"

    with open(report_path, 'w', encoding='utf-8') as f:
        f.write("=" * 80 + "\n")
        f.write("High-Quality Reasoning Neurons Analysis\n")
        f.write("=" * 80 + "\n\n")

        f.write("OVERVIEW\n")
        f.write("-" * 80 + "\n")
        f.write(f"Total quality neurons identified: "
                f"{results['quality_neurons']['count']}\n")
        f.write(f"Selection criteria: Top 500 Spanish-enriched neurons\n")
        f.write(f"  (Enrichment = Correct activation freq "
                f"- Incorrect activation freq)\n\n")

        f.write("VALIDATION ACROSS LANGUAGES\n")
        f.write("-" * 80 + "\n")
        f.write(f"Correlation: Quality neuron usage vs Accuracy\n")
        f.write(f"  Pearson r = "
                f"{results['validation']['correlation_r']:+.4f}\n")
        f.write(f"  p-value   = "
                f"{results['validation']['correlation_p']:.6f}\n")

        if results['validation']['correlation_p'] < 0.01:
            f.write(f"  *** HIGHLY SIGNIFICANT (p < 0.01) ***\n")
        elif results['validation']['correlation_p'] < 0.05:
            f.write(f"  ** SIGNIFICANT (p < 0.05) **\n")
        else:
            f.write(f"  Not statistically significant\n")

        f.write(f"\nInterpretation:\n")
        f.write(f"  Languages that activate these neurons more in correct "
                f"samples\n")
        f.write(f"  (vs incorrect samples) tend to have higher overall "
                f"accuracy.\n")
        f.write(f"  This suggests these neurons represent general reasoning "
                f"quality.\n\n")

        f.write("LANGUAGE RANKINGS BY QUALITY NEURON USAGE\n")
        f.write("-" * 80 + "\n")
        f.write(f"{'Rank':<6} {'Lang':<8} {'Accuracy':<12} "
                f"{'Activation Diff':<18} {'Samples':<15}\n")
        f.write("-" * 80 + "\n")

        sorted_langs = sorted(
            results['validation']['languages'].items(),
            key=lambda x: x[1]['activation_diff'],
            reverse=True
        )

        for rank, (lang, data) in enumerate(sorted_langs, 1):
            samples_str = f"{data['n_correct']}C / {data['n_incorrect']}I"
            f.write(f"{rank:<6} {lang:<8} {data['accuracy']:>6.1%}      "
                    f"{data['activation_diff']:>+8.3f}          "
                    f"{samples_str:<15}\n")

        f.write("\n")
        f.write("NEURON SPECIALIZATION\n")
        f.write("-" * 80 + "\n")
        f.write(f"Universal neurons (>=15 languages):   "
                f"{results['specialization']['universal_count']:>5}\n")
        f.write(f"Moderate neurons (6-14 languages):   "
                f"{results['specialization']['moderate_count']:>5}\n")
        f.write(f"Specialized neurons (<=5 languages):  "
                f"{results['specialization']['specialized_count']:>5}\n")
        f.write(f"\nInterpretation:\n")
        f.write(f"  - Universal neurons: General reasoning capabilities\n")
        f.write(f"  - Specialized neurons: Language-specific processing\n")

        is_universal = (results['specialization']['universal_count']
                        > results['specialization']['specialized_count'])
        f.write(f"  - Most quality neurons are "
                f"{'universal' if is_universal else 'specialized'}\n\n")

        f.write("TOP 10 SPANISH-ENRICHED NEURONS\n")
        f.write("-" * 80 + "\n")
        f.write(f"{'Rank':<6} {'Neuron ID':<12} {'Enrichment Score':<20}\n")
        f.write("-" * 80 + "\n")

        for rank, (neuron_id, score) in enumerate(
            results['quality_neurons']['top_100_enrichment'][:10], 1
        ):
            f.write(f"{rank:<6} {neuron_id:<12} {score:>+10.6f}\n")

        f.write("\n")
        f.write("KEY FINDINGS\n")
        f.write("-" * 80 + "\n")

        top_lang = sorted_langs[0]
        bottom_lang = sorted_langs[-1]

        f.write(f"1. Spanish's success is driven by activating quality "
                f"neurons more in\n")
        f.write(f"   correct samples vs incorrect samples.\n\n")

        f.write(f"2. The quality neurons generalize across languages:\n")
        f.write(f"   r = {results['validation']['correlation_r']:+.3f} "
                f"correlation with accuracy.\n\n")

        f.write(f"3. {top_lang[0]} shows the highest quality neuron usage "
                f"difference\n")
        f.write(f"   ({top_lang[1]['activation_diff']:+.3f}), while "
                f"{bottom_lang[0]} shows the lowest\n")
        f.write(f"   ({bottom_lang[1]['activation_diff']:+.3f}).\n\n")

        f.write(f"4. {'Universal' if is_universal else 'Specialized'} "
                f"neurons dominate, suggesting quality is mainly\n")
        f.write(f"   {'language-agnostic' if is_universal else 'language-specific'}.\n\n")

        f.write("=" * 80 + "\n")

    print(f"Saved report to {report_path}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Identify High-Quality Reasoning Neurons"
    )
    add_config_args(parser)
    args = parser.parse_args()

    cfg = load_config(args)
    cfg.setup_nad_path()
    cfg.validate()

    output_dir = cfg.ensure_output_dir("quality_neurons")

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
    print("High-Quality Reasoning Neurons Analysis")
    print("=" * 80)

    # Load cache
    print(f"\nLoading cache from: {cfg.cache_root}")
    cache = CacheReader(str(cfg.cache_root))
    print(f"Cache loaded: {cache.num_runs()} runs")

    # Load metadata
    meta = load_meta(cfg.cache_root)

    # Load evaluation data
    problem_correctness, problem_completeness = load_evaluation_data(cfg)

    # Extract neurons by correctness and language
    lang_neuron_data = extract_neurons_by_correctness(
        cache, meta, problem_correctness, problem_completeness
    )

    # Identify Spanish-enriched neurons
    quality_neurons, enrichment_scores = identify_spanish_enriched_neurons(
        lang_neuron_data, top_k=500
    )

    # Validate across languages
    validation_results, r, p = validate_neurons_across_languages(
        lang_neuron_data, quality_neurons
    )

    # Analyze specialization
    specialization_results = analyze_neuron_specialization(
        lang_neuron_data, quality_neurons
    )

    # Create visualizations
    create_visualizations(
        validation_results, specialization_results, enrichment_scores,
        r, p, output_dir
    )

    # Save results
    save_analysis_results(
        quality_neurons, enrichment_scores, validation_results,
        specialization_results, r, p, output_dir
    )

    print("\n" + "=" * 80)
    print("Analysis complete!")
    print("=" * 80)
    print(f"\nResults saved to: {output_dir}")
    print(f"  - quality_neurons_analysis.png")
    print(f"  - quality_neurons_results.json")
    print(f"  - quality_neurons_report.txt")


if __name__ == "__main__":
    main()
