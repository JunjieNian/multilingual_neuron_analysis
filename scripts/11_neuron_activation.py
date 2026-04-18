#!/usr/bin/env python3
"""
Multilingual Neuron Activation Analysis.

Analyzes neuron activation patterns per language:
1. Activation statistics (neuron count, density, unique neurons per language)
2. Inter-language neuron overlap (Jaccard similarity)
3. TF-IDF vector analysis (neurons as words, languages as documents)
4. Visualization: heatmaps, clustering, dimensionality reduction
"""

import sys
import argparse
import json
import os
import math
from collections import defaultdict, Counter
from pathlib import Path
from typing import Dict, List, Set, Tuple

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from scipy.cluster.hierarchy import dendrogram, linkage
from scipy.spatial.distance import pdist, squareform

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

def load_cache_and_metadata(cfg):
    """Load cache and metadata."""
    print("[1/7] Loading MUI Cache and metadata...")

    if CacheReader is None:
        raise ImportError(
            "nad.core.views.reader.CacheReader is not available. "
            "Ensure NAD_Next is on sys.path (check nad_next_path in config.yaml)."
        )

    # Load cache
    cache = CacheReader(str(cfg.cache_root))
    num_runs = cache.num_runs()
    print(f"  Cache loaded: {num_runs} runs")

    # Load evaluation data for language info
    eval_results = load_eval_data(cfg.eval_file)

    # Load meta.json for run_index mapping
    meta = load_meta(cfg.cache_root)

    # Build problem_id to run_index mapping (use array position)
    problem_to_run = {}
    for idx, sample in enumerate(meta['samples']):
        problem_id = sample['problem_id']
        problem_to_run[problem_id] = idx

    # Build run_index to language mapping
    run_to_lang = {}
    for record in eval_results:
        problem_id = record.get('problem_id', '')

        lang = record.get('language', record.get('lang', ''))
        if not lang and '-' in problem_id:
            lang = extract_language(problem_id)

        if problem_id in problem_to_run:
            run_index = problem_to_run[problem_id]
            run_to_lang[run_index] = lang

    print(f"  Language mapping: {len(run_to_lang)} runs")
    print(f"  Languages found: {sorted(set(run_to_lang.values()))}")

    return cache, run_to_lang


# ---------------------------------------------------------------------------
# Neuron extraction
# ---------------------------------------------------------------------------

def extract_language_neurons(cache, run_to_lang):
    """Extract per-language neuron activation data."""
    print("\n[2/7] Extracting per-language neuron activations...")

    language_neurons = defaultdict(list)      # {lang: [set of neurons per sample]}
    language_all_neurons = defaultdict(set)   # {lang: set of all activated neurons}

    total_runs = cache.num_runs()
    row_ptr = cache.row_ptr
    keys = cache.keys

    for run_idx in range(total_runs):
        if run_idx % 500 == 0:
            print(f"  Processing {run_idx}/{total_runs} runs...")

        lang = run_to_lang.get(run_idx)
        if not lang:
            continue

        start, end = row_ptr[run_idx], row_ptr[run_idx + 1]
        activated_neurons = set(keys[start:end])

        language_neurons[lang].append(activated_neurons)
        language_all_neurons[lang].update(activated_neurons)

    print(f"  Extraction complete: {len(language_neurons)} languages")

    for lang in sorted(language_neurons.keys()):
        n_samples = len(language_neurons[lang])
        n_unique = len(language_all_neurons[lang])
        avg_activated = np.mean([len(neurons) for neurons in language_neurons[lang]])
        print(f"  {lang}: {n_samples} samples, {n_unique} unique neurons, "
              f"avg {avg_activated:.0f} activated/sample")

    return language_neurons, language_all_neurons


# ---------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------

def calculate_activation_statistics(language_neurons, language_all_neurons):
    """Compute activation statistics per language."""
    print("\n[3/7] Computing activation statistics...")

    stats = {}

    for lang in sorted(language_neurons.keys()):
        samples = language_neurons[lang]
        all_neurons = language_all_neurons[lang]

        activations_per_sample = [len(neurons) for neurons in samples]

        stats[lang] = {
            'n_samples': len(samples),
            'unique_neurons': len(all_neurons),
            'avg_activations': np.mean(activations_per_sample),
            'std_activations': np.std(activations_per_sample),
            'min_activations': np.min(activations_per_sample),
            'max_activations': np.max(activations_per_sample),
            'median_activations': np.median(activations_per_sample),
            'total_activations': sum(activations_per_sample)
        }

    print("  Statistics computed.")
    return stats


def calculate_language_overlap_matrix(language_all_neurons):
    """Compute inter-language neuron overlap matrix (Jaccard similarity)."""
    print("\n[4/7] Computing inter-language neuron overlap...")

    languages = sorted(language_all_neurons.keys())
    n_langs = len(languages)

    overlap_matrix = np.zeros((n_langs, n_langs))

    for i, lang1 in enumerate(languages):
        for j, lang2 in enumerate(languages):
            neurons1 = language_all_neurons[lang1]
            neurons2 = language_all_neurons[lang2]

            if i == j:
                overlap_matrix[i, j] = 1.0
            else:
                intersection = len(neurons1 & neurons2)
                union = len(neurons1 | neurons2)
                overlap_matrix[i, j] = intersection / union if union > 0 else 0

    print(f"  Overlap matrix: {n_langs}x{n_langs}")
    return overlap_matrix, languages


# ---------------------------------------------------------------------------
# TF-IDF
# ---------------------------------------------------------------------------

def build_tfidf_matrix(language_neurons, language_all_neurons):
    """Build TF-IDF matrix (neurons as terms, languages as documents)."""
    print("\n[5/7] Building TF-IDF matrix...")

    languages = sorted(language_all_neurons.keys())

    all_neurons_global = set()
    for neurons in language_all_neurons.values():
        all_neurons_global.update(neurons)

    neuron_list = sorted(all_neurons_global)
    neuron_to_idx = {n: i for i, n in enumerate(neuron_list)}

    print(f"  Total neurons: {len(neuron_list)}")

    # IDF: how many languages each neuron appears in
    neuron_lang_count = Counter()
    for neurons in language_all_neurons.values():
        for neuron in neurons:
            neuron_lang_count[neuron] += 1

    n_languages = len(languages)

    tfidf_matrix = np.zeros((n_languages, len(neuron_list)))

    for lang_idx, lang in enumerate(languages):
        samples = language_neurons[lang]
        n_samples = len(samples)

        neuron_activation_count = Counter()
        for sample_neurons in samples:
            for neuron in sample_neurons:
                neuron_activation_count[neuron] += 1

        for neuron, count in neuron_activation_count.items():
            neuron_idx = neuron_to_idx[neuron]
            tf = count / n_samples
            idf = math.log(n_languages / neuron_lang_count[neuron])
            tfidf_matrix[lang_idx, neuron_idx] = tf * idf

    print(f"  TF-IDF matrix: {n_languages} languages x {len(neuron_list)} neurons")

    return tfidf_matrix, languages, neuron_list


# ---------------------------------------------------------------------------
# Visualization
# ---------------------------------------------------------------------------

def visualize_results(stats, overlap_matrix, languages, tfidf_matrix,
                      language_all_neurons, output_dir):
    """Generate visualizations."""
    print("\n[6/7] Generating visualizations...")

    fig = plt.figure(figsize=(24, 18))

    # 1. Unique neurons by language
    ax1 = plt.subplot(3, 4, 1)
    langs = sorted(stats.keys())
    unique_neurons = [stats[lang]['unique_neurons'] for lang in langs]
    colors = plt.cm.tab20(np.linspace(0, 1, len(langs)))

    bars = ax1.barh(range(len(langs)), unique_neurons, color=colors,
                    edgecolor='black', alpha=0.8)
    ax1.set_yticks(range(len(langs)))
    ax1.set_yticklabels([LANGUAGE_NAMES.get(l, l) for l in langs], fontsize=9)
    ax1.set_xlabel('Unique Neurons Activated', fontsize=11, fontweight='bold')
    ax1.set_title('Unique Neurons by Language', fontsize=12, fontweight='bold')
    ax1.grid(alpha=0.3, axis='x')
    for i, (bar, val) in enumerate(zip(bars, unique_neurons)):
        ax1.text(val + 100, i, f'{val:,}', va='center', fontsize=8)

    # 2. Average activations per sample
    ax2 = plt.subplot(3, 4, 2)
    avg_activations = [stats[lang]['avg_activations'] for lang in langs]
    bars = ax2.barh(range(len(langs)), avg_activations, color=colors,
                    edgecolor='black', alpha=0.8)
    ax2.set_yticks(range(len(langs)))
    ax2.set_yticklabels([LANGUAGE_NAMES.get(l, l) for l in langs], fontsize=9)
    ax2.set_xlabel('Avg Activations per Sample', fontsize=11, fontweight='bold')
    ax2.set_title('Average Neuron Activations', fontsize=12, fontweight='bold')
    ax2.grid(alpha=0.3, axis='x')
    for i, (bar, val) in enumerate(zip(bars, avg_activations)):
        ax2.text(val + 50, i, f'{val:.0f}', va='center', fontsize=8)

    # 3. Overlap heatmap
    ax3 = plt.subplot(3, 4, 3)
    lang_labels = [LANGUAGE_NAMES.get(l, l) for l in languages]
    im = ax3.imshow(overlap_matrix, cmap='RdYlGn', aspect='auto', vmin=0, vmax=1)
    ax3.set_xticks(range(len(languages)))
    ax3.set_yticks(range(len(languages)))
    ax3.set_xticklabels(lang_labels, rotation=90, fontsize=8)
    ax3.set_yticklabels(lang_labels, fontsize=8)
    ax3.set_title('Language Overlap (Jaccard)', fontsize=12, fontweight='bold')
    cbar = plt.colorbar(im, ax=ax3)
    cbar.set_label('Jaccard Similarity', fontsize=10)

    # 4. Activation density scatter
    ax4 = plt.subplot(3, 4, 4)
    unique_vals = [stats[lang]['unique_neurons'] for lang in langs]
    avg_vals = [stats[lang]['avg_activations'] for lang in langs]
    scatter = ax4.scatter(unique_vals, avg_vals, c=range(len(langs)),
                          cmap='tab20', s=200, alpha=0.7,
                          edgecolors='black', linewidth=1.5)
    for i, lang in enumerate(langs):
        ax4.text(unique_vals[i], avg_vals[i], LANGUAGE_NAMES.get(lang, lang),
                 fontsize=7, ha='center', va='center', fontweight='bold')
    ax4.set_xlabel('Unique Neurons', fontsize=11, fontweight='bold')
    ax4.set_ylabel('Avg Activations/Sample', fontsize=11, fontweight='bold')
    ax4.set_title('Activation Density Pattern', fontsize=12, fontweight='bold')
    ax4.grid(alpha=0.3)

    # 5. TF-IDF PCA
    ax5 = plt.subplot(3, 4, 5)
    pca = PCA(n_components=2)
    tfidf_pca = pca.fit_transform(tfidf_matrix)
    scatter = ax5.scatter(tfidf_pca[:, 0], tfidf_pca[:, 1],
                          c=range(len(languages)), cmap='tab20',
                          s=200, alpha=0.7, edgecolors='black', linewidth=1.5)
    for i, lang in enumerate(languages):
        ax5.text(tfidf_pca[i, 0], tfidf_pca[i, 1], LANGUAGE_NAMES.get(lang, lang),
                 fontsize=9, ha='center', va='center', fontweight='bold')
    ax5.set_xlabel(f'PC1 ({pca.explained_variance_ratio_[0]*100:.1f}%)',
                   fontsize=11, fontweight='bold')
    ax5.set_ylabel(f'PC2 ({pca.explained_variance_ratio_[1]*100:.1f}%)',
                   fontsize=11, fontweight='bold')
    ax5.set_title('TF-IDF PCA (Language Clustering)', fontsize=12, fontweight='bold')
    ax5.grid(alpha=0.3)

    # 6. TF-IDF t-SNE
    ax6 = plt.subplot(3, 4, 6)
    tsne = TSNE(n_components=2, random_state=42,
                perplexity=min(5, len(languages) - 1))
    tfidf_tsne = tsne.fit_transform(tfidf_matrix)
    scatter = ax6.scatter(tfidf_tsne[:, 0], tfidf_tsne[:, 1],
                          c=range(len(languages)), cmap='tab20',
                          s=200, alpha=0.7, edgecolors='black', linewidth=1.5)
    for i, lang in enumerate(languages):
        ax6.text(tfidf_tsne[i, 0], tfidf_tsne[i, 1], LANGUAGE_NAMES.get(lang, lang),
                 fontsize=9, ha='center', va='center', fontweight='bold')
    ax6.set_xlabel('t-SNE Dimension 1', fontsize=11, fontweight='bold')
    ax6.set_ylabel('t-SNE Dimension 2', fontsize=11, fontweight='bold')
    ax6.set_title('TF-IDF t-SNE (Language Clustering)', fontsize=12, fontweight='bold')
    ax6.grid(alpha=0.3)

    # 7. Hierarchical clustering dendrogram
    ax7 = plt.subplot(3, 4, 7)
    distance_matrix = 1 - overlap_matrix
    condensed_dist = squareform(distance_matrix)
    linkage_matrix = linkage(condensed_dist, method='average')
    dendrogram(linkage_matrix, labels=lang_labels, ax=ax7,
               orientation='right', color_threshold=0)
    ax7.set_xlabel('Distance (1 - Jaccard)', fontsize=11, fontweight='bold')
    ax7.set_title('Hierarchical Clustering', fontsize=12, fontweight='bold')
    ax7.grid(alpha=0.3, axis='x')

    # 8. Activation variance
    ax8 = plt.subplot(3, 4, 8)
    std_vals = [stats[lang]['std_activations'] for lang in langs]
    bars = ax8.barh(range(len(langs)), std_vals, color=colors,
                    edgecolor='black', alpha=0.8)
    ax8.set_yticks(range(len(langs)))
    ax8.set_yticklabels([LANGUAGE_NAMES.get(l, l) for l in langs], fontsize=9)
    ax8.set_xlabel('Std Dev of Activations', fontsize=11, fontweight='bold')
    ax8.set_title('Activation Variance', fontsize=12, fontweight='bold')
    ax8.grid(alpha=0.3, axis='x')

    # 9. Language-specific neuron ratio
    ax9 = plt.subplot(3, 4, 9)
    all_neurons_by_lang = {lang: language_all_neurons[lang] for lang in langs}
    exclusive_ratios = []
    for lang in langs:
        lang_neurons = all_neurons_by_lang[lang]
        other_neurons = set()
        for other_lang, neurons in all_neurons_by_lang.items():
            if other_lang != lang:
                other_neurons.update(neurons)
        exclusive = lang_neurons - other_neurons
        ratio = len(exclusive) / len(lang_neurons) if len(lang_neurons) > 0 else 0
        exclusive_ratios.append(ratio * 100)

    bars = ax9.barh(range(len(langs)), exclusive_ratios, color=colors,
                    edgecolor='black', alpha=0.8)
    ax9.set_yticks(range(len(langs)))
    ax9.set_yticklabels([LANGUAGE_NAMES.get(l, l) for l in langs], fontsize=9)
    ax9.set_xlabel('Exclusive Neurons (%)', fontsize=11, fontweight='bold')
    ax9.set_title('Language-Specific Neurons', fontsize=12, fontweight='bold')
    ax9.grid(alpha=0.3, axis='x')
    for i, (bar, val) in enumerate(zip(bars, exclusive_ratios)):
        ax9.text(val + 0.1, i, f'{val:.1f}%', va='center', fontsize=8)

    # 10. Average overlap ranking
    ax10 = plt.subplot(3, 4, 10)
    avg_overlaps = []
    for i, lang in enumerate(languages):
        overlaps = [overlap_matrix[i, j] for j in range(len(languages)) if i != j]
        avg_overlaps.append(np.mean(overlaps))
    lang_overlap_sorted = sorted(zip(languages, avg_overlaps),
                                 key=lambda x: x[1], reverse=True)
    langs_sorted = [l for l, _ in lang_overlap_sorted]
    overlaps_sorted = [o for _, o in lang_overlap_sorted]
    colors_sorted = [colors[langs.index(l)] for l in langs_sorted]
    bars = ax10.barh(range(len(langs_sorted)), overlaps_sorted,
                     color=colors_sorted, edgecolor='black', alpha=0.8)
    ax10.set_yticks(range(len(langs_sorted)))
    ax10.set_yticklabels([LANGUAGE_NAMES.get(l, l) for l in langs_sorted], fontsize=9)
    ax10.set_xlabel('Avg Overlap with Others', fontsize=11, fontweight='bold')
    ax10.set_title('Language Generality Ranking', fontsize=12, fontweight='bold')
    ax10.grid(alpha=0.3, axis='x')
    for i, (bar, val) in enumerate(zip(bars, overlaps_sorted)):
        ax10.text(val + 0.005, i, f'{val:.3f}', va='center', fontsize=8)

    # 11. Activation range (min-max)
    ax11 = plt.subplot(3, 4, 11)
    min_vals = [stats[lang]['min_activations'] for lang in langs]
    max_vals = [stats[lang]['max_activations'] for lang in langs]
    median_vals = [stats[lang]['median_activations'] for lang in langs]
    for i, lang in enumerate(langs):
        ax11.plot([min_vals[i], max_vals[i]], [i, i], 'o-',
                  color=colors[i], linewidth=2, markersize=6, alpha=0.7)
        ax11.plot(median_vals[i], i, 's', color='red', markersize=8,
                  markeredgecolor='black', markeredgewidth=1)
    ax11.set_yticks(range(len(langs)))
    ax11.set_yticklabels([LANGUAGE_NAMES.get(l, l) for l in langs], fontsize=9)
    ax11.set_xlabel('Activations per Sample', fontsize=11, fontweight='bold')
    ax11.set_title('Activation Range (Min-Median-Max)', fontsize=12, fontweight='bold')
    ax11.grid(alpha=0.3, axis='x')
    ax11.legend(['Range', 'Median'], loc='best', fontsize=8)

    # 12. TF-IDF L2 norm (language specificity strength)
    ax12 = plt.subplot(3, 4, 12)
    tfidf_norms = np.linalg.norm(tfidf_matrix, axis=1)
    bars = ax12.barh(range(len(languages)), tfidf_norms, color=colors,
                     edgecolor='black', alpha=0.8)
    ax12.set_yticks(range(len(languages)))
    ax12.set_yticklabels([LANGUAGE_NAMES.get(l, l) for l in languages], fontsize=9)
    ax12.set_xlabel('TF-IDF L2 Norm', fontsize=11, fontweight='bold')
    ax12.set_title('Language Specificity Strength', fontsize=12, fontweight='bold')
    ax12.grid(alpha=0.3, axis='x')

    plt.suptitle('Multilingual Neuron Activation Analysis (MUI Cache)',
                 fontsize=16, fontweight='bold', y=0.995)
    plt.tight_layout()

    output_file = output_dir / 'language_neuron_activation_analysis.png'
    plt.savefig(str(output_file), dpi=150, bbox_inches='tight')
    print(f"  Visualization saved: {output_file}")

    return all_neurons_by_lang, exclusive_ratios


# ---------------------------------------------------------------------------
# Save results
# ---------------------------------------------------------------------------

def save_analysis_results(stats, overlap_matrix, languages, tfidf_matrix,
                          all_neurons_by_lang, exclusive_ratios, cfg, output_dir):
    """Save analysis results to JSON and text report."""
    print("\n[7/7] Saving analysis results...")

    results = {
        'metadata': {
            'cache_root': str(cfg.cache_root),
            'eval_file': str(cfg.eval_file),
            'n_languages': len(languages),
            'languages': languages
        },
        'activation_statistics': {},
        'overlap_matrix': overlap_matrix.tolist(),
        'language_labels': languages,
        'tfidf_summary': {}
    }

    # Activation statistics (convert numpy types to native Python)
    for lang in sorted(stats.keys()):
        lang_stats = stats[lang].copy()
        for key, val in lang_stats.items():
            if isinstance(val, (np.integer, np.floating)):
                lang_stats[key] = float(val) if isinstance(val, np.floating) else int(val)
        results['activation_statistics'][lang] = {
            'language_name': LANGUAGE_NAMES.get(lang, lang),
            **lang_stats
        }

    # TF-IDF summary
    tfidf_norms = np.linalg.norm(tfidf_matrix, axis=1)
    for i, lang in enumerate(languages):
        results['tfidf_summary'][lang] = {
            'l2_norm': float(tfidf_norms[i]),
            'mean_tfidf': float(np.mean(tfidf_matrix[i])),
            'max_tfidf': float(np.max(tfidf_matrix[i])),
            'nonzero_features': int(np.count_nonzero(tfidf_matrix[i]))
        }

    # Save JSON
    output_file = output_dir / 'language_neuron_activation_results.json'
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"  Results saved: {output_file}")

    # Save text report
    report_file = output_dir / 'analysis_report.txt'
    with open(report_file, 'w', encoding='utf-8') as f:
        f.write("=" * 80 + "\n")
        f.write("Multilingual Neuron Activation Analysis Report\n")
        f.write("=" * 80 + "\n\n")

        f.write("1. ACTIVATION STATISTICS BY LANGUAGE\n")
        f.write("-" * 80 + "\n")
        for lang in sorted(stats.keys()):
            s = stats[lang]
            f.write(f"\n{LANGUAGE_NAMES.get(lang, lang)} ({lang}):\n")
            f.write(f"  Samples: {s['n_samples']}\n")
            f.write(f"  Unique neurons: {s['unique_neurons']:,}\n")
            f.write(f"  Avg activations/sample: {s['avg_activations']:.1f} "
                    f"+/- {s['std_activations']:.1f}\n")
            f.write(f"  Range: [{s['min_activations']}, {s['max_activations']}]\n")
            f.write(f"  Median: {s['median_activations']:.1f}\n")

        f.write("\n\n2. LANGUAGE OVERLAP SUMMARY\n")
        f.write("-" * 80 + "\n")
        for i, lang in enumerate(languages):
            overlaps = [overlap_matrix[i, j]
                        for j in range(len(languages)) if i != j]
            avg_overlap = np.mean(overlaps)
            max_overlap = max(overlaps)
            max_idx = overlaps.index(max_overlap)
            max_overlap_lang = languages[max_idx if max_idx < i else max_idx + 1]

            f.write(f"\n{LANGUAGE_NAMES.get(lang, lang)}:\n")
            f.write(f"  Avg overlap with others: {avg_overlap:.3f}\n")
            f.write(f"  Most similar to: "
                    f"{LANGUAGE_NAMES.get(max_overlap_lang, max_overlap_lang)} "
                    f"({max_overlap:.3f})\n")

        f.write("\n\n3. LANGUAGE-SPECIFIC NEURONS\n")
        f.write("-" * 80 + "\n")
        langs_sorted_keys = sorted(stats.keys())
        for i, lang in enumerate(langs_sorted_keys):
            f.write(f"{LANGUAGE_NAMES.get(lang, lang)}: "
                    f"{exclusive_ratios[i]:.2f}% exclusive\n")

        f.write("\n\n4. TF-IDF ANALYSIS\n")
        f.write("-" * 80 + "\n")
        tfidf_norms = np.linalg.norm(tfidf_matrix, axis=1)
        for i, lang in enumerate(languages):
            f.write(f"\n{LANGUAGE_NAMES.get(lang, lang)}:\n")
            f.write(f"  TF-IDF L2 norm: {tfidf_norms[i]:.2f}\n")
            f.write(f"  Mean TF-IDF: {np.mean(tfidf_matrix[i]):.4f}\n")
            f.write(f"  Max TF-IDF: {np.max(tfidf_matrix[i]):.4f}\n")

    print(f"  Report saved: {report_file}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Multilingual Neuron Activation Analysis"
    )
    add_config_args(parser)
    args = parser.parse_args()

    cfg = load_config(args)
    cfg.setup_nad_path()
    cfg.validate()

    output_dir = cfg.ensure_output_dir("language_neuron_activation")

    print("=" * 80)
    print("Multilingual Neuron Activation Analysis (MUI Cache)")
    print("=" * 80)
    print()

    # Load data
    cache, run_to_lang = load_cache_and_metadata(cfg)

    # Extract language neurons
    language_neurons, language_all_neurons = extract_language_neurons(
        cache, run_to_lang
    )

    # Compute statistics
    stats = calculate_activation_statistics(language_neurons, language_all_neurons)

    # Compute overlap
    overlap_matrix, languages = calculate_language_overlap_matrix(language_all_neurons)

    # Build TF-IDF
    tfidf_matrix, languages, neuron_list = build_tfidf_matrix(
        language_neurons, language_all_neurons
    )

    # Visualize
    all_neurons_by_lang, exclusive_ratios = visualize_results(
        stats, overlap_matrix, languages, tfidf_matrix,
        language_all_neurons, output_dir
    )

    # Save results
    save_analysis_results(
        stats, overlap_matrix, languages, tfidf_matrix,
        all_neurons_by_lang, exclusive_ratios, cfg, output_dir
    )

    print()
    print("=" * 80)
    print("Multilingual neuron activation analysis complete!")
    print("=" * 80)
    print()
    print(f"Output directory: {output_dir}")
    print("  - language_neuron_activation_analysis.png")
    print("  - language_neuron_activation_results.json")
    print("  - analysis_report.txt")


if __name__ == '__main__':
    main()
