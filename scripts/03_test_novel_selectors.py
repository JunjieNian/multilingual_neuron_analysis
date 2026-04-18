#!/usr/bin/env python3
"""
Test novel multilingual-aware selectors.

Based on findings from scripts 01 and 02, designs and evaluates new selectors:
1. LanguageDiversitySelector   - Language diversity selector
2. HighAccuracyLanguageSelector - High-accuracy language selector
3. CrossLanguageConsistencySelector - Cross-language consistency selector
4. LowEntropyPreferenceSelector - Low-entropy preference selector
5. HybridMultilingualSelector  - Hybrid multilingual selector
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

# NAD imports (require NAD_Next on sys.path)
try:
    from nad.core.views.reader import CacheReader, ViewSpec, CutSpec, CutType, Order
    from nad.core.distance.engine import DistanceEngine, DistanceSpec
    from nad.core.selectors.base import Selector
except ImportError as e:
    print(f"ERROR: Cannot import NAD components: {e}")
    print("  Ensure NAD_Next is on sys.path (set nad_next_path in config.yaml).")
    sys.exit(1)

# Language accuracy ranking from script 01 findings
LANGUAGE_ACCURACY_RANKING = {
    'ko': 0.224, 'ru': 0.224,  # Highest
    'pt': 0.216, 'de': 0.200, 'it': 0.192,
    'en': 0.184, 'fr': 0.184, 'zh': 0.184,
    'ms': 0.176, 'es': 0.176, 'te': 0.176,
    'ar': 0.168, 'bn': 0.160, 'id': 0.152,
    'vi': 0.144, 'ja': 0.144, 'th': 0.136,
    'sw': 0.112  # Lowest
}


# ============ Novel Selector Implementations ============

class LanguageDiversitySelector(Selector):
    """
    Language diversity selector: prefers samples from rarer languages.
    Strategy: compute language "rarity"-weighted distance for each sample.
    """
    def __init__(self, language_map, diversity_weight=2.0):
        self.language_map = language_map  # idx -> language
        self.diversity_weight = diversity_weight

    def select(self, D, run_stats):
        n = D.shape[0]
        if n <= 1:
            return 0

        # Count language distribution within the current group
        lang_counts = Counter([self.language_map[idx] for idx in range(n)])
        total = sum(lang_counts.values())

        # Compute rarity weight for each sample (less frequent language = higher weight)
        diversity_scores = np.array([
            1.0 / (lang_counts[self.language_map[idx]] / total)
            for idx in range(n)
        ])

        # Weighted distance: low distance + rare language = high score
        mean_dist = D.mean(axis=1)
        # Normalize
        if mean_dist.max() > 0:
            mean_dist = mean_dist / mean_dist.max()
        if diversity_scores.max() > 0:
            diversity_scores = diversity_scores / diversity_scores.max()

        # Combined score: low distance + high diversity
        scores = -mean_dist * 0.5 + diversity_scores * self.diversity_weight

        return int(np.argmax(scores))


class HighAccuracyLanguageSelector(Selector):
    """
    High-accuracy language selector: prefers samples from high-accuracy languages.
    Strategy: weight by historical language accuracy.
    """
    def __init__(self, language_map, language_accuracy):
        self.language_map = language_map
        self.language_accuracy = language_accuracy

    def select(self, D, run_stats):
        n = D.shape[0]
        if n <= 1:
            return 0

        # Get language accuracy for each sample
        lang_scores = np.array([
            self.language_accuracy.get(self.language_map[idx], 0.15)
            for idx in range(n)
        ])

        # Compute medoid distance
        mean_dist = D.mean(axis=1)
        if mean_dist.max() > 0:
            mean_dist = mean_dist / mean_dist.max()
        if lang_scores.max() > 0:
            lang_scores = lang_scores / lang_scores.max()

        # Combined score: low distance + high language accuracy
        scores = -mean_dist * 0.4 + lang_scores * 0.6

        return int(np.argmax(scores))


class CrossLanguageConsistencySelector(Selector):
    """
    Cross-language consistency selector: picks the sample with the most
    balanced distances to different language groups.
    Strategy: minimize std-dev of per-language average distances.
    """
    def __init__(self, language_map):
        self.language_map = language_map

    def select(self, D, run_stats):
        n = D.shape[0]
        if n <= 1:
            return 0

        # For each sample, compute average distance to each language group
        consistency_scores = []
        for i in range(n):
            lang_distances = defaultdict(list)
            for j in range(n):
                if i != j:
                    lang_distances[self.language_map[j]].append(D[i, j])

            # Compute std of cross-language distances (lower = more consistent)
            if lang_distances:
                avg_distances = [np.mean(dists) for dists in lang_distances.values()]
                consistency = -np.std(avg_distances) if len(avg_distances) > 1 else 0
            else:
                consistency = 0
            consistency_scores.append(consistency)

        return int(np.argmax(consistency_scores))


class LowEntropyPreferenceSelector(Selector):
    """
    Low-entropy preference selector: prefers samples with low token entropy
    (high certainty), if token entropy data is available.
    Strategy: combine neuron distance with token certainty.
    """
    def __init__(self, cache_reader, sample_indices):
        self.cache_reader = cache_reader
        self.sample_indices = sample_indices

    def select(self, D, run_stats):
        n = D.shape[0]
        if n <= 1:
            return 0

        # Try to get average entropy for each sample
        entropy_scores = []
        for idx in range(n):
            global_idx = self.sample_indices[idx]
            try:
                # Get token entropy data
                token_view = self.cache_reader.get_token_view(global_idx)
                if token_view.tok_neg_entropy is not None:
                    avg_entropy = -np.mean(token_view.tok_neg_entropy)  # Convert back to positive entropy
                    entropy_scores.append(avg_entropy)
                else:
                    entropy_scores.append(1.0)  # Default medium entropy
            except Exception:
                entropy_scores.append(1.0)

        entropy_scores = np.array(entropy_scores)

        # Compute medoid distance
        mean_dist = D.mean(axis=1)
        if mean_dist.max() > 0:
            mean_dist = mean_dist / mean_dist.max()
        if entropy_scores.max() > 0:
            entropy_scores = entropy_scores / entropy_scores.max()

        # Combined score: low distance + low entropy (high certainty)
        scores = -mean_dist * 0.5 - entropy_scores * 0.5

        return int(np.argmax(scores))


class HybridMultilingualSelector(Selector):
    """
    Hybrid multilingual selector: combines multiple strategies.
    Strategy: language diversity + accuracy + medoid distance.
    """
    def __init__(self, language_map, language_accuracy):
        self.language_map = language_map
        self.language_accuracy = language_accuracy

    def select(self, D, run_stats):
        n = D.shape[0]
        if n <= 1:
            return 0

        # 1. Medoid score
        mean_dist = D.mean(axis=1)
        medoid_scores = -mean_dist

        # 2. Language accuracy score
        lang_scores = np.array([
            self.language_accuracy.get(self.language_map[idx], 0.15)
            for idx in range(n)
        ])

        # 3. Language diversity score
        lang_counts = Counter([self.language_map[idx] for idx in range(n)])
        diversity_scores = np.array([
            1.0 / lang_counts[self.language_map[idx]]
            for idx in range(n)
        ])

        # Normalize and combine
        if medoid_scores.max() - medoid_scores.min() > 0:
            medoid_scores = (medoid_scores - medoid_scores.min()) / (medoid_scores.max() - medoid_scores.min())
        if lang_scores.max() > 0:
            lang_scores = lang_scores / lang_scores.max()
        if diversity_scores.max() > 0:
            diversity_scores = diversity_scores / diversity_scores.max()

        # Weighted combination
        scores = medoid_scores * 0.4 + lang_scores * 0.4 + diversity_scores * 0.2

        return int(np.argmax(scores))


# ============ Main Test Flow ============

def main():
    parser = argparse.ArgumentParser(
        description="Test novel multilingual-aware selectors")
    add_config_args(parser)
    args = parser.parse_args()

    cfg = load_config(args)
    cfg.validate()
    cfg.setup_nad_path()
    output_dir = cfg.ensure_output_dir("novel_selectors")

    print("=" * 60)
    print("Multilingual Dataset - Novel Selector Evaluation")
    print("=" * 60)

    # [1/6] Load cache metadata and problem groups
    print("\n[1/6] Loading cache metadata and problem groups...")
    meta = load_meta(cfg.cache_root)
    print(f"  Total samples: {meta['total_samples']}")

    # Build mappings
    idx_to_problem = {}
    idx_to_language = {}
    problem_groups = defaultdict(list)

    for idx, sample in enumerate(meta['samples']):
        problem_id = sample['problem_id']
        idx_to_problem[idx] = problem_id
        idx_to_language[idx] = extract_language(problem_id)
        problem_num = extract_problem_number(problem_id)
        problem_groups[problem_num].append(idx)

    print(f"  Found {len(problem_groups)} problem groups")
    print(f"  Average samples per problem: {np.mean([len(v) for v in problem_groups.values()]):.1f}")

    # [2/6] Load evaluation data
    print("\n[2/6] Loading evaluation data...")
    eval_data = load_eval_data(cfg.eval_file)
    problem_to_accuracy = build_accuracy_map(eval_data)
    print(f"  Loaded accuracy for {len(problem_to_accuracy)} problems")

    # [3/6] Initialize novel selectors
    print("\n[3/6] Initializing 5 novel selectors...")
    reader = CacheReader(str(cfg.cache_root))

    selectors = [
        ("LanguageDiversity", None),  # Created dynamically per group
        ("HighAccuracyLang", None),
        ("CrossLangConsistency", None),
        ("LowEntropyPref", None),
        ("HybridMultilingual", None),
    ]

    print(f"  Prepared {len(selectors)} novel selectors")

    print("\n[4/6] Loading cache...")
    print(f"  Cache loaded: {reader.num_runs()} runs")

    # ViewSpec and DistanceSpec configuration
    vspec = ViewSpec(agg='sum', cut=CutSpec(CutType.MASS, 1.0), order=Order.BY_KEY)
    dspec = DistanceSpec(name='ja', num_threads=16, ja_backend='auto')
    distance_engine = DistanceEngine(dspec)

    # [5/6] Test selectors on each problem group
    print("\n[5/6] Running novel selectors on each problem group...")
    print(f"  {len(problem_groups)} problem groups to process\n")

    selector_selections = defaultdict(list)
    selector_stats = defaultdict(lambda: {
        "total_selections": 0,
        "correct_selections": 0,
        "language_counts": Counter(),
        "accuracy_by_language": defaultdict(list),
    })

    processed_count = 0
    for problem_num, sample_indices in problem_groups.items():
        if len(sample_indices) < 2:
            continue

        processed_count += 1
        if processed_count % 50 == 0:
            print(f"  Progress: {processed_count}/{len(problem_groups)} problem groups")

        # Get views
        views = []
        lengths = []
        for idx in sample_indices:
            v = reader.get_run_view(idx, vspec)
            views.append(v)
            lengths.append(len(v.keys))

        lengths = np.asarray(lengths, dtype=np.int32)
        D = distance_engine.dense_matrix(views)
        run_stats = {"lengths": lengths, "views": views}

        # Create local language mapping
        local_lang_map = {i: idx_to_language[sample_indices[i]] for i in range(len(sample_indices))}

        # Dynamically create selector instances
        current_selectors = [
            ("LanguageDiversity", LanguageDiversitySelector(local_lang_map, diversity_weight=2.0)),
            ("HighAccuracyLang", HighAccuracyLanguageSelector(local_lang_map, LANGUAGE_ACCURACY_RANKING)),
            ("CrossLangConsistency", CrossLanguageConsistencySelector(local_lang_map)),
            ("LowEntropyPref", LowEntropyPreferenceSelector(reader, sample_indices)),
            ("HybridMultilingual", HybridMultilingualSelector(local_lang_map, LANGUAGE_ACCURACY_RANKING)),
        ]

        # Run selectors
        for selector_name, selector in current_selectors:
            try:
                chosen_idx = selector.select(D, run_stats)
                selected_sample_idx = sample_indices[chosen_idx]
                selected_language = idx_to_language[selected_sample_idx]
                selected_problem_id = idx_to_problem[selected_sample_idx]
                selected_accuracy = problem_to_accuracy.get(selected_problem_id, -1)

                selector_selections[selector_name].append({
                    "problem_id": problem_num,
                    "selected_idx": selected_sample_idx,
                    "language": selected_language,
                    "accuracy": selected_accuracy,
                })

                selector_stats[selector_name]["total_selections"] += 1
                if selected_accuracy == 1:
                    selector_stats[selector_name]["correct_selections"] += 1
                selector_stats[selector_name]["language_counts"][selected_language] += 1
                selector_stats[selector_name]["accuracy_by_language"][selected_language].append(selected_accuracy)

            except Exception as e:
                print(f"  WARNING: Problem {problem_num}, selector {selector_name} failed: {e}")
                continue

    print(f"\n  Processing complete: {processed_count} problem groups")

    # [6/6] Analyze results
    print("\n[6/6] Generating statistical analysis...")

    selector_accuracy = {}
    for selector_name in selector_stats.keys():
        stats = selector_stats[selector_name]
        if stats["total_selections"] > 0:
            accuracy = stats["correct_selections"] / stats["total_selections"]
            selector_accuracy[selector_name] = accuracy
        else:
            selector_accuracy[selector_name] = 0.0

    print(f"\n{'='*80}")
    print("Novel Selector Performance Statistics")
    print(f"{'='*80}")
    print(f"{'Selector':<25} {'Total':>8} {'Correct':>8} {'Accuracy':>10} {'Top-3 Languages':>30}")
    print("-" * 80)

    for selector_name in sorted(selector_accuracy.keys(), key=lambda x: -selector_accuracy[x]):
        stats = selector_stats[selector_name]
        acc = selector_accuracy[selector_name]
        total = stats["total_selections"]
        correct = stats["correct_selections"]

        top_langs = stats["language_counts"].most_common(3)
        top_langs_str = ", ".join([f"{lang}({count})" for lang, count in top_langs])

        print(f"{selector_name:<25} {total:>8} {correct:>8} {acc:>9.1%} {top_langs_str:>30}")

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
                        "mean": np.mean(accs) if accs else 0.0,
                        "correct": sum(accs),
                    }
                    for lang, accs in stats["accuracy_by_language"].items()
                }
            }
            for name, stats in selector_stats.items()
        }
    }

    result_path = save_results(results, output_dir, "novel_selector_results")
    print(f"\n  Saved results: {result_path}")

    # Compare with baseline
    print(f"\n{'='*80}")
    print("Comparison with Existing Best Selectors")
    print(f"{'='*80}")
    print("Existing best selectors:")
    print("  ConsensusMin:  25.6%")
    print("  Medoid:        24.8%")
    print("  Baseline:      20.8%")
    print("\nBest novel selector:")
    if selector_accuracy:
        best_new = max(selector_accuracy.items(), key=lambda x: x[1])
        print(f"  {best_new[0]}: {best_new[1]:.1%}")

    print("\n" + "=" * 60)
    print("Novel selector evaluation complete!")
    print("=" * 60)


if __name__ == "__main__":
    main()
