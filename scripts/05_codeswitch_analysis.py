#!/usr/bin/env python3
"""
Code-Switch Analysis for Multilingual Reasoning.

Analyses the effect of code-switching on accuracy for low-resource language
questions.  Code-switching occurs when the model reasons primarily in English
but is forced to incorporate elements of the question language (Arabic, Chinese,
Japanese, etc.).

Core hypotheses:
  H1  Low-resource questions (with code-switch) achieve higher accuracy than
      pure-English questions (no code-switch).
  H2  Among low-resource questions, higher code-switch scores correlate with
      higher accuracy.
  H3  High-CS low-resource questions outperform pure-English questions.

Pipeline:
  1.  Load evaluation data and extract per-sample thinking text.
  2.  Detect character-level language distribution inside <think>...</think>.
  3.  Compute a code-switch score for every non-English sample.
  4.  Group samples by CS level (low / mid / high) and compare accuracy.
  5.  Run hypothesis tests (Pearson correlation, Mann-Whitney U).
  6.  Generate six-panel visualisation and save JSON results.
"""

import argparse
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

# ---------------------------------------------------------------------------
# Project imports
# ---------------------------------------------------------------------------
sys.path.insert(0, str(Path(__file__).parent.parent))
from config import load_config, add_config_args
from utils import (
    extract_language,
    load_eval_data,
    build_accuracy_map,
    setup_plotting,
    save_results,
    LANGUAGE_NAMES,
    detect_language_distribution,
    LANGUAGE_RANGES,
)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
HIGH_RESOURCE_LANGS = ["en"]
LOW_RESOURCE_LANGS = [
    "ar", "zh", "fr", "de", "ja", "ru", "es", "ko", "pt", "it",
    "ms", "te", "bn", "id", "vi", "th", "sw",
]


# ---------------------------------------------------------------------------
# Language detection helpers
# ---------------------------------------------------------------------------

def detect_language_in_text(text: str) -> Dict[str, float]:
    """Detect the approximate ratio of each language in *text*.

    Uses Unicode character ranges to bucket characters into language
    categories.  Returns a dict mapping language keys to ratios (0..1).
    """
    if not text:
        return {}

    total_chars = len(text)
    if total_chars == 0:
        return {}

    lang_counts: Dict[str, int] = {
        "en": 0,
        "zh": 0,
        "ar": 0,
        "ja": 0,
        "ru": 0,
        "digit": 0,
        "space": 0,
        "punct": 0,
        "other": 0,
    }

    for char in text:
        code = ord(char)
        if char.isspace():
            lang_counts["space"] += 1
        elif char.isdigit():
            lang_counts["digit"] += 1
        elif (0x0041 <= code <= 0x005A) or (0x0061 <= code <= 0x007A):
            lang_counts["en"] += 1
        elif 0x4E00 <= code <= 0x9FFF:
            lang_counts["zh"] += 1
        elif 0x0600 <= code <= 0x06FF:
            lang_counts["ar"] += 1
        elif (0x3040 <= code <= 0x309F) or (0x30A0 <= code <= 0x30FF):
            lang_counts["ja"] += 1
        elif 0x0400 <= code <= 0x04FF:
            lang_counts["ru"] += 1
        elif char in '.,;:!?()[]{}"\'-_/\\':
            lang_counts["punct"] += 1
        else:
            lang_counts["other"] += 1

    lang_ratios = {lang: count / total_chars for lang, count in lang_counts.items()}
    return lang_ratios


def extract_thinking_language(generated_text: str) -> Tuple[Optional[str], Dict[str, float]]:
    """Extract the ``<think>...</think>`` section and detect its language mix.

    Returns ``(thinking_text, lang_ratios)``.  If no ``<think>`` tag is found
    the first element is ``None`` and the ratios dict is empty.
    """
    think_match = re.search(r"<think>(.*?)</think>", generated_text, re.DOTALL)
    if not think_match:
        return None, {}

    thinking_text = think_match.group(1)
    lang_ratios = detect_language_in_text(thinking_text)
    return thinking_text, lang_ratios


# ---------------------------------------------------------------------------
# Code-switch scoring
# ---------------------------------------------------------------------------

def calculate_codeswitch_score(
    question_lang: str,
    thinking_lang_ratios: Dict[str, float],
) -> float:
    """Compute a code-switch score for a single sample.

    Logic:
      - English questions always score 0 (no code-switch possible).
      - For non-English questions the score reflects the degree to which the
        model mixes English reasoning with native-language elements.

    Ideal code-switch: English dominates (>0.5) but native elements are
    present (0.05 -- 0.2), indicating that the model understands the question
    in the original language yet reasons in English.

    Scoring formula:
      - High en_ratio + meaningful native_ratio  ->  strong CS
      - High en_ratio but negligible native       ->  moderate CS
      - Low en_ratio (mostly native thinking)     ->  weak CS
    """
    if not thinking_lang_ratios:
        return 0.0

    if question_lang == "en":
        return 0.0

    en_ratio = thinking_lang_ratios.get("en", 0.0)

    # Map question language to the character-detection key.
    lang_mapping = {"ar": "ar", "zh": "zh", "ja": "ja", "ru": "ru"}
    native_lang_key = lang_mapping.get(question_lang, "other")
    if native_lang_key == "other":
        # Latin-script languages (es, fr, pt ...) overlap with 'en' detection.
        native_ratio = 0.0
    else:
        native_ratio = thinking_lang_ratios.get(native_lang_key, 0.0)

    if en_ratio > 0.5:
        if native_ratio > 0.05:
            return en_ratio + native_ratio * 2  # native weighted higher
        else:
            return en_ratio * 0.5
    else:
        return native_ratio * 0.3


# ---------------------------------------------------------------------------
# Main analysis
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Code-switch analysis for multilingual reasoning",
    )
    add_config_args(parser)
    args = parser.parse_args()
    cfg = load_config(args)
    cfg.validate(require_cache=False, require_eval=True)

    OUTPUT_DIR = cfg.ensure_output_dir("codeswitch_analysis")

    # ------------------------------------------------------------------
    # Plotting setup (English labels, no CJK font issues)
    # ------------------------------------------------------------------
    import matplotlib.pyplot as plt
    import seaborn as sns
    setup_plotting()

    # ==================================================================
    # Step 1/5 -- Load evaluation data
    # ==================================================================
    print("=" * 90)
    print("Code-Switch Analysis for Multilingual Reasoning")
    print("Hypothesis: forced code-switching in low-resource questions improves accuracy")
    print("=" * 90)

    print("\n[1/5] Loading evaluation data ...")
    with open(cfg.eval_file, "r", encoding="utf-8") as f:
        raw_eval = json.load(f)

    # Accept both list and {"results": [...]} formats.
    if isinstance(raw_eval, dict) and "results" in raw_eval:
        results = raw_eval["results"]
        test_info = raw_eval.get("test_info", {})
    elif isinstance(raw_eval, list):
        results = raw_eval
        test_info = {}
    else:
        results = []
        test_info = {}

    total_problems = test_info.get("total_problems", len(results))
    model_name = test_info.get("model", "unknown").split("/")[-1]
    prompt_mode = test_info.get("dataset_config", {}).get("prompt_mode", "unknown")

    print(f"  Total samples : {total_problems}")
    print(f"  Model         : {model_name}")
    print(f"  Prompt mode   : {prompt_mode}")

    # ==================================================================
    # Step 2/5 -- Analyse thinking language & code-switch patterns
    # ==================================================================
    print("\n[2/5] Analysing thinking language and code-switch patterns ...")

    analysis_data: List[Dict[str, Any]] = []

    for idx, sample in enumerate(results):
        if idx % 500 == 0:
            print(f"  Progress: {idx}/{len(results)}")

        problem_id = sample.get("problem_id", "")
        question_lang = sample.get("language", extract_language(problem_id))
        ground_truth = sample.get("ground_truth")

        runs = sample.get("runs", [])
        if not runs:
            continue

        generated_text = runs[0].get("generated_text", "")
        stats = sample.get("statistics", {})
        accuracy = stats.get("accuracy", 0.0)
        is_correct = accuracy > 50.0

        thinking_text, thinking_lang_ratios = extract_thinking_language(generated_text)
        codeswitch_score = calculate_codeswitch_score(question_lang, thinking_lang_ratios)

        if thinking_lang_ratios:
            dominant_thinking_lang = max(
                thinking_lang_ratios.items(), key=lambda x: x[1]
            )[0]
        else:
            dominant_thinking_lang = "unknown"

        analysis_data.append(
            {
                "problem_id": problem_id,
                "question_lang": question_lang,
                "is_low_resource": question_lang in LOW_RESOURCE_LANGS,
                "is_correct": is_correct,
                "accuracy": accuracy,
                "thinking_lang_ratios": thinking_lang_ratios,
                "dominant_thinking_lang": dominant_thinking_lang,
                "codeswitch_score": codeswitch_score,
                "has_thinking": thinking_text is not None,
                "thinking_length": len(thinking_text) if thinking_text else 0,
            }
        )

    print(f"\n  Analysis complete: {len(analysis_data)} samples")

    # ==================================================================
    # Step 3/5 -- Statistical analysis
    # ==================================================================
    print("\n[3/5] Statistical analysis ...")

    en_samples = [d for d in analysis_data if d["question_lang"] == "en"]
    low_resource_samples = [d for d in analysis_data if d["is_low_resource"]]

    print(f"\n  Language distribution:")
    print(f"    English questions      : {len(en_samples)}")
    print(f"    Low-resource questions : {len(low_resource_samples)}")

    en_accuracy = (
        np.mean([d["accuracy"] for d in en_samples if d["has_thinking"]]) / 100
    )
    low_resource_accuracy = (
        np.mean([d["accuracy"] for d in low_resource_samples if d["has_thinking"]]) / 100
    )

    print(f"\n  Accuracy comparison:")
    print(f"    English questions      : {en_accuracy:.1%}")
    print(f"    Low-resource questions : {low_resource_accuracy:.1%}")
    diff_pct = low_resource_accuracy - en_accuracy
    print(f"    Difference             : {diff_pct:+.1%}")
    if low_resource_accuracy > en_accuracy:
        rel = (low_resource_accuracy / en_accuracy - 1) * 100
        print(f"    -> Low-resource is HIGHER (relative +{rel:.1f}%)")
    else:
        print(f"    -> Low-resource is LOWER")

    # Thinking language distribution
    print(f"\n  Thinking language distribution:")
    for label, samples in [("English questions", en_samples),
                           ("Low-resource questions", low_resource_samples)]:
        thinking_langs = [d["dominant_thinking_lang"] for d in samples if d["has_thinking"]]
        lang_counts = Counter(thinking_langs)
        print(f"\n    {label}:")
        for lang, count in lang_counts.most_common(5):
            ratio = count / len(thinking_langs) if thinking_langs else 0
            lang_name = LANGUAGE_NAMES.get(lang, lang)
            print(f"      {lang_name:<15s} ({lang}): {count:>5d}  ({ratio:.1%})")

    # ==================================================================
    # Step 4/5 -- Code-switch pattern analysis
    # ==================================================================
    print(f"\n[4/5] Code-switch pattern analysis ...")

    low_resource_with_thinking = [d for d in low_resource_samples if d["has_thinking"]]
    codeswitch_scores = [d["codeswitch_score"] for d in low_resource_with_thinking]

    print(f"\n  Code-switch score statistics (low-resource only):")
    print(f"    Mean   : {np.mean(codeswitch_scores):.3f}")
    print(f"    Std    : {np.std(codeswitch_scores):.3f}")
    print(f"    Median : {np.median(codeswitch_scores):.3f}")
    print(f"    Range  : [{np.min(codeswitch_scores):.3f}, {np.max(codeswitch_scores):.3f}]")

    # Tercile split
    cs_threshold_low = np.percentile(codeswitch_scores, 33)
    cs_threshold_high = np.percentile(codeswitch_scores, 67)

    low_cs = [d for d in low_resource_with_thinking if d["codeswitch_score"] < cs_threshold_low]
    mid_cs = [d for d in low_resource_with_thinking
              if cs_threshold_low <= d["codeswitch_score"] < cs_threshold_high]
    high_cs = [d for d in low_resource_with_thinking if d["codeswitch_score"] >= cs_threshold_high]

    print(f"\n  Code-switch tercile groups:")
    print(f"    Low  CS  (< {cs_threshold_low:.3f}): {len(low_cs):>5d} samples")
    print(f"    Mid  CS                       : {len(mid_cs):>5d} samples")
    print(f"    High CS (>= {cs_threshold_high:.3f}): {len(high_cs):>5d} samples")

    low_cs_acc = np.mean([d["accuracy"] for d in low_cs]) / 100 if low_cs else 0
    mid_cs_acc = np.mean([d["accuracy"] for d in mid_cs]) / 100 if mid_cs else 0
    high_cs_acc = np.mean([d["accuracy"] for d in high_cs]) / 100 if high_cs else 0

    print(f"\n  Accuracy by code-switch level:")
    print(f"    Low  CS : {low_cs_acc:.1%}")
    print(f"    Mid  CS : {mid_cs_acc:.1%}")
    print(f"    High CS : {high_cs_acc:.1%}")

    # ------------------------------------------------------------------
    # Hypothesis testing
    # ------------------------------------------------------------------
    print(f"\n{'=' * 90}")
    print("Hypothesis Testing")
    print(f"{'=' * 90}")

    # H1: low-resource > English
    hypothesis1_validated = low_resource_accuracy > en_accuracy
    print(f"\n  H1: Low-resource accuracy > English accuracy")
    print(f"      Result: {'SUPPORTED' if hypothesis1_validated else 'NOT SUPPORTED'}")
    print(f"      Data  : {low_resource_accuracy:.1%} vs {en_accuracy:.1%}")

    # H2: high CS > low CS
    hypothesis2_validated = high_cs_acc > low_cs_acc
    print(f"\n  H2: High-CS accuracy > Low-CS accuracy")
    print(f"      Result: {'SUPPORTED' if hypothesis2_validated else 'NOT SUPPORTED'}")
    print(f"      Data  : {high_cs_acc:.1%} vs {low_cs_acc:.1%}")

    # H3: high CS low-resource > pure English
    en_samples_with_thinking = [d for d in en_samples if d["has_thinking"]]
    en_acc_thinking = (
        np.mean([d["accuracy"] for d in en_samples_with_thinking]) / 100
        if en_samples_with_thinking else 0
    )
    hypothesis3_validated = high_cs_acc > en_acc_thinking
    print(f"\n  H3: High-CS low-resource > pure English")
    print(f"      Result: {'SUPPORTED' if hypothesis3_validated else 'NOT SUPPORTED'}")
    print(f"      Data  : {high_cs_acc:.1%} vs {en_acc_thinking:.1%}")

    # Pearson correlation (CS score vs accuracy)
    cs_scores_plot = [d["codeswitch_score"] for d in low_resource_with_thinking]
    accs_plot = [d["accuracy"] for d in low_resource_with_thinking]
    pearson_r, pearson_p = np.nan, np.nan
    try:
        from scipy import stats as scipy_stats
        if len(cs_scores_plot) > 2:
            pearson_r, pearson_p = scipy_stats.pearsonr(cs_scores_plot, accs_plot)
            print(f"\n  Pearson correlation (CS score vs accuracy):")
            print(f"      r = {pearson_r:.4f},  p = {pearson_p:.4f}")
    except ImportError:
        print("\n  [scipy not available -- skipping Pearson test]")

    # Mann-Whitney U: high-CS vs low-CS accuracy distributions
    try:
        from scipy import stats as scipy_stats
        if low_cs and high_cs:
            u_stat, u_p = scipy_stats.mannwhitneyu(
                [d["accuracy"] for d in high_cs],
                [d["accuracy"] for d in low_cs],
                alternative="greater",
            )
            print(f"\n  Mann-Whitney U (high-CS > low-CS):")
            print(f"      U = {u_stat:.1f},  p = {u_p:.4f}")
    except ImportError:
        pass

    # ==================================================================
    # Step 5/5 -- Per-language breakdown
    # ==================================================================
    print(f"\n[5/5] Per-language breakdown ...")

    lang_stats: Dict[str, Dict[str, Any]] = defaultdict(
        lambda: {"total": 0, "correct": 0, "avg_codeswitch": [], "dominant_thinking_langs": []}
    )

    for d in analysis_data:
        if not d["has_thinking"]:
            continue
        lang = d["question_lang"]
        lang_stats[lang]["total"] += 1
        if d["is_correct"]:
            lang_stats[lang]["correct"] += 1
        lang_stats[lang]["avg_codeswitch"].append(d["codeswitch_score"])
        lang_stats[lang]["dominant_thinking_langs"].append(d["dominant_thinking_lang"])

    print(
        f"\n  {'Language':<12s} {'Name':<12s} {'Total':>6s} {'Correct':>8s} "
        f"{'Accuracy':>9s} {'Avg CS':>8s} {'Think Lang':>12s}"
    )
    print("  " + "-" * 76)

    sorted_langs = sorted(
        lang_stats.keys(),
        key=lambda x: lang_stats[x]["correct"] / max(lang_stats[x]["total"], 1),
        reverse=True,
    )

    for lang in sorted_langs:
        st = lang_stats[lang]
        total = st["total"]
        correct = st["correct"]
        acc = correct / total if total > 0 else 0
        avg_cs = float(np.mean(st["avg_codeswitch"])) if st["avg_codeswitch"] else 0.0
        think_langs = Counter(st["dominant_thinking_langs"])
        top_think = think_langs.most_common(1)[0][0] if think_langs else "unknown"
        lang_name = LANGUAGE_NAMES.get(lang, lang)
        print(
            f"  {lang:<12s} {lang_name:<12s} {total:>6d} {correct:>8d} "
            f"{acc:>8.1%} {avg_cs:>8.3f} {top_think:>12s}"
        )

    # ==================================================================
    # Visualisation (English labels, fixed font)
    # ==================================================================
    print(f"\n  Generating visualisations ...")

    fig, axes = plt.subplots(2, 3, figsize=(20, 12))

    # ---- Chart 1: English vs Low-Resource Accuracy --------------------
    ax = axes[0, 0]
    categories = ["English\nQuestions", "Low-Resource\nQuestions"]
    accuracies = [en_accuracy * 100, low_resource_accuracy * 100]
    colors = ["steelblue", "coral"]

    ax.bar(categories, accuracies, color=colors, alpha=0.7, width=0.6)
    ax.set_ylabel("Accuracy (%)", fontsize=12)
    ax.set_title("English vs Low-Resource Language Accuracy", fontsize=13, fontweight="bold")
    ax.set_ylim([0, max(accuracies) * 1.3])

    for i, acc_val in enumerate(accuracies):
        ax.text(i, acc_val + 0.5, f"{acc_val:.1f}%", ha="center", fontsize=12, fontweight="bold")

    diff_val = low_resource_accuracy - en_accuracy
    ax.text(
        0.5,
        max(accuracies) * 1.15,
        f"Difference: {diff_val * 100:+.1f}%",
        ha="center",
        fontsize=11,
        bbox=dict(
            boxstyle="round",
            facecolor="yellow" if diff_val > 0 else "lightgray",
            alpha=0.5,
        ),
    )

    # ---- Chart 2: Code-Switch Score Distribution ----------------------
    ax = axes[0, 1]
    ax.hist(codeswitch_scores, bins=50, color="green", alpha=0.6, edgecolor="black")
    ax.set_xlabel("Code-Switch Score", fontsize=12)
    ax.set_ylabel("Frequency", fontsize=12)
    ax.set_title("Code-Switch Score Distribution (Low-Resource)", fontsize=13, fontweight="bold")
    ax.axvline(
        cs_threshold_low,
        color="red",
        linestyle="--",
        linewidth=2,
        label=f"Low threshold: {cs_threshold_low:.2f}",
    )
    ax.axvline(
        cs_threshold_high,
        color="red",
        linestyle="--",
        linewidth=2,
        label=f"High threshold: {cs_threshold_high:.2f}",
    )
    ax.legend(fontsize=10)

    # ---- Chart 3: CS Level vs Accuracy --------------------------------
    ax = axes[0, 2]
    cs_categories = ["Low CS\n(<33%ile)", "Mid CS\n(33-67%ile)", "High CS\n(>67%ile)"]
    cs_accuracies = [low_cs_acc * 100, mid_cs_acc * 100, high_cs_acc * 100]
    cs_colors = ["lightcoral", "gold", "lightgreen"]

    ax.bar(cs_categories, cs_accuracies, color=cs_colors, alpha=0.7, edgecolor="black", width=0.6)
    ax.set_ylabel("Accuracy (%)", fontsize=12)
    ax.set_title("Code-Switch Level vs Accuracy", fontsize=13, fontweight="bold")
    ax.set_ylim([0, max(cs_accuracies) * 1.3])

    for i, acc_val in enumerate(cs_accuracies):
        ax.text(i, acc_val + 0.3, f"{acc_val:.1f}%", ha="center", fontsize=12, fontweight="bold")

    # Annotate trend
    if mid_cs_acc > low_cs_acc and mid_cs_acc > high_cs_acc:
        ax.text(
            1,
            max(cs_accuracies) * 1.15,
            "Inverted-U: Mid CS is BEST!",
            ha="center",
            fontsize=11,
            bbox=dict(boxstyle="round", facecolor="lightgreen", alpha=0.5),
        )
        ax.annotate(
            "",
            xy=(1, mid_cs_acc * 100 + 0.5),
            xytext=(1, max(cs_accuracies) * 1.1),
            arrowprops=dict(arrowstyle="->", color="green", lw=2),
        )
    elif high_cs_acc > low_cs_acc:
        ax.text(
            1,
            max(cs_accuracies) * 1.15,
            "Trend: higher CS -> higher accuracy",
            ha="center",
            fontsize=11,
            bbox=dict(boxstyle="round", facecolor="lightgreen", alpha=0.5),
        )

    # ---- Chart 4: Dominant Thinking Language (low-resource) -----------
    ax = axes[1, 0]
    low_res_thinking_langs = [d["dominant_thinking_lang"] for d in low_resource_with_thinking]
    think_lang_counts = Counter(low_res_thinking_langs)
    top_think_langs = think_lang_counts.most_common(5)

    if top_think_langs:
        t_langs, t_counts = zip(*top_think_langs)
        # Map codes to readable English names
        t_labels = [LANGUAGE_NAMES.get(tl, tl.capitalize()) for tl in t_langs]
        colors_lang = ["steelblue", "gray", "orange", "purple", "brown"][: len(t_labels)]

        ax.barh(range(len(t_labels)), t_counts, color=colors_lang, alpha=0.7)
        ax.set_yticks(range(len(t_labels)))
        ax.set_yticklabels(t_labels, fontsize=11)
        ax.set_xlabel("Count", fontsize=12)
        ax.set_title(
            "Dominant Thinking Language (Low-Resource Questions)",
            fontsize=13,
            fontweight="bold",
        )
        ax.invert_yaxis()

        total_think = sum(t_counts)
        for i, count in enumerate(t_counts):
            ratio = count / total_think * 100
            ax.text(count + 20, i, f"{count} ({ratio:.1f}%)", va="center", fontsize=10)

    # ---- Chart 5: Per-Language Accuracy Ranking -----------------------
    ax = axes[1, 1]
    sorted_lang_list = sorted_langs[:10]
    lang_accs = [
        lang_stats[lang]["correct"] / max(lang_stats[lang]["total"], 1) * 100
        for lang in sorted_lang_list
    ]
    bar_colors = ["steelblue" if lang == "en" else "coral" for lang in sorted_lang_list]
    bar_labels = [
        f"{LANGUAGE_NAMES.get(lang, lang)} ({lang})" for lang in sorted_lang_list
    ]

    ax.barh(range(len(sorted_lang_list)), lang_accs, color=bar_colors, alpha=0.7)
    ax.set_yticks(range(len(sorted_lang_list)))
    ax.set_yticklabels(bar_labels, fontsize=10)
    ax.set_xlabel("Accuracy (%)", fontsize=12)
    ax.set_title("Per-Language Accuracy Ranking (Top 10)", fontsize=13, fontweight="bold")
    ax.invert_yaxis()

    for i, acc_val in enumerate(lang_accs):
        ax.text(acc_val + 0.3, i, f"{acc_val:.1f}%", va="center", fontsize=10)

    # ---- Chart 6: CS Score vs Accuracy Scatter ------------------------
    ax = axes[1, 2]
    ax.scatter(cs_scores_plot, accs_plot, alpha=0.3, s=20, color="blue")
    ax.set_xlabel("Code-Switch Score", fontsize=12)
    ax.set_ylabel("Accuracy (%)", fontsize=12)
    ax.set_title("Code-Switch Score vs Accuracy", fontsize=13, fontweight="bold")

    if len(cs_scores_plot) > 2:
        z = np.polyfit(cs_scores_plot, accs_plot, 2)  # quadratic fit (inverted-U)
        p_poly = np.poly1d(z)
        x_trend = np.linspace(min(cs_scores_plot), max(cs_scores_plot), 100)
        ax.plot(x_trend, p_poly(x_trend), "r-", alpha=0.6, linewidth=2, label="Quadratic fit")

        if not np.isnan(pearson_r):
            ax.text(
                0.05,
                0.95,
                f"Pearson r = {pearson_r:.3f}\np = {pearson_p:.4f}",
                transform=ax.transAxes,
                fontsize=11,
                verticalalignment="top",
                bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.5),
            )
        ax.legend(fontsize=10)

    plt.tight_layout()
    output_png = OUTPUT_DIR / "codeswitch_analysis.png"
    plt.savefig(output_png, bbox_inches="tight", dpi=150)
    print(f"  Saved visualisation: {output_png}")
    plt.close()

    # ==================================================================
    # Save JSON results
    # ==================================================================
    results_summary: Dict[str, Any] = {
        "overall_stats": {
            "total_samples": len(analysis_data),
            "en_samples": len(en_samples),
            "low_resource_samples": len(low_resource_samples),
            "en_accuracy": float(en_accuracy),
            "low_resource_accuracy": float(low_resource_accuracy),
            "accuracy_diff": float(low_resource_accuracy - en_accuracy),
        },
        "codeswitch_analysis": {
            "low_cs_accuracy": float(low_cs_acc),
            "mid_cs_accuracy": float(mid_cs_acc),
            "high_cs_accuracy": float(high_cs_acc),
            "cs_score_mean": float(np.mean(codeswitch_scores)),
            "cs_score_std": float(np.std(codeswitch_scores)),
            "cs_score_median": float(np.median(codeswitch_scores)),
            "cs_threshold_low": float(cs_threshold_low),
            "cs_threshold_high": float(cs_threshold_high),
        },
        "hypothesis_validation": {
            "H1_low_resource_better_than_en": bool(hypothesis1_validated),
            "H2_high_cs_better_than_low_cs": bool(hypothesis2_validated),
            "H3_high_cs_better_than_pure_en": bool(hypothesis3_validated),
        },
        "correlation": {
            "pearson_r": float(pearson_r) if not np.isnan(pearson_r) else None,
            "pearson_p": float(pearson_p) if not np.isnan(pearson_p) else None,
        },
        "per_language_stats": {
            lang: {
                "name": LANGUAGE_NAMES.get(lang, lang),
                "total": st["total"],
                "correct": st["correct"],
                "accuracy": st["correct"] / max(st["total"], 1),
                "avg_codeswitch_score": (
                    float(np.mean(st["avg_codeswitch"])) if st["avg_codeswitch"] else 0
                ),
                "dominant_thinking_lang": (
                    Counter(st["dominant_thinking_langs"]).most_common(1)[0][0]
                    if st["dominant_thinking_langs"]
                    else "unknown"
                ),
            }
            for lang, st in lang_stats.items()
        },
    }

    json_path = save_results(results_summary, OUTPUT_DIR, "codeswitch_analysis_results")
    print(f"  Saved results JSON: {json_path}")

    # ==================================================================
    # Summary
    # ==================================================================
    print(f"\n{'=' * 90}")
    print("Code-Switch Analysis Complete")
    print(f"{'=' * 90}")
    print(f"\n  Key findings:")
    print(
        f"  1. Low-resource {'>' if hypothesis1_validated else '<'} English accuracy: "
        f"{low_resource_accuracy:.1%} vs {en_accuracy:.1%}"
    )
    print(
        f"  2. High-CS {'>' if hypothesis2_validated else '<'} Low-CS accuracy: "
        f"{high_cs_acc:.1%} vs {low_cs_acc:.1%}"
    )
    overall = hypothesis1_validated and hypothesis2_validated
    print(
        f"  3. Code-switch benefit: {'SUPPORTED' if overall else 'NOT FULLY SUPPORTED'}"
    )
    if not np.isnan(pearson_r):
        print(f"  4. CS-accuracy correlation: r={pearson_r:.3f}, p={pearson_p:.4f}")

    print(f"\n  Outputs:")
    print(f"    {output_png}")
    print(f"    {json_path}")


if __name__ == "__main__":
    main()
