#!/usr/bin/env python3
"""
Code-Switch分析 - 使用语言熵（Language Entropy）

改进版：
- 使用香农熵 H = -Σ p*log(p) 量化语言混杂程度
- 剔除数字、符号、空格等无效字符
- 只计算有效语言字符的分布熵
- 熵越高 = 语言越混杂 = Code-Switch程度越高
"""

import sys
import argparse
import json
import re
import math
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from collections import defaultdict

sys.path.insert(0, str(Path(__file__).parent.parent))
from config import load_config, add_config_args
from utils import (extract_language, load_eval_data, setup_plotting, save_results,
                   detect_language_distribution, LANGUAGE_RANGES, LANGUAGE_NAMES)


def calculate_language_entropy(lang_counts, total_valid):
    """
    计算语言熵 H = -Σ p*log(p)

    参数:
    - lang_counts: {lang: count} 各语言字符数
    - total_valid: 有效字符总数

    返回:
    - entropy: 语言熵值
    - ratios: {lang: ratio} 各语言占比
    """
    if total_valid == 0:
        return 0.0, {}

    ratios = {lang: count / total_valid for lang, count in lang_counts.items()}

    # 计算香农熵 H = -Σ p*log(p)
    entropy = 0.0
    for p in ratios.values():
        if p > 0:
            entropy -= p * math.log(p)  # 自然对数

    return entropy, ratios


def main():
    parser = argparse.ArgumentParser(
        description="Code-Switch分析 - 语言熵方法"
    )
    add_config_args(parser)
    args = parser.parse_args()

    cfg = load_config(args)
    cfg.validate(require_cache=False)

    EVAL_FILE = cfg.eval_file
    OUTPUT_DIR = cfg.ensure_output_dir("codeswitch_entropy")

    print("="*70)
    print("Code-Switch分析 - 语言熵方法")
    print("="*70)

    # 1. 加载评估数据
    print("\n[1/6] 加载评估数据...")
    eval_results = load_eval_data(EVAL_FILE)

    print(f"  评估文件: {EVAL_FILE.name}")
    print(f"  总记录数: {len(eval_results)}")

    # 2. 提取思考过程并计算语言熵
    print("\n[2/6] 提取思考过程并计算语言熵...")

    results = []
    total_samples = 0
    no_think_count = 0
    english_questions = 0
    low_resource_questions = 0

    for record in eval_results:
        total_samples += 1

        problem_id = record.get('problem_id', '')

        # 从runs中获取生成文本
        runs = record.get('runs', [])
        if not runs:
            no_think_count += 1
            continue

        # 使用第一个run
        run = runs[0]
        generated_text = run.get('generated_text', '')
        is_correct = run.get('is_correct', False)

        # 提取语言
        lang_match = re.match(r'top-([a-z]{2})-\d+', problem_id)
        if not lang_match:
            continue

        question_lang = lang_match.group(1)

        # 统计英语 vs 小语种
        if question_lang == 'en':
            english_questions += 1
        else:
            low_resource_questions += 1

        # 提取 <think>...</think>
        think_match = re.search(r'<think>(.*?)</think>', generated_text, re.DOTALL)

        if not think_match:
            no_think_count += 1
            continue

        thinking_text = think_match.group(1)

        # 检测语言分布
        lang_counts, total_valid = detect_language_distribution(thinking_text)

        if total_valid == 0:
            continue

        # 计算语言熵
        lang_entropy, lang_ratios = calculate_language_entropy(lang_counts, total_valid)

        # 确定主要思考语言
        dominant_lang = max(lang_ratios, key=lang_ratios.get) if lang_ratios else 'unknown'

        results.append({
            'problem_id': problem_id,
            'question_lang': question_lang,
            'is_correct': is_correct,
            'thinking_length': len(thinking_text),
            'total_valid_chars': total_valid,
            'lang_counts': lang_counts,
            'lang_ratios': lang_ratios,
            'language_entropy': lang_entropy,
            'dominant_thinking_lang': dominant_lang
        })

    print(f"  处理样本: {total_samples}")
    print(f"  有效样本（有思考过程）: {len(results)}")
    print(f"  无思考过程: {no_think_count}")
    print(f"  英语题目: {english_questions}")
    print(f"  小语种题目: {low_resource_questions}")

    # 3. 语言熵统计分析
    print("\n[3/6] 语言熵统计分析...")

    # 只分析小语种题目
    low_resource_results = [r for r in results if r['question_lang'] != 'en']
    english_results = [r for r in results if r['question_lang'] == 'en']

    print(f"\n小语种样本数: {len(low_resource_results)}")
    print(f"英语样本数: {len(english_results)}")

    # 语言熵分布
    entropies = [r['language_entropy'] for r in low_resource_results]
    print(f"\n语言熵统计 (小语种题目):")
    print(f"  均值: {np.mean(entropies):.4f}")
    print(f"  标准差: {np.std(entropies):.4f}")
    print(f"  中位数: {np.median(entropies):.4f}")
    print(f"  最小值: {np.min(entropies):.4f}")
    print(f"  最大值: {np.max(entropies):.4f}")
    print(f"  25%分位: {np.percentile(entropies, 25):.4f}")
    print(f"  75%分位: {np.percentile(entropies, 75):.4f}")

    # 理论最大熵（假设最多10种语言均匀分布）
    max_entropy_2lang = math.log(2)  # ~= 0.693
    max_entropy_3lang = math.log(3)  # ~= 1.099
    max_entropy_10lang = math.log(10)  # ~= 2.303

    print(f"\n理论参考:")
    print(f"  2种语言均匀分布: {max_entropy_2lang:.4f}")
    print(f"  3种语言均匀分布: {max_entropy_3lang:.4f}")
    print(f"  10种语言均匀分布: {max_entropy_10lang:.4f}")

    # 4. 分组分析（三分位）
    print("\n[4/6] 分组分析（低/中/高语言熵）...")

    # 使用三分位分组
    low_threshold = np.percentile(entropies, 33.33)
    high_threshold = np.percentile(entropies, 66.67)

    print(f"\n分组阈值:")
    print(f"  低熵组: < {low_threshold:.4f}")
    print(f"  中熵组: {low_threshold:.4f} - {high_threshold:.4f}")
    print(f"  高熵组: >= {high_threshold:.4f}")

    # 分组
    low_entropy_samples = [r for r in low_resource_results if r['language_entropy'] < low_threshold]
    mid_entropy_samples = [r for r in low_resource_results if low_threshold <= r['language_entropy'] < high_threshold]
    high_entropy_samples = [r for r in low_resource_results if r['language_entropy'] >= high_threshold]

    # 计算各组准确率
    def calc_accuracy(samples):
        if not samples:
            return 0.0
        return sum(s['is_correct'] for s in samples) / len(samples)

    low_acc = calc_accuracy(low_entropy_samples)
    mid_acc = calc_accuracy(mid_entropy_samples)
    high_acc = calc_accuracy(high_entropy_samples)
    en_acc = calc_accuracy(english_results)
    overall_low_resource_acc = calc_accuracy(low_resource_results)

    print(f"\n各组准确率:")
    print(f"  低熵组 (n={len(low_entropy_samples)}): {low_acc:.1%}")
    print(f"  中熵组 (n={len(mid_entropy_samples)}): {mid_acc:.1%}")
    print(f"  高熵组 (n={len(high_entropy_samples)}): {high_acc:.1%}")
    print(f"  英语基线 (n={len(english_results)}): {en_acc:.1%}")
    print(f"  小语种平均: {overall_low_resource_acc:.1%}")

    # 计算提升
    low_vs_mid = (mid_acc - low_acc) / low_acc if low_acc > 0 else 0
    low_vs_high = (high_acc - low_acc) / low_acc if low_acc > 0 else 0

    print(f"\n相对提升:")
    print(f"  中熵 vs 低熵: {low_vs_mid:+.1%}")
    print(f"  高熵 vs 低熵: {low_vs_high:+.1%}")

    # 5. 按语言分析
    print("\n[5/6] 按语言详细分析...")

    lang_stats = defaultdict(lambda: {'total': 0, 'correct': 0, 'entropies': []})

    for r in low_resource_results:
        lang = r['question_lang']
        lang_stats[lang]['total'] += 1
        if r['is_correct']:
            lang_stats[lang]['correct'] += 1
        lang_stats[lang]['entropies'].append(r['language_entropy'])

    print(f"\n{'Language':<6} {'Total':>6} {'Correct':>8} {'Acc':>8} {'Avg Entropy':>12} {'Std':>8}")
    print("-" * 70)

    lang_results = []
    for lang in sorted(lang_stats.keys()):
        stats = lang_stats[lang]
        acc = stats['correct'] / stats['total'] if stats['total'] > 0 else 0
        avg_entropy = np.mean(stats['entropies'])
        std_entropy = np.std(stats['entropies'])

        lang_results.append({
            'lang': lang,
            'accuracy': acc,
            'avg_entropy': avg_entropy
        })

        print(f"{lang:<6} {stats['total']:>6} {stats['correct']:>8} {acc:>7.1%} {avg_entropy:>12.4f} {std_entropy:>8.4f}")

    # 6. 生成可视化
    print("\n[6/6] 生成可视化...")

    fig = plt.figure(figsize=(20, 12))

    # ============ 图1: 语言熵分布直方图 ============
    ax1 = plt.subplot(2, 3, 1)

    ax1.hist(entropies, bins=50, color='steelblue', alpha=0.7, edgecolor='black')
    ax1.axvline(low_threshold, color='red', linestyle='--', linewidth=2, label=f'Low/Mid threshold: {low_threshold:.3f}')
    ax1.axvline(high_threshold, color='orange', linestyle='--', linewidth=2, label=f'Mid/High threshold: {high_threshold:.3f}')
    ax1.axvline(np.mean(entropies), color='green', linestyle='-', linewidth=2, label=f'Mean: {np.mean(entropies):.3f}')

    ax1.set_xlabel('Language Entropy H = -Sigma p*log(p)', fontsize=11, fontweight='bold')
    ax1.set_ylabel('Frequency', fontsize=11, fontweight='bold')
    ax1.set_title('Language Entropy Distribution (Low-Resource Questions)', fontsize=13, fontweight='bold')
    ax1.legend(loc='upper right')
    ax1.grid(True, alpha=0.3)

    # ============ 图2: 熵分组 vs 准确率 ============
    ax2 = plt.subplot(2, 3, 2)

    groups = ['Low\nEntropy', 'Mid\nEntropy', 'High\nEntropy']
    accuracies = [low_acc, mid_acc, high_acc]
    counts = [len(low_entropy_samples), len(mid_entropy_samples), len(high_entropy_samples)]
    colors = ['#e74c3c', '#f39c12', '#2ecc71']

    bars = ax2.bar(groups, accuracies, color=colors, alpha=0.7, edgecolor='black', linewidth=2)

    # 标注数值和样本数
    for i, (acc, count) in enumerate(zip(accuracies, counts)):
        ax2.text(i, acc + 0.005, f'{acc:.1%}\n(n={count})', ha='center', va='bottom',
                 fontsize=11, fontweight='bold')

    ax2.set_ylabel('Accuracy', fontsize=11, fontweight='bold')
    ax2.set_title('Accuracy by Language Entropy Level', fontsize=13, fontweight='bold')
    ax2.set_ylim([0, max(accuracies) * 1.2])
    ax2.grid(True, alpha=0.3, axis='y')

    # 添加基线
    ax2.axhline(en_acc, color='blue', linestyle='--', linewidth=2, alpha=0.5, label=f'English baseline: {en_acc:.1%}')
    ax2.legend(loc='upper left')

    # ============ 图3: 语言熵 vs 准确率散点图 ============
    ax3 = plt.subplot(2, 3, 3)

    # 按正确/错误分组
    correct_entropies = [r['language_entropy'] for r in low_resource_results if r['is_correct']]
    wrong_entropies = [r['language_entropy'] for r in low_resource_results if not r['is_correct']]

    # 绘制散点（加入抖动）
    np.random.seed(42)
    jitter = 0.02

    ax3.scatter([e + np.random.normal(0, jitter) for e in wrong_entropies],
                [0 + np.random.normal(0, jitter) for _ in wrong_entropies],
                alpha=0.3, s=20, color='red', label=f'Wrong (n={len(wrong_entropies)})')

    ax3.scatter([e + np.random.normal(0, jitter) for e in correct_entropies],
                [1 + np.random.normal(0, jitter) for _ in correct_entropies],
                alpha=0.3, s=20, color='green', label=f'Correct (n={len(correct_entropies)})')

    ax3.set_xlabel('Language Entropy', fontsize=11, fontweight='bold')
    ax3.set_ylabel('Correctness (0=Wrong, 1=Correct)', fontsize=11, fontweight='bold')
    ax3.set_title('Language Entropy vs Correctness', fontsize=13, fontweight='bold')
    ax3.set_yticks([0, 1])
    ax3.set_yticklabels(['Wrong', 'Correct'])
    ax3.legend(loc='center left')
    ax3.grid(True, alpha=0.3)

    # ============ 图4: 各语言的平均熵 vs 准确率 ============
    ax4 = plt.subplot(2, 3, 4)

    langs = [r['lang'] for r in lang_results]
    accs = [r['accuracy'] for r in lang_results]
    avg_entropies = [r['avg_entropy'] for r in lang_results]

    # 颜色映射（按准确率）
    colors_map = plt.cm.RdYlGn([a for a in accs])

    for i, (lang, acc, ent) in enumerate(zip(langs, accs, avg_entropies)):
        ax4.scatter(ent, acc, s=200, color=colors_map[i], alpha=0.7, edgecolors='black', linewidth=2)
        ax4.text(ent, acc, f' {lang}', fontsize=9, va='center')

    ax4.set_xlabel('Average Language Entropy', fontsize=11, fontweight='bold')
    ax4.set_ylabel('Accuracy', fontsize=11, fontweight='bold')
    ax4.set_title('Language-wise Entropy vs Accuracy', fontsize=13, fontweight='bold')
    ax4.grid(True, alpha=0.3)

    # ============ 图5: 英语 vs 小语种对比 ============
    ax5 = plt.subplot(2, 3, 5)

    categories = ['English\nQuestions\n(H~0)', 'Low-Resource\nLow Entropy\n(H<{:.2f})'.format(low_threshold),
                  'Low-Resource\nMid Entropy\n({:.2f}<=H<{:.2f})'.format(low_threshold, high_threshold),
                  'Low-Resource\nHigh Entropy\n(H>={:.2f})'.format(high_threshold)]
    values = [en_acc, low_acc, mid_acc, high_acc]
    bar_colors = ['#3498db', '#e74c3c', '#f39c12', '#2ecc71']

    bars = ax5.bar(range(len(categories)), values, color=bar_colors, alpha=0.7, edgecolor='black', linewidth=2)

    for i, v in enumerate(values):
        ax5.text(i, v + 0.005, f'{v:.1%}', ha='center', va='bottom', fontsize=10, fontweight='bold')

    ax5.set_xticks(range(len(categories)))
    ax5.set_xticklabels(categories, fontsize=9)
    ax5.set_ylabel('Accuracy', fontsize=11, fontweight='bold')
    ax5.set_title('English vs Low-Resource by Language Entropy', fontsize=13, fontweight='bold')
    ax5.set_ylim([0, max(values) * 1.2])
    ax5.grid(True, alpha=0.3, axis='y')

    # ============ 图6: 关键统计 ============
    ax6 = plt.subplot(2, 3, 6)
    ax6.axis('off')

    # 理论解释
    theory_text = f"""
LANGUAGE ENTROPY ANALYSIS

Definition:
  H = -Sigma p_lang * log(p_lang)

  - H = 0: Only one language (monolingual)
  - H = log(2) ~ 0.693: Two languages (50-50)
  - H > 1: High language mixing

Theoretical Maximum:
  2 languages: {max_entropy_2lang:.3f}
  3 languages: {max_entropy_3lang:.3f}
  10 languages: {max_entropy_10lang:.3f}

Observed Distribution:
  Mean: {np.mean(entropies):.3f}
  Median: {np.median(entropies):.3f}
  Std: {np.std(entropies):.3f}

Grouping (Tertiles):
  Low:  H < {low_threshold:.3f}  ({len(low_entropy_samples)} samples)
  Mid:  {low_threshold:.3f} <= H < {high_threshold:.3f}  ({len(mid_entropy_samples)} samples)
  High: H >= {high_threshold:.3f}  ({len(high_entropy_samples)} samples)

Accuracy Results:
  Low Entropy:  {low_acc:.1%}
  Mid Entropy:  {mid_acc:.1%}  ({low_vs_mid:+.1%} vs Low)
  High Entropy: {high_acc:.1%}  ({low_vs_high:+.1%} vs Low)

  English:      {en_acc:.1%}
  Low-Resource: {overall_low_resource_acc:.1%}

Key Finding:
  {"Higher entropy -> Higher accuracy!" if high_acc > low_acc else "No clear entropy effect"}
  {"Mid entropy optimal!" if mid_acc >= max(low_acc, high_acc) else ""}
"""

    ax6.text(0.05, 0.95, theory_text, transform=ax6.transAxes,
             fontsize=10, verticalalignment='top', fontfamily='monospace',
             bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.3))

    plt.suptitle('Code-Switch Analysis: Language Entropy Approach\nH = -Sigma p*log(p) measures language mixing',
                 fontsize=16, fontweight='bold', y=0.98)

    plt.tight_layout(rect=[0, 0, 1, 0.96])

    output_png = OUTPUT_DIR / "language_entropy_analysis.png"
    plt.savefig(output_png, dpi=150, bbox_inches='tight')
    print(f"  可视化保存: {output_png}")

    plt.close()

    # 7. 保存详细结果
    print("\n[7/7] 保存详细结果...")

    output_data = {
        "metadata": {
            "eval_file": str(EVAL_FILE),
            "total_samples": len(results),
            "english_samples": len(english_results),
            "low_resource_samples": len(low_resource_results)
        },
        "entropy_statistics": {
            "mean": float(np.mean(entropies)),
            "std": float(np.std(entropies)),
            "median": float(np.median(entropies)),
            "min": float(np.min(entropies)),
            "max": float(np.max(entropies)),
            "q25": float(np.percentile(entropies, 25)),
            "q75": float(np.percentile(entropies, 75))
        },
        "grouping": {
            "low_threshold": float(low_threshold),
            "high_threshold": float(high_threshold),
            "low_entropy": {
                "count": len(low_entropy_samples),
                "accuracy": float(low_acc),
                "entropy_range": f"< {low_threshold:.4f}"
            },
            "mid_entropy": {
                "count": len(mid_entropy_samples),
                "accuracy": float(mid_acc),
                "entropy_range": f"{low_threshold:.4f} - {high_threshold:.4f}"
            },
            "high_entropy": {
                "count": len(high_entropy_samples),
                "accuracy": float(high_acc),
                "entropy_range": f">= {high_threshold:.4f}"
            }
        },
        "baselines": {
            "english_accuracy": float(en_acc),
            "low_resource_accuracy": float(overall_low_resource_acc)
        },
        "per_language_stats": {
            lang: {
                "total": lang_stats[lang]['total'],
                "correct": lang_stats[lang]['correct'],
                "accuracy": float(lang_stats[lang]['correct'] / lang_stats[lang]['total']),
                "avg_entropy": float(np.mean(lang_stats[lang]['entropies'])),
                "std_entropy": float(np.std(lang_stats[lang]['entropies']))
            }
            for lang in sorted(lang_stats.keys())
        }
    }

    output_json = save_results(output_data, OUTPUT_DIR, "language_entropy_results")
    print(f"  详细结果保存: {output_json}")

    print("\n" + "="*70)
    print("语言熵分析完成！")
    print("="*70)
    print(f"\n输出目录: {OUTPUT_DIR}")
    print(f"  - 可视化: {output_png.name}")
    print(f"  - 详细结果: {output_json.name}")

    print("\n核心发现:")
    print(f"  1. 语言熵均值: {np.mean(entropies):.3f} (理论最大2语言: {max_entropy_2lang:.3f})")
    print(f"  2. 低熵准确率: {low_acc:.1%}")
    print(f"  3. 中熵准确率: {mid_acc:.1%} ({low_vs_mid:+.1%})")
    print(f"  4. 高熵准确率: {high_acc:.1%} ({low_vs_high:+.1%})")
    print(f"  5. 英语基线: {en_acc:.1%}")

    if high_acc > low_acc:
        print(f"\n  验证：更高的语言熵 -> 更高的准确率！")
    else:
        print(f"\n  语言熵效应不明显或为负")

    if mid_acc >= max(low_acc, high_acc):
        print(f"  中等熵最优（倒U型曲线）")


if __name__ == "__main__":
    main()
