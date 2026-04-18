#!/usr/bin/env python3
"""
R1-Qwen3模型的多语言准确率统计

提取各语言的准确率，并生成详细的对比表格和可视化
"""

import sys
import argparse
import json
import re
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from collections import defaultdict

sys.path.insert(0, str(Path(__file__).parent.parent))
from config import load_config, add_config_args
from utils import (extract_language, load_eval_data, setup_plotting, save_results,
                   detect_language_distribution, LANGUAGE_RANGES, LANGUAGE_NAMES)


def main():
    parser = argparse.ArgumentParser(
        description="R1-Qwen3 多语言准确率分析"
    )
    add_config_args(parser)
    args = parser.parse_args()

    cfg = load_config(args)
    cfg.validate(require_cache=False)

    EVAL_FILE = cfg.eval_file
    OUTPUT_DIR = cfg.ensure_output_dir("r1_qwen3_analysis")

    print("="*70)
    print("R1-Qwen3 多语言准确率分析")
    print("="*70)

    # 1. 加载数据
    print("\n[1/4] 加载评估数据...")
    eval_results = load_eval_data(EVAL_FILE)

    print(f"  评估文件: {EVAL_FILE.name}")
    print(f"  总样本数: {len(eval_results)}")

    # 2. 提取语言-准确率数据
    print("\n[2/4] 提取语言-准确率数据...")

    # 语言名称映射 (使用 LANGUAGE_NAMES 补充中文名)
    lang_names = {
        'ar': 'Arabic (阿拉伯语)',
        'bn': 'Bengali (孟加拉语)',
        'de': 'German (德语)',
        'en': 'English (英语)',
        'es': 'Spanish (西班牙语)',
        'fr': 'French (法语)',
        'id': 'Indonesian (印尼语)',
        'it': 'Italian (意大利语)',
        'ja': 'Japanese (日语)',
        'ko': 'Korean (韩语)',
        'ms': 'Malay (马来语)',
        'pt': 'Portuguese (葡萄牙语)',
        'ru': 'Russian (俄语)',
        'sw': 'Swahili (斯瓦希里语)',
        'te': 'Telugu (泰卢固语)',
        'th': 'Thai (泰语)',
        'vi': 'Vietnamese (越南语)',
        'zh': 'Chinese (中文)'
    }

    lang_stats = defaultdict(lambda: {
        'total': 0,
        'correct': 0,
        'has_thinking': 0,
        'no_thinking': 0
    })

    for record in eval_results:
        problem_id = record.get('problem_id', '')

        # 提取语言
        lang = extract_language(problem_id)
        if lang == 'unknown':
            continue

        # 获取runs
        runs = record.get('runs', [])
        if not runs:
            lang_stats[lang]['total'] += 1
            lang_stats[lang]['no_thinking'] += 1
            continue

        run = runs[0]
        is_correct = run.get('is_correct', False)
        generated_text = run.get('generated_text', '')

        # 检查是否有<think>标签
        has_think = '<think>' in generated_text

        lang_stats[lang]['total'] += 1
        if is_correct:
            lang_stats[lang]['correct'] += 1

        if has_think:
            lang_stats[lang]['has_thinking'] += 1
        else:
            lang_stats[lang]['no_thinking'] += 1

    # 3. 计算统计数据
    print("\n[3/4] 统计分析...")

    # 计算准确率
    lang_results = []
    for lang, stats in lang_stats.items():
        accuracy = stats['correct'] / stats['total'] if stats['total'] > 0 else 0
        thinking_rate = stats['has_thinking'] / stats['total'] if stats['total'] > 0 else 0

        lang_results.append({
            'lang_code': lang,
            'lang_name': lang_names.get(lang, lang),
            'total': stats['total'],
            'correct': stats['correct'],
            'wrong': stats['total'] - stats['correct'],
            'accuracy': accuracy,
            'has_thinking': stats['has_thinking'],
            'no_thinking': stats['no_thinking'],
            'thinking_rate': thinking_rate
        })

    # 按准确率排序
    lang_results.sort(key=lambda x: x['accuracy'], reverse=True)

    # 输出表格
    print("\n" + "="*100)
    print(f"{'Rank':<6} {'Code':<6} {'Language':<30} {'Total':<8} {'Correct':<8} {'Wrong':<8} {'Accuracy':<10} {'Think%':<10}")
    print("="*100)

    for i, result in enumerate(lang_results, 1):
        print(f"{i:<6} {result['lang_code']:<6} {result['lang_name']:<30} "
              f"{result['total']:<8} {result['correct']:<8} {result['wrong']:<8} "
              f"{result['accuracy']:<9.1%} {result['thinking_rate']:<9.1%}")

    print("="*100)

    # 整体统计
    total_samples = sum(r['total'] for r in lang_results)
    total_correct = sum(r['correct'] for r in lang_results)
    total_thinking = sum(r['has_thinking'] for r in lang_results)
    overall_accuracy = total_correct / total_samples if total_samples > 0 else 0
    overall_thinking_rate = total_thinking / total_samples if total_samples > 0 else 0

    print(f"\n整体统计:")
    print(f"  总样本数: {total_samples}")
    print(f"  总正确数: {total_correct}")
    print(f"  整体准确率: {overall_accuracy:.1%}")
    print(f"  有思考过程比例: {overall_thinking_rate:.1%}")

    # 英语 vs 小语种
    en_result = next((r for r in lang_results if r['lang_code'] == 'en'), None)
    low_resource_results = [r for r in lang_results if r['lang_code'] != 'en']
    low_resource_total = sum(r['total'] for r in low_resource_results)
    low_resource_correct = sum(r['correct'] for r in low_resource_results)
    low_resource_accuracy = low_resource_correct / low_resource_total if low_resource_total > 0 else 0

    print(f"\n英语 vs 小语种:")
    if en_result:
        print(f"  英语准确率: {en_result['accuracy']:.1%} (n={en_result['total']})")
    print(f"  小语种平均准确率: {low_resource_accuracy:.1%} (n={low_resource_total})")
    if en_result:
        diff = en_result['accuracy'] - low_resource_accuracy
        print(f"  差异: {diff:+.1%} ({'英语更高' if diff > 0 else '小语种更高'})")

    # 4. 生成可视化
    print("\n[4/4] 生成可视化...")

    fig = plt.figure(figsize=(20, 12))

    # ============ 图1: 准确率排名（横向条形图）============
    ax1 = plt.subplot(2, 3, 1)

    langs = [r['lang_code'] for r in lang_results]
    accs = [r['accuracy'] for r in lang_results]
    colors = plt.cm.RdYlGn([a for a in accs])

    bars = ax1.barh(range(len(langs)), accs, color=colors, alpha=0.8, edgecolor='black', linewidth=1.5)
    ax1.set_yticks(range(len(langs)))
    ax1.set_yticklabels([f"#{i+1} {lang}" for i, lang in enumerate(langs)])
    ax1.set_xlabel('Accuracy', fontsize=11, fontweight='bold')
    ax1.set_title('Language Ranking by Accuracy', fontsize=13, fontweight='bold')
    ax1.set_xlim([0, max(accs) * 1.1])
    ax1.invert_yaxis()
    ax1.grid(True, alpha=0.3, axis='x')

    # 标注数值
    for i, acc in enumerate(accs):
        ax1.text(acc + 0.005, i, f'{acc:.1%}', va='center', fontsize=9, fontweight='bold')

    # ============ 图2: 正确 vs 错误堆叠图 ============
    ax2 = plt.subplot(2, 3, 2)

    corrects = [r['correct'] for r in lang_results]
    wrongs = [r['wrong'] for r in lang_results]

    ax2.barh(range(len(langs)), corrects, color='#2ecc71', alpha=0.8, label='Correct', edgecolor='black')
    ax2.barh(range(len(langs)), wrongs, left=corrects, color='#e74c3c', alpha=0.8, label='Wrong', edgecolor='black')
    ax2.set_yticks(range(len(langs)))
    ax2.set_yticklabels(langs)
    ax2.set_xlabel('Sample Count', fontsize=11, fontweight='bold')
    ax2.set_title('Correct vs Wrong Distribution', fontsize=13, fontweight='bold')
    ax2.invert_yaxis()
    ax2.legend(loc='lower right')
    ax2.grid(True, alpha=0.3, axis='x')

    # 标注数值
    for i, (c, w) in enumerate(zip(corrects, wrongs)):
        total = c + w
        if c > 0:
            ax2.text(c/2, i, str(c), ha='center', va='center', fontsize=8, color='white', fontweight='bold')
        if w > 0:
            ax2.text(c + w/2, i, str(w), ha='center', va='center', fontsize=8, color='white', fontweight='bold')

    # ============ 图3: 准确率分布直方图 ============
    ax3 = plt.subplot(2, 3, 3)

    ax3.hist(accs, bins=15, color='steelblue', alpha=0.7, edgecolor='black', linewidth=1.5)
    ax3.axvline(overall_accuracy, color='red', linestyle='--', linewidth=2, label=f'Overall: {overall_accuracy:.1%}')
    if en_result:
        ax3.axvline(en_result['accuracy'], color='blue', linestyle='--', linewidth=2, label=f'English: {en_result["accuracy"]:.1%}')
    ax3.axvline(low_resource_accuracy, color='orange', linestyle='--', linewidth=2, label=f'Low-Resource: {low_resource_accuracy:.1%}')

    ax3.set_xlabel('Accuracy', fontsize=11, fontweight='bold')
    ax3.set_ylabel('Frequency', fontsize=11, fontweight='bold')
    ax3.set_title('Accuracy Distribution Across Languages', fontsize=13, fontweight='bold')
    ax3.legend(loc='upper right')
    ax3.grid(True, alpha=0.3)

    # ============ 图4: 样本数量分布 ============
    ax4 = plt.subplot(2, 3, 4)

    totals = [r['total'] for r in lang_results]

    bars = ax4.bar(range(len(langs)), totals, color='coral', alpha=0.7, edgecolor='black', linewidth=1.5)
    ax4.set_xticks(range(len(langs)))
    ax4.set_xticklabels(langs, rotation=45, ha='right')
    ax4.set_ylabel('Sample Count', fontsize=11, fontweight='bold')
    ax4.set_title('Sample Distribution by Language', fontsize=13, fontweight='bold')
    ax4.grid(True, alpha=0.3, axis='y')

    # 标注数值
    for i, total in enumerate(totals):
        ax4.text(i, total + 1, str(total), ha='center', va='bottom', fontsize=9, fontweight='bold')

    # ============ 图5: 思考过程覆盖率 ============
    ax5 = plt.subplot(2, 3, 5)

    thinking_rates = [r['thinking_rate'] for r in lang_results]
    has_thinking = [r['has_thinking'] for r in lang_results]
    no_thinking = [r['no_thinking'] for r in lang_results]

    width = 0.35
    x_pos = np.arange(len(langs))

    ax5.bar(x_pos - width/2, has_thinking, width, label='Has Thinking', color='#3498db', alpha=0.7, edgecolor='black')
    ax5.bar(x_pos + width/2, no_thinking, width, label='No Thinking', color='#95a5a6', alpha=0.7, edgecolor='black')

    ax5.set_xticks(x_pos)
    ax5.set_xticklabels(langs, rotation=45, ha='right')
    ax5.set_ylabel('Sample Count', fontsize=11, fontweight='bold')
    ax5.set_title('Thinking Process Coverage', fontsize=13, fontweight='bold')
    ax5.legend(loc='upper right')
    ax5.grid(True, alpha=0.3, axis='y')

    # ============ 图6: 关键统计摘要 ============
    ax6 = plt.subplot(2, 3, 6)
    ax6.axis('off')

    # Top-5 和 Bottom-5
    top5 = lang_results[:5]
    bottom5 = lang_results[-5:]

    summary_text = f"""
KEY STATISTICS - R1-Qwen3 Model

Overall:
  Total Samples:     {total_samples}
  Overall Accuracy:  {overall_accuracy:.1%}
  Thinking Coverage: {overall_thinking_rate:.1%}

English vs Low-Resource:
  English:           {en_result['accuracy']:.1%} (n={en_result['total']})
  Low-Resource Avg:  {low_resource_accuracy:.1%}
  Difference:        {en_result['accuracy'] - low_resource_accuracy:+.1%}

Top-5 Languages:
  1. {top5[0]['lang_code']:>3}: {top5[0]['accuracy']:>6.1%}  {top5[0]['lang_name'].split('(')[1].strip(')')}
  2. {top5[1]['lang_code']:>3}: {top5[1]['accuracy']:>6.1%}  {top5[1]['lang_name'].split('(')[1].strip(')')}
  3. {top5[2]['lang_code']:>3}: {top5[2]['accuracy']:>6.1%}  {top5[2]['lang_name'].split('(')[1].strip(')')}
  4. {top5[3]['lang_code']:>3}: {top5[3]['accuracy']:>6.1%}  {top5[3]['lang_name'].split('(')[1].strip(')')}
  5. {top5[4]['lang_code']:>3}: {top5[4]['accuracy']:>6.1%}  {top5[4]['lang_name'].split('(')[1].strip(')')}

Bottom-5 Languages:
  14. {bottom5[0]['lang_code']:>3}: {bottom5[0]['accuracy']:>6.1%}  {bottom5[0]['lang_name'].split('(')[1].strip(')')}
  15. {bottom5[1]['lang_code']:>3}: {bottom5[1]['accuracy']:>6.1%}  {bottom5[1]['lang_name'].split('(')[1].strip(')')}
  16. {bottom5[2]['lang_code']:>3}: {bottom5[2]['accuracy']:>6.1%}  {bottom5[2]['lang_name'].split('(')[1].strip(')')}
  17. {bottom5[3]['lang_code']:>3}: {bottom5[3]['accuracy']:>6.1%}  {bottom5[3]['lang_name'].split('(')[1].strip(')')}
  18. {bottom5[4]['lang_code']:>3}: {bottom5[4]['accuracy']:>6.1%}  {bottom5[4]['lang_name'].split('(')[1].strip(')')}

Data Source:
  {EVAL_FILE.name}
"""

    ax6.text(0.05, 0.95, summary_text, transform=ax6.transAxes,
             fontsize=10, verticalalignment='top', fontfamily='monospace',
             bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.3))

    plt.suptitle('R1-Qwen3 Multilingual Accuracy Analysis\nPolymath-Top Dataset',
                 fontsize=16, fontweight='bold', y=0.98)

    plt.tight_layout(rect=[0, 0, 1, 0.96])

    output_png = OUTPUT_DIR / "language_accuracy_analysis.png"
    plt.savefig(output_png, dpi=150, bbox_inches='tight')
    print(f"  可视化保存: {output_png}")

    plt.close()

    # 5. 保存详细结果
    print("\n[5/5] 保存详细结果...")

    output_data = {
        "metadata": {
            "eval_file": str(EVAL_FILE),
            "dataset": "Polymath-Top",
            "total_samples": total_samples,
            "total_languages": len(lang_results)
        },
        "overall_statistics": {
            "overall_accuracy": float(overall_accuracy),
            "overall_thinking_coverage": float(overall_thinking_rate),
            "total_correct": total_correct,
            "total_thinking": total_thinking
        },
        "english_vs_low_resource": {
            "english_accuracy": float(en_result['accuracy']) if en_result else None,
            "english_samples": en_result['total'] if en_result else 0,
            "low_resource_accuracy": float(low_resource_accuracy),
            "low_resource_samples": low_resource_total,
            "difference": float(en_result['accuracy'] - low_resource_accuracy) if en_result else None
        },
        "per_language_results": [
            {
                "rank": i + 1,
                "lang_code": r['lang_code'],
                "lang_name": r['lang_name'],
                "total": r['total'],
                "correct": r['correct'],
                "wrong": r['wrong'],
                "accuracy": float(r['accuracy']),
                "has_thinking": r['has_thinking'],
                "no_thinking": r['no_thinking'],
                "thinking_rate": float(r['thinking_rate'])
            }
            for i, r in enumerate(lang_results)
        ]
    }

    output_json = save_results(output_data, OUTPUT_DIR, "language_accuracy_results")
    print(f"  详细结果保存: {output_json}")

    # 6. 生成Markdown表格
    print("\n[6/6] 生成Markdown报告...")

    md_output = OUTPUT_DIR / "LANGUAGE_ACCURACY_TABLE.md"

    with open(md_output, 'w', encoding='utf-8') as f:
        f.write("# R1-Qwen3 多语言准确率表\n\n")
        f.write(f"**数据集**: Polymath-Top\n")
        f.write(f"**总样本数**: {total_samples}\n")
        f.write(f"**评估文件**: {EVAL_FILE.name}\n\n")
        f.write("---\n\n")

        f.write("## 整体统计\n\n")
        f.write(f"- **整体准确率**: {overall_accuracy:.1%}\n")
        f.write(f"- **思考过程覆盖**: {overall_thinking_rate:.1%}\n")
        if en_result:
            f.write(f"- **英语准确率**: {en_result['accuracy']:.1%} (n={en_result['total']})\n")
        f.write(f"- **小语种平均准确率**: {low_resource_accuracy:.1%} (n={low_resource_total})\n")
        if en_result:
            diff = en_result['accuracy'] - low_resource_accuracy
            f.write(f"- **英语 vs 小语种差异**: {diff:+.1%}\n")
        f.write("\n---\n\n")

        f.write("## 各语言详细表格\n\n")
        f.write("| Rank | Code | Language | Total | Correct | Wrong | Accuracy | Think% |\n")
        f.write("|------|------|----------|-------|---------|-------|----------|--------|\n")

        for i, r in enumerate(lang_results, 1):
            f.write(f"| {i} | {r['lang_code']} | {r['lang_name']} | {r['total']} | "
                    f"{r['correct']} | {r['wrong']} | **{r['accuracy']:.1%}** | {r['thinking_rate']:.1%} |\n")

        f.write("\n---\n\n")

        f.write("## Top-5 语言\n\n")
        for i, r in enumerate(top5, 1):
            f.write(f"**#{i} {r['lang_name']}** ({r['lang_code']}): {r['accuracy']:.1%}\n")
            f.write(f"   - 样本数: {r['total']}, 正确数: {r['correct']}\n\n")

        f.write("## Bottom-5 语言\n\n")
        for i, r in enumerate(bottom5, 1):
            rank = len(lang_results) - 5 + i
            f.write(f"#{rank} **{r['lang_name']}** ({r['lang_code']}): {r['accuracy']:.1%}\n")
            f.write(f"   - 样本数: {r['total']}, 正确数: {r['correct']}\n\n")

        f.write("\n---\n\n")
        f.write("## 关键洞察\n\n")

        # 计算一些统计
        best_lang = lang_results[0]
        worst_lang = lang_results[-1]
        acc_range = best_lang['accuracy'] - worst_lang['accuracy']

        f.write(f"1. **最佳语言**: {best_lang['lang_name']} ({best_lang['accuracy']:.1%})\n")
        f.write(f"2. **最差语言**: {worst_lang['lang_name']} ({worst_lang['accuracy']:.1%})\n")
        f.write(f"3. **准确率范围**: {acc_range:.1%} (从 {worst_lang['accuracy']:.1%} 到 {best_lang['accuracy']:.1%})\n")
        if en_result:
            f.write(f"4. **英语优势**: 英语比小语种平均高 {en_result['accuracy'] - low_resource_accuracy:+.1%}\n")

        # 思考覆盖率最高/最低
        max_thinking = max(lang_results, key=lambda x: x['thinking_rate'])
        min_thinking = min(lang_results, key=lambda x: x['thinking_rate'])
        f.write(f"5. **思考覆盖率最高**: {max_thinking['lang_name']} ({max_thinking['thinking_rate']:.1%})\n")
        f.write(f"6. **思考覆盖率最低**: {min_thinking['lang_name']} ({min_thinking['thinking_rate']:.1%})\n")

        f.write("\n---\n\n")
        f.write(f"**数据来源**: `{EVAL_FILE}`\n")

    print(f"  Markdown报告保存: {md_output}")

    print("\n" + "="*70)
    print("R1-Qwen3 语言准确率分析完成！")
    print("="*70)
    print(f"\n输出目录: {OUTPUT_DIR}")
    print(f"  - 可视化: {output_png.name}")
    print(f"  - JSON结果: {output_json.name}")
    print(f"  - Markdown表格: {md_output.name}")


if __name__ == "__main__":
    main()
