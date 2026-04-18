#!/usr/bin/env python3
"""
Insight-Based Selectors for Multilingual Analysis

基于Script 16-20的分析洞察设计的新选择器：
1. QualityNeuronSelector - 基于质量神经元（Script 19）
2. LowComplexitySelector - 基于低复杂度假设（Script 20）
3. AntiTruncationSelector - 避免截断模式（Script 20）
4. BalancedActivationSelector - 平衡激活假设
5. HighOverlapSelector - 高重叠度假设（Script 17/18）
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

try:
    from nad.core.selectors.base import Selector, SelectorContext
except ImportError:
    raise ImportError(
        "NAD_Next is required for insight selectors. "
        "Install it or set nad_next_path in config.yaml."
    )


class QualityNeuronSelector(Selector):
    """
    选择激活最多"质量神经元"的样本

    基于Script 19的发现：西班牙语通过选择性激活500个质量神经元获得高准确率。
    这些神经元在正确样本中比错误样本中更频繁激活。

    策略：计算每个样本激活的质量神经元数量，选择激活最多的。
    """

    def __init__(self, quality_neuron_path: str | None = None):
        """
        Args:
            quality_neuron_path: Path to a JSON file containing the quality
                neuron list.  **Required** — there is no default path.
        """
        if quality_neuron_path is None:
            raise ValueError(
                "quality_neuron_path is required for QualityNeuronSelector. "
                "Pass the path to quality_neurons_results.json."
            )
        self.quality_neuron_path = quality_neuron_path
        self.quality_neurons = None

    def bind(self, context: SelectorContext):
        super().bind(context)

        import json
        try:
            with open(self.quality_neuron_path, 'r') as f:
                data = json.load(f)
                self.quality_neurons = set(data['quality_neurons']['neuron_ids'])
        except FileNotFoundError:
            self.quality_neurons = set()
            print(f"Warning: Quality neuron file not found at {self.quality_neuron_path}")

    def select(self, D: np.ndarray, run_stats):
        if self.quality_neurons is None or len(self.quality_neurons) == 0:
            # Fallback to medoid
            if D.shape[0] <= 1:
                return 0
            meanD = D.mean(axis=1)
            return int(np.argmin(meanD))

        # Get cache from context
        cache = self._context.cache
        run_indices = run_stats.get('run_indices', list(range(D.shape[0])))

        quality_counts = []
        for run_idx in run_indices:
            # Extract activated neurons for this run
            start, end = cache.row_ptr[run_idx], cache.row_ptr[run_idx + 1]
            activated_neurons = set(cache.keys[start:end])

            # Count quality neurons
            quality_count = len(activated_neurons & self.quality_neurons)
            quality_counts.append(quality_count)

        # Select run with highest quality neuron count
        return int(np.argmax(quality_counts))


class LowComplexitySelector(Selector):
    """
    选择激活神经元数量在中低范围的样本

    基于Script 20的发现：
    - 日语(17.6%截断率)：完整样本激活最少神经元(11,458)
    - 西班牙语(42.4%截断率，但37.5%准确率)：中等激活(17,847)
    - 截断样本普遍激活更多神经元(+7k到+13k)

    假设：激活过多神经元代表发散思维，应该选择激活适中的样本。

    策略：选择激活数量在20-40百分位之间的样本（避免过少和过多）
    """

    def __init__(self, low_percentile: float = 20, high_percentile: float = 40):
        self.low_percentile = low_percentile
        self.high_percentile = high_percentile

    def select(self, D: np.ndarray, run_stats):
        lengths = run_stats["lengths"]

        if len(lengths) <= 1:
            return 0

        # Calculate percentile range
        low_threshold = np.percentile(lengths, self.low_percentile)
        high_threshold = np.percentile(lengths, self.high_percentile)

        # Find samples in the desired range
        in_range = (lengths >= low_threshold) & (lengths <= high_threshold)

        if not np.any(in_range):
            # Fallback: select closest to median
            median_val = np.median(lengths)
            return int(np.argmin(np.abs(lengths - median_val)))

        # Among those in range, select the one with minimum average distance (medoid)
        candidates = np.where(in_range)[0]
        if len(candidates) == 1:
            return int(candidates[0])

        # Medoid among candidates
        sub_D = D[np.ix_(candidates, candidates)]
        mean_dist = sub_D.mean(axis=1)
        best_idx = int(np.argmin(mean_dist))

        return int(candidates[best_idx])


class AntiTruncationSelector(Selector):
    """
    选择神经元激活模式最不像截断样本的

    基于Script 20的发现：
    - 截断样本平均激活更多神经元(+7k到+13k)
    - 完整样本的神经元激活数可以预测截断风险(r=+0.467)

    策略：选择激活数量最接近"安全区"的样本，避免高风险截断模式。
    定义安全区为：日语完整样本的平均值 ≈ 11,458
    """

    def __init__(self, safe_activation_target: int = 12000):
        """
        Args:
            safe_activation_target: 目标激活数量（默认12000，基于日语）
        """
        self.safe_target = safe_activation_target

    def select(self, D: np.ndarray, run_stats):
        lengths = run_stats["lengths"]

        if len(lengths) <= 1:
            return 0

        # Select sample closest to safe target
        distances_to_target = np.abs(lengths - self.safe_target)
        candidates = np.where(distances_to_target == distances_to_target.min())[0]

        if len(candidates) == 1:
            return int(candidates[0])

        # Tie-break with medoid
        sub_D = D[np.ix_(candidates, candidates)]
        mean_dist = sub_D.mean(axis=1)
        best_idx = int(np.argmin(mean_dist))

        return int(candidates[best_idx])


class BalancedActivationSelector(Selector):
    """
    选择激活数量最接近中位数的样本

    假设：极端值（太高或太低）都不好，中位数代表"正常"模式。
    这是AntiTruncationSelector的自适应版本。

    策略：选择激活数量最接近该问题中位数的样本。
    """

    def select(self, D: np.ndarray, run_stats):
        lengths = run_stats["lengths"]

        if len(lengths) <= 1:
            return 0

        median_length = np.median(lengths)
        distances_to_median = np.abs(lengths - median_length)

        candidates = np.where(distances_to_median == distances_to_median.min())[0]

        if len(candidates) == 1:
            return int(candidates[0])

        # Tie-break with medoid
        sub_D = D[np.ix_(candidates, candidates)]
        mean_dist = sub_D.mean(axis=1)
        best_idx = int(np.argmin(mean_dist))

        return int(candidates[best_idx])


class HighOverlapSelector(Selector):
    """
    选择与其他样本重叠度最高的样本

    基于Script 17/18的发现：
    - 语言重叠度与准确率正相关（完整样本：r=+0.382, p=0.117）
    - 西班牙语有最高的平均重叠度

    假设：高重叠度意味着使用更普遍的推理模式，可能更可靠。

    策略：计算每个样本与其他样本的平均重叠率（1-distance），选择最高的。
    这本质上是MedoidSelector的变体，但更强调"相似性"而非"距离"。
    """

    def select(self, D: np.ndarray, run_stats):
        if D.shape[0] <= 1:
            return 0

        # Convert distance to overlap (similarity)
        # Assuming D is Jaccard distance: overlap = 1 - distance
        overlap = 1.0 - D

        # For each sample, compute average overlap with others (excluding self)
        n = D.shape[0]
        avg_overlaps = np.zeros(n)

        for i in range(n):
            # Exclude self-overlap (diagonal)
            others = np.concatenate([overlap[i, :i], overlap[i, i+1:]])
            avg_overlaps[i] = others.mean() if len(others) > 0 else 0

        # Select sample with highest average overlap
        return int(np.argmax(avg_overlaps))


class SpanishStyleSelector(Selector):
    """
    模仿西班牙语的成功模式

    基于Script 19的综合发现：
    - 西班牙语激活最多质量神经元(+143.8 correct vs incorrect)
    - 中等神经元激活数量(17,847，避免过度激活)
    - 中等截断率(42.4%)
    - 最高准确率(37.5%)

    策略：结合QualityNeuronSelector和BalancedActivationSelector
    1. 首先筛选激活数量在合理范围的样本(10k-25k)
    2. 在这些样本中，选择激活最多质量神经元的
    """

    def __init__(self, quality_neuron_path: str | None = None,
                 min_activation: int = 10000, max_activation: int = 25000):
        if quality_neuron_path is None:
            raise ValueError(
                "quality_neuron_path is required for SpanishStyleSelector. "
                "Pass the path to quality_neurons_results.json."
            )
        self.quality_neuron_path = quality_neuron_path
        self.min_activation = min_activation
        self.max_activation = max_activation
        self.quality_neurons = None

    def bind(self, context: SelectorContext):
        super().bind(context)

        import json
        try:
            with open(self.quality_neuron_path, 'r') as f:
                data = json.load(f)
                self.quality_neurons = set(data['quality_neurons']['neuron_ids'])
        except FileNotFoundError:
            self.quality_neurons = set()

    def select(self, D: np.ndarray, run_stats):
        lengths = run_stats["lengths"]

        if len(lengths) <= 1:
            return 0

        # Step 1: Filter by activation range
        in_range = (lengths >= self.min_activation) & (lengths <= self.max_activation)

        if not np.any(in_range):
            # Fallback to medoid if no samples in range
            meanD = D.mean(axis=1)
            return int(np.argmin(meanD))

        candidates = np.where(in_range)[0]

        # Step 2: Among candidates, select by quality neurons
        if self.quality_neurons is None or len(self.quality_neurons) == 0:
            # Fallback to medoid among candidates
            sub_D = D[np.ix_(candidates, candidates)]
            mean_dist = sub_D.mean(axis=1)
            return int(candidates[np.argmin(mean_dist)])

        cache = self._context.cache
        run_indices = run_stats.get('run_indices', list(range(D.shape[0])))

        quality_counts = []
        for idx in candidates:
            run_idx = run_indices[idx]
            start, end = cache.row_ptr[run_idx], cache.row_ptr[run_idx + 1]
            activated_neurons = set(cache.keys[start:end])
            quality_count = len(activated_neurons & self.quality_neurons)
            quality_counts.append(quality_count)

        # Select candidate with highest quality neuron count
        best_candidate_idx = int(np.argmax(quality_counts))
        return int(candidates[best_candidate_idx])


# Selector registry for easy access
INSIGHT_SELECTORS = {
    'quality-neuron': QualityNeuronSelector,
    'low-complexity': LowComplexitySelector,
    'anti-truncation': AntiTruncationSelector,
    'balanced': BalancedActivationSelector,
    'high-overlap': HighOverlapSelector,
    'spanish-style': SpanishStyleSelector,
}


if __name__ == "__main__":
    print("Insight-Based Selectors:")
    for name, cls in INSIGHT_SELECTORS.items():
        doc_lines = cls.__doc__.split('\n')
        desc = doc_lines[1].strip() if len(doc_lines) > 1 else ""
        print(f"  - {name}: {desc}")
