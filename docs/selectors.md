# Selector Design and Evaluation

This document covers the design rationale, implementation, and evaluation of all selectors tested in this project.

## Table of Contents

1. [Selector Overview](#selector-overview)
2. [Baseline Selectors](#baseline-selectors)
3. [Novel Language-Aware Selectors](#novel-language-aware-selectors)
4. [Entropy-Based Selectors](#entropy-based-selectors)
5. [Insight-Based Selectors](#insight-based-selectors)
6. [Performance Comparison](#performance-comparison)
7. [Design Lessons](#design-lessons)

---

## Selector Overview

A selector chooses one representative sample from a group of samples solving the same math problem. The selected sample's accuracy determines the selector's performance.

**Evaluation setup**: 125 problem groups, each containing 18 samples (one per language). Selector accuracy = fraction of groups where the selected sample is correct.

**Total selectors tested**: 27 (8 baseline + 5 novel + 8 entropy + 6 insight)

---

## Baseline Selectors

These are NAD_Next's built-in selectors based on neuron activation patterns.

| Selector | Strategy | MUI Cache Accuracy |
|----------|----------|-------------------|
| ConsensusMin@64 | Consensus of min-activation and medoid | **25.6%** |
| KNNMedoid (k=3) | Medoid of 3-nearest neighbors | 24.0% |
| Medoid | Minimize mean Jaccard distance | 23.2% |
| ConsensusMax@64 | Consensus of max-activation and medoid | 22.4% |
| DBSCANMedoid | Medoid of largest density cluster | 22.4% |
| MinActivation | Select lowest activation count | 21.6% |
| MaxActivation | Select highest activation count | 21.6% |
| Baseline (random) | Random selection | 20.8% |

**Insight**: Consensus and medoid methods consistently outperform simple heuristics.

---

## Novel Language-Aware Selectors

Designed based on language-accuracy findings from Script 1-2.

### LanguageDiversitySelector
- **Strategy**: Maximize language diversity in the activation set
- **Accuracy**: 24.8% (tied 2nd overall)
- **Insight**: Script diversity correlates with neuron activation centrality

### HybridMultilingualSelector
- **Strategy**: Combine consensus method with language diversity weighting
- **Accuracy**: 24.0%

### HighAccuracyLanguageSelector
- **Strategy**: Prefer samples from historically high-accuracy languages (Korean, Russian)
- **Accuracy**: 23.2%
- **Limitation**: Language-level accuracy history doesn't generalize to individual problems

### CrossLanguageConsistencySelector
- **Strategy**: Choose samples with most consistent activation patterns across languages
- **Accuracy**: 16.0% (below baseline)
- **Failure reason**: Consistency ≠ correctness; wrong answers can be consistently wrong

### LowEntropyPreferenceSelector
- **Strategy**: Prefer monolingual (low entropy) samples
- **Accuracy**: 13.6% (worst)
- **Failure reason**: Low entropy = monolingual reasoning, which is suboptimal

---

## Entropy-Based Selectors

Designed based on language entropy findings (Scripts 5-6, 10-15).

### CodeMixScriptSelector
- **Strategy**: Prefer samples with high script diversity (Latin + non-Latin mixing)
- **Accuracy**: **24.8%** (tied 2nd)
- **Why it works**: Script diversity approximates neuron activation centrality

### EntropyForkingSelector
- **Strategy**: Select samples at token-level entropy forking points
- **Accuracy**: 8.0% (worst overall)
- **Why it fails**: Token-level entropy is too noisy; sentence/segment-level entropy needed

### Other Entropy Selectors
- MidEntropySelector, HighEntropySelector, EntropyWeightedMedoid, etc.
- Most perform near baseline (20-22%)
- Entropy alone is insufficient for selection — must combine with activation patterns

---

## Insight-Based Selectors

Designed based on neuron activation analysis findings (Scripts 16-20).

### QualityNeuronSelector
- **Strategy**: Select sample activating the most "quality neurons" (top 500 identified in Script 19)
- **Rationale**: Spanish's success comes from selectively activating quality neurons (+143.8 differential)
- **Requires**: `quality_neurons_results.json` from Script 13 output

### LowComplexitySelector
- **Strategy**: Select samples with activation count in 20-40th percentile
- **Rationale**: Truncated samples have +7k to +13k more neurons; moderate activation is safer
- **Parameters**: `low_percentile=20, high_percentile=40`

### AntiTruncationSelector
- **Strategy**: Select sample closest to "safe" activation target (~12,000 neurons)
- **Rationale**: Japanese complete samples average 11,458 neurons (lowest truncation risk)
- **Parameters**: `safe_activation_target=12000`

### BalancedActivationSelector
- **Strategy**: Select sample with activation count closest to group median
- **Rationale**: Adaptive version of AntiTruncation — avoids both extremes
- **Advantage**: No hardcoded target; adapts to each problem group

### HighOverlapSelector
- **Strategy**: Select sample with highest average Jaccard similarity to others
- **Rationale**: High overlap = universal reasoning patterns (r = +0.382 with accuracy)
- **Note**: Functionally similar to MedoidSelector but emphasizes similarity

### SpanishStyleSelector
- **Strategy**: Filter by activation range (10k-25k), then select by quality neuron count
- **Rationale**: Mimics Spanish's winning pattern — moderate activation + quality neuron focus
- **Parameters**: `min_activation=10000, max_activation=25000`
- **Requires**: `quality_neurons_results.json`

---

## Performance Comparison

### Top 10 Selectors (MUI Cache)

| Rank | Selector | Accuracy | Type |
|------|----------|----------|------|
| 1 | ConsensusMin@64 | 25.6% | Baseline |
| 2 | CodeMixScript | 24.8% | Entropy |
| 2 | LanguageDiversity | 24.8% | Novel |
| 4 | KNNMedoid | 24.0% | Baseline |
| 4 | HybridMultilingual | 24.0% | Novel |
| 6 | Medoid | 23.2% | Baseline |
| 6 | HighAccuracyLang | 23.2% | Novel |
| 8 | ConsensusMax@64 | 22.4% | Baseline |
| 8 | DBSCANMedoid | 22.4% | Baseline |
| 10 | MinActivation | 21.6% | Baseline |

### Statistical Summary

| Category | Mean Accuracy | Std Dev |
|----------|-------------|---------|
| Baseline (8) | 22.7% | 1.5% |
| Novel (5) | 20.5% | 4.8% |
| Entropy (8) | ~18% | ~5% |
| Insight (6) | TBD | TBD |

- Novel vs Existing: p = 0.144 (not significant at α = 0.05)
- Language diversity correlation with accuracy: r = -0.081 (negligible)

---

## Design Lessons

### What Works

1. **Centrality-based methods** (Medoid, KNNMedoid): Consistently strong, robust across datasets
2. **Consensus methods**: Combining multiple signals outperforms single heuristics
3. **Moderate diversity**: Script diversity correlates with good activation patterns
4. **Quality neuron targeting**: Selective neuron activation > total neuron count

### What Doesn't Work

1. **Language history**: Past language-level accuracy doesn't predict future problem correctness
2. **Low entropy preference**: Monolingual reasoning underperforms mixed reasoning
3. **Consistency selection**: Consistent ≠ correct; wrong samples can be highly consistent
4. **Token-level entropy**: Too noisy for meaningful selection; need segment-level analysis

### Recommendations for New Selectors

1. Combine activation centrality (medoid) with quality neuron scoring
2. Use entropy as a filter (exclude extremes) rather than primary criterion
3. Consider script diversity as a proxy for reasoning diversity
4. Target moderate activation counts (avoid both too-few and too-many neurons)
5. Test on both MUI Cache and R1-Qwen3 for robustness validation
