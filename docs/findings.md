# Research Findings

This document consolidates all research findings from the multilingual neuron analysis project.

## Table of Contents

1. [Overview](#overview)
2. [Language-Accuracy Analysis](#language-accuracy-analysis)
3. [Code-Switch Analysis](#code-switch-analysis)
4. [Language Entropy Analysis](#language-entropy-analysis)
5. [Cross-Cache Entropy Comparison](#cross-cache-entropy-comparison)
6. [Neuron Activation Patterns](#neuron-activation-patterns)
7. [Quality Neurons](#quality-neurons)
8. [Selector Performance](#selector-performance)
9. [Data Clarifications](#data-clarifications)

---

## Overview

This project analyzes 2,250 multilingual math reasoning samples (Polymath-Top dataset) across 18 languages using the NAD_Next neuron activation framework. Two evaluation datasets were used:

- **MUI Cache (Dec 4)**: 18.2% mean accuracy, balanced sampling (125/language)
- **R1-Qwen3 (Dec 5)**: 10.0% mean accuracy, unbalanced sampling (60-108/language)

Key research questions:
1. Do different languages show significantly different accuracy rates?
2. How similar are neural activation patterns for the same problem across languages?
3. Can we identify "language-agnostic" reasoning neurons?
4. Does selector design improve cross-language generalization?

---

## Language-Accuracy Analysis

### MUI Cache Dataset (Dec 4)

| Language | Samples | Accuracy | Rank |
|----------|---------|----------|------|
| ko (Korean) | 125 | 22.4% | 1 |
| ru (Russian) | 125 | 22.4% | 2 |
| pt (Portuguese) | 125 | 21.6% | 3 |
| de (German) | 125 | 20.0% | 4 |
| it (Italian) | 125 | 19.2% | 5 |
| en (English) | 125 | 18.4% | 6 |
| fr (French) | 125 | 18.4% | 7 |
| zh (Chinese) | 125 | 18.4% | 8 |
| sw (Swahili) | 125 | 11.2% | 18 |

**Key Finding**: Non-Latin script languages (Korean, Russian) outperform English, suggesting code-switching benefits.

### R1-Qwen3 Dataset (Dec 5)

- Overall accuracy: 5.8% (130/2250 all samples) or 9.1% (120/1320 filtered with `<think>` tags)
- 38.7% of samples (870) failed to generate complete thinking process
- English has highest generation failure rate (52%) but highest filtered accuracy (15.0%)

**Accuracy Discrepancy**: The 7.2% vs 15.0% English accuracy comes from counting method — full vs filtered (excluding no-thinking samples).

---

## Code-Switch Analysis

### Definition

Code-switching occurs when a model uses English for reasoning on non-English problems, mixing the problem's native language with English thinking.

### Key Finding: Inverted-U Curve

| CS Level | Accuracy | Sample Count |
|----------|----------|-------------|
| Low CS (<33%ile) | 7.6% | ~440 |
| Medium CS (33-67%ile) | 10.5% | ~440 |
| High CS (>67%ile) | 9.2% | ~440 |

**Medium code-switching is optimal** — a +38.2% relative improvement over low CS.

### Hypothesis Validation

| Hypothesis | Result |
|-----------|--------|
| H1: Low-resource languages > English | Depends on dataset |
| H2: High CS > Low CS | Partially validated (medium > low) |
| H3: Inverted-U relationship | Validated |

### Language-Specific Patterns

- Latin-script languages (es, fr, de, pt, it): High CS scores (>0.9), more English reasoning
- Non-Latin scripts (ar, ja, zh, ko, ru): Variable CS scores, language-specific reasoning patterns
- Script similarity strongly affects code-switch effectiveness

---

## Language Entropy Analysis

### Method

Shannon entropy `H = -Σ p·log₂(p)` measures language mixing in thinking text, where p is the proportion of each detected language's characters.

### Results: Middle Entropy Optimal

| Entropy Level | MUI Cache Accuracy | R1-Qwen3 Accuracy |
|--------------|-------------------|-------------------|
| Low | 27.2% | 7.3% |
| **Middle** | **39.1%** | **12.3%** |
| High | 29.6% | 8.5% |

### Entropy vs CS Score Comparison

| Metric | CS Score Method | Entropy Method |
|--------|----------------|----------------|
| Improvement | +38.2% | +68.8% |
| Foundation | Heuristic thresholds | Information theory |
| Parameters | Manual weights (2, 0.5, 0.3) | None |
| Interpretation | Arbitrary scale | Bits of uncertainty |

**Entropy method is superior**: mathematically grounded, parameter-free, and shows stronger discrimination.

---

## Cross-Cache Entropy Comparison

Despite a 3.2x accuracy difference between MUI Cache (18.2%) and R1-Qwen3 (5.8%):

- **Consistent pattern**: Middle entropy optimal in both caches
- **Relative benefit scales inversely with model capability**: weaker model shows +68.8% vs +43.8%
- **Generation success rates similar**: ~61% in both caches
- **Language rankings highly correlated** between caches

**Theory**: Model capacity inversely correlates with relative entropy benefit — weaker models rely more on language mixing for reasoning.

---

## Neuron Activation Patterns

### Per-Language Activation Statistics

- Spanish: 17,847 mean activated neurons, moderate activation
- Japanese: 11,458 (lowest among complete samples)
- Truncated samples: +7,000 to +13,000 more neurons than complete samples

### Truncation Correlation

- Neuron activation count predicts truncation risk: r = +0.467
- Complete samples activate fewer neurons overall
- Anti-truncation strategy: target ~12,000 activated neurons (Japanese baseline)

### Language Overlap Analysis

- Language overlap correlates positively with accuracy (complete samples: r = +0.382, p = 0.117)
- Spanish has highest average overlap with other languages
- 99.8% of quality neurons are universal (cross-language)

---

## Quality Neurons

### Discovery (Script 19)

500 "quality neurons" identified — neurons activated significantly more in correct vs incorrect samples.

| Language | Quality Neuron Activation Diff (Correct - Incorrect) |
|----------|-----------------------------------------------------|
| **es (Spanish)** | **+143.8** (highest) |
| ko (Korean) | +98.2 |
| pt (Portuguese) | +87.5 |
| sw (Swahili) | +12.3 (lowest) |

### Characteristics

- These neurons are **99.8% universal** — present across all languages
- Selective activation of quality neurons, not total neuron count, predicts accuracy
- Spanish achieves 37.5% accuracy in complete samples through quality neuron selection

---

## Selector Performance

### Baseline Selectors (8 NAD_Next built-in)

| Selector | MUI Cache Accuracy |
|----------|-------------------|
| ConsensusMin@64 | 25.6% |
| KNNMedoid | 24.0% |
| Medoid | 23.2% |
| Baseline (random) | 20.8% |

### Novel Selectors (5 language-aware)

| Selector | Accuracy | Strategy |
|----------|----------|----------|
| LanguageDiversity | 24.8% | Maximize language diversity |
| HybridMultilingual | 24.0% | Combine consensus + diversity |
| HighAccuracyLang | 23.2% | Prefer historically high-accuracy languages |
| CrossLangConsistency | 16.0% | Prefer cross-language consistent samples |
| LowEntropyPref | 13.6% | Prefer low-entropy samples |

### Entropy-Based Selectors (8 additional)

| Selector | Accuracy | Key Insight |
|----------|----------|-------------|
| CodeMixScript | 24.8% | Script diversity ≈ neuron activation centrality |
| EntropyForking | 8.0% | Token-level entropy insufficient |

### Insight-Based Selectors (6 neuron-analysis-based)

Tested on complete-only samples:
- QualityNeuronSelector, LowComplexitySelector, AntiTruncationSelector
- BalancedActivationSelector, HighOverlapSelector, SpanishStyleSelector

### Key Lessons

1. **Effective strategies**: Consensus methods, medoid centrality, moderate language diversity
2. **Failed strategies**: Pure language consistency, low entropy preference, extreme activation targets
3. **Counterintuitive**: Low entropy is NOT optimal — middle entropy samples are best
4. **Statistical significance**: Novel vs existing selectors p = 0.144 (not significant at α = 0.05)

---

## Data Clarifications

### Two Evaluation Files

| Property | MUI Cache (Dec 4) | R1-Qwen3 (Dec 5) |
|----------|-------------------|-------------------|
| File | `eval_polymath-top_FLASH_ATTN_20251204_062353.json` | `eval_polymath-top_FLASH_ATTN_20251205_024128_no_logprobs.json` |
| Mean Accuracy | 18.2% | 10.0% |
| Sampling | Balanced (125/lang) | Unbalanced (60-108/lang) |
| Top Language | Korean (22.4%) | English (15.0%) |
| Has Logprobs | Yes | No |

### English Accuracy Dual Nature

- Full accuracy: 7.2% (9/125 correct)
- Filtered accuracy: 15.0% (9/60 with thinking)
- 52% generation failure rate (65/125 no `<think>` tags)
- All 65 non-thinking samples are incorrect

### Ranking Reversal

- MUI Cache: Small languages > English
- R1-Qwen3: English > Small languages
- Cause: Different model configurations and inference runs
