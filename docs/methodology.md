# Methodology

This document explains the analysis methods, language detection techniques, and code-switch quantification approaches used in this project.

## Table of Contents

1. [Language Detection](#language-detection)
2. [Code-Switch Score](#code-switch-score)
3. [Language Entropy](#language-entropy)
4. [Entropy vs CS Score Comparison](#entropy-vs-cs-score-comparison)
5. [Neuron Activation Analysis](#neuron-activation-analysis)
6. [FAQ](#faq)

---

## Language Detection

### Unicode-Based Character Classification

Language is detected character-by-character using Unicode code point ranges:

| Language | Unicode Range(s) | Description |
|----------|-----------------|-------------|
| English | U+0041–U+005A, U+0061–U+007A | Basic Latin A-Z, a-z |
| Chinese | U+4E00–U+9FFF | CJK Unified Ideographs |
| Arabic | U+0600–U+06FF | Arabic script |
| Japanese | U+3040–U+309F, U+30A0–U+30FF | Hiragana + Katakana |
| Korean | U+AC00–U+D7AF | Hangul syllables |
| Russian | U+0400–U+04FF | Cyrillic |
| Thai | U+0E00–U+0E7F | Thai |
| Bengali | U+0980–U+09FF | Bengali |
| Telugu | U+0C00–U+0C7F | Telugu |
| Latin-ext | U+00C0–U+017F | Extended Latin (vi, fr, de, es, pt, it) |

### Language Extraction from Problem IDs

Problem IDs follow the format `"top-{lang}-{num}"`:
```
"top-ar-5"  → language: "ar" (Arabic), problem: 5
"top-en-12" → language: "en" (English), problem: 12
```

### Thinking Text Extraction

The model's reasoning process is extracted from `<think>...</think>` tags:
```python
import re
think_match = re.search(r'<think>(.*?)</think>', generated_text, re.DOTALL)
thinking_text = think_match.group(1) if think_match else None
```

---

## Code-Switch Score

### Definition

Code-switching (CS) occurs when a model switches between languages during reasoning. The CS score quantifies this mixing.

### Calculation (3 Steps)

**Step 1**: Extract thinking text from `<think>` tags

**Step 2**: Detect language distribution via Unicode ranges
```
Example (Arabic problem thinking):
  English chars: 8,234 (78.5%)
  Arabic chars:    891 (8.5%)
  Digits:          456 (4.3%)
  Other:           912 (8.7%)
```

**Step 3**: Compute CS score using heuristic formula:
```
If question_lang == 'en': CS = 0.0  (no code-switch possible)
If en_ratio > 0.5:
    If native_ratio > 0.05: CS = en_ratio + native_ratio × 2  (strong CS)
    Else: CS = en_ratio × 0.5  (moderate CS)
Else:
    CS = native_ratio × 0.3  (low CS)
```

### Interpretation

| CS Score | Meaning | Example |
|----------|---------|---------|
| 0.0 | No code-switch | English question |
| 0.0–0.4 | Low CS | Thinking mostly in native language |
| 0.4–0.8 | Medium CS | Mixed reasoning |
| 0.8–1.2 | High CS | English-dominant with native elements |
| >1.2 | Extreme CS | Heavy mixing |

### Limitations

- Character-level detection is coarse (cannot distinguish word-level switches)
- Heuristic thresholds (0.5, 0.05) are manually tuned
- Latin-script languages (es, fr, de) are difficult to distinguish from English
- Position/temporal patterns within thinking text are ignored

---

## Language Entropy

### Definition

Shannon entropy measures the uncertainty/diversity of language distribution in thinking text:

```
H = -Σ p(lang) × log₂(p(lang))
```

where `p(lang)` is the proportion of characters detected as language `lang`.

### Calculation

1. Classify each character by Unicode range (excluding digits, symbols, whitespace)
2. Compute proportion for each detected language
3. Apply Shannon entropy formula

### Interpretation

| Entropy | Meaning |
|---------|---------|
| 0.0 | Monolingual thinking |
| 0.5–1.0 | Low mixing |
| 1.0–2.0 | Moderate mixing (optimal) |
| 2.0–3.0 | High mixing |
| >3.0 | Extreme mixing (many languages) |

Maximum possible entropy: `log₂(N)` where N is the number of detected languages.

### Advantages Over CS Score

1. **Mathematically grounded**: Based on information theory, not heuristics
2. **Parameter-free**: No manual thresholds to tune
3. **Direct interpretation**: Measured in bits of uncertainty
4. **Language-agnostic**: Same formula works for any language combination
5. **Stronger discrimination**: +68.8% improvement vs +38.2% for CS score

---

## Entropy vs CS Score Comparison

| Feature | CS Score | Language Entropy |
|---------|---------|-----------------|
| Foundation | Heuristic | Information theory |
| Parameters | 3 manual thresholds | None |
| Scale | 0 to ~1.5 (arbitrary) | 0 to log₂(N) bits |
| Optimal zone | Medium CS | Medium entropy |
| Improvement | +38.2% (mid vs low) | +68.8% (mid vs low) |
| Reproducibility | Depends on thresholds | Fully deterministic |

Both methods reveal the same inverted-U pattern, but entropy provides stronger signal with simpler implementation.

---

## Neuron Activation Analysis

### Jaccard Distance

Pairwise sample similarity is measured using Jaccard distance on neuron activation sets:

```
J(A, B) = 1 - |A ∩ B| / |A ∪ B|
```

where A and B are sets of activated neuron indices.

### Backend Selection

| Activation Set Size | Backend | Reason |
|--------------------|---------|--------|
| < 4,096 | NumPy | Faster for small sets |
| ≥ 4,096 | Roaring Bitmap | 3-5x faster for large sets |

### Selector Algorithms

Selectors choose one representative sample per problem group:

| Selector | Strategy |
|----------|----------|
| Medoid | Minimize mean distance to all others |
| KNN-Medoid | Medoid of k-nearest neighbors |
| DBSCAN-Medoid | Medoid of largest DBSCAN cluster |
| ConsensusMin | Consensus of min-activation and medoid |
| Min/Max Activation | Select by activation count |
| Baseline | Random selection |

### Quality Neuron Identification

1. For each neuron, count activations in correct vs incorrect samples
2. Compute activation difference (correct - incorrect)
3. Neurons with high positive difference are "quality neurons"
4. Top 500 quality neurons are selected based on cross-language consistency

---

## FAQ

### Q: Why do charts sometimes show garbled text?
**A**: Chinese characters require specific font support. Use English labels or configure matplotlib:
```python
plt.rcParams['font.sans-serif'] = ['DejaVu Sans']
```

### Q: How is code-switch identified in Latin-script languages?
**A**: For languages sharing Latin script (Spanish, French, German, etc.), character-level detection cannot distinguish them from English. Their CS scores are less reliable than for Arabic, Chinese, Japanese, Korean, or Russian.

### Q: Why is medium code-switch optimal?
**A**: The inverted-U curve suggests:
- **Too little mixing**: Model may not fully leverage English reasoning capabilities
- **Optimal mixing**: Combines English reasoning patterns with native language understanding
- **Too much mixing**: Excessive switching disrupts coherent reasoning flow

### Q: Can this method detect word-level code-switching?
**A**: No. The current character-level approach detects script-level mixing. Word-level or phrase-level code-switch detection would require tokenization and language identification at the token level.

### Q: What is the practical value of these findings?
**A**: Applications include:
1. **Prompt engineering**: Encourage moderate language mixing for non-English tasks
2. **Model training**: Augment training data with controlled code-switch examples
3. **Evaluation design**: Account for language-specific generation failure rates
4. **Selector design**: Use entropy-aware selection for representative sample choice

### Q: Why does low entropy NOT improve accuracy?
**A**: Counterintuitively, purely monolingual reasoning (low entropy) underperforms mixed reasoning. This suggests the model's strongest reasoning pathways involve cross-lingual activation patterns that manifest as moderate language mixing in output text.
