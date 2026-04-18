# Multilingual Neuron Analysis

Analyzing cross-language neural activation patterns in large language models to understand the relationship between language, reasoning quality, and model accuracy.

## Key Findings

- **Quality neurons are language-agnostic**: 500 "quality neurons" drive reasoning accuracy across all 18 languages, with 99.8% cross-language universality.
- **Spanish's success formula**: Selective activation of quality neurons (+143.8 differential) with moderate total activation (17,847 neurons) yields 37.5% accuracy on complete samples.
- **Middle entropy is optimal**: Moderate language mixing in reasoning (Shannon entropy) outperforms both monolingual and highly mixed reasoning — +68.8% improvement over low-entropy samples.
- **Code-switch inverted-U curve**: Medium code-switching between question language and English produces the best results (+38.2% over low CS).

## Quick Start

### 1. Install dependencies

```bash
pip install -e .
# or manually:
pip install numpy matplotlib seaborn scipy pyroaring pyyaml
```

### 2. Configure paths

```bash
cp config.yaml.example config.yaml
# Edit config.yaml with your cache and evaluation file paths
```

### 3. Run analysis

```bash
# Language-accuracy extraction
python scripts/01_language_accuracy.py

# Test built-in selectors
python scripts/02_test_selectors.py

# All scripts support --help for CLI options
python scripts/01_language_accuracy.py --help
```

## Project Structure

```
multilingual_neuron_analysis/
├── config.py                  # Unified configuration loader
├── config.yaml.example        # Configuration template
├── utils.py                   # Shared utility functions
├── scripts/
│   ├── 01_language_accuracy.py      # Language-accuracy extraction & stats
│   ├── 02_test_selectors.py         # Test NAD_Next built-in selectors
│   ├── 03_test_novel_selectors.py   # Test language-aware selectors
│   ├── 04_compare_selectors.py      # Comprehensive selector comparison
│   ├── 05_codeswitch_analysis.py    # Code-switch benefit analysis
│   ├── 06_compare_analyses.py       # Compare two evaluation datasets
│   ├── 07_codeswitch_entropy.py     # Language entropy for code-switch
│   ├── 08_r1_qwen3_analysis.py      # R1-Qwen3 language accuracy
│   ├── 09_entropy_analysis.py       # Global/MUI entropy analysis
│   ├── 10_truncation_entropy.py     # Entropy-truncation relationship
│   ├── 11_neuron_activation.py      # Language-neuron activation patterns
│   ├── 12_accuracy_neuron_corr.py   # Accuracy-neuron correlation
│   ├── 13_quality_neurons.py        # Identify quality reasoning neurons
│   ├── 14_truncation_neuron.py      # Truncation-neuron correlation
│   └── 15_selector_comparison.py    # Full selector comparison suite
├── insight_selectors/
│   ├── __init__.py
│   └── insight_based_selectors.py   # 6 neuron-insight-based selectors
├── docs/
│   ├── findings.md            # Consolidated research findings
│   ├── methodology.md         # Methods, language detection, FAQ
│   └── selectors.md           # Selector design and evaluation
└── results/
    └── examples/              # Example output structure
```

## Configuration

All scripts use a unified configuration system. Priority order:

1. CLI arguments (`--cache-root`, `--eval-file`, `--output-dir`)
2. Environment variables (`MNA_CACHE_ROOT`, `MNA_EVAL_FILE`, `MNA_OUTPUT_DIR`)
3. `config.yaml` file
4. Default values

## Data

This project analyzes the **Polymath-Top** multilingual math dataset:

- **2,250 samples** across **18 languages**: Arabic, Bengali, Chinese, English, French, German, Indonesian, Italian, Japanese, Korean, Malay, Portuguese, Russian, Spanish, Swahili, Telugu, Thai, Vietnamese
- **Problem format**: `"top-{lang}-{num}"` (e.g., `"top-ar-5"` = Arabic, problem 5)
- **Cache format**: NAD_Next CSR-format neuron activation cache with `meta.json`, `base/`, `index/`

## Dependencies

- Python >= 3.9
- numpy, matplotlib, seaborn, scipy, pyroaring, pyyaml
- [NAD_Next](../README.md) (for neuron activation cache reading and distance computation)
- Optional: scikit-learn (for t-SNE/PCA visualization in script 11)

## Scripts Overview

| Script | Purpose | Requires Cache | Requires NAD |
|--------|---------|:-:|:-:|
| 01 | Language-accuracy statistics | Yes | No |
| 02 | Test 8 built-in selectors | Yes | Yes |
| 03 | Test 5 novel selectors | Yes | Yes |
| 04 | Compare all selectors visually | No | No |
| 05 | Code-switch analysis | No | No |
| 06 | Compare two evaluation datasets | No | No |
| 07 | Code-switch entropy analysis | No | No |
| 08 | R1-Qwen3 language accuracy | No | No |
| 09 | Entropy analysis (configurable dataset) | No | No |
| 10 | Truncation-entropy relationship | No | No |
| 11 | Neuron activation patterns per language | Yes | Yes |
| 12 | Accuracy-neuron correlation | Yes | Yes |
| 13 | Identify quality reasoning neurons | Yes | Yes |
| 14 | Truncation-neuron correlation | Yes | Yes |
| 15 | Full selector comparison suite | Yes | Yes |

## Research Questions

1. **RQ1**: Do different languages show significantly different accuracy rates?
2. **RQ2**: How similar are neural activation patterns for the same problem across languages?
3. **RQ3**: Can we identify "language-agnostic" reasoning neurons?
4. **RQ4**: Does selector design improve cross-language generalization?

See [docs/findings.md](docs/findings.md) for detailed answers.

## Acknowledgements

This project builds on the **Neuron Agreement Decoding (NAD)** framework proposed in:

> Kang Chen, Yaoning Wang, Kai Xiong, Zhuoka Feng, Wenhe Sun, Haotian Chen, and Yixin Cao.
> **"Do LLMs Signal When They're Right? Evidence from Neuron Agreement."**
> arXiv preprint arXiv:2510.26277, 2025.
> [[Paper]](https://arxiv.org/abs/2510.26277)

NAD demonstrates that correct LLM responses activate substantially fewer unique neurons and exhibit stronger cross-sample agreement, enabling unsupervised selection of high-quality reasoning trajectories. This multilingual analysis extends those findings to cross-language settings.

## Citation

If you use this work in your research, please cite:

```bibtex
@article{chen2025nad,
  title={Do LLMs Signal When They're Right? Evidence from Neuron Agreement},
  author={Chen, Kang and Wang, Yaoning and Xiong, Kai and Feng, Zhuoka and Sun, Wenhe and Chen, Haotian and Cao, Yixin},
  journal={arXiv preprint arXiv:2510.26277},
  year={2025}
}
```

## License

[MIT](LICENSE)
