# CLAUDE.md

This file provides guidance to Claude Code when working with this multilingual neuron analysis project.

## Project Overview

This is a **Multilingual Neuron Analysis** project that studies the relationship between language and model accuracy, and analyzes cross-language neural activation patterns using KNN methods from the NAD_Next framework.

## Project Structure

```
multilingual_neuron_analysis/
├── config.py                  # Unified config loader (CLI > env > yaml > defaults)
├── config.yaml.example        # Configuration template
├── utils.py                   # Shared utilities (extract_language, load_eval_data, etc.)
├── pyproject.toml             # Dependencies and project metadata
├── scripts/                   # 15 analysis scripts (01-15)
│   ├── 01_language_accuracy.py      # Language-accuracy extraction
│   ├── 02_test_selectors.py         # Test NAD_Next built-in selectors
│   ├── 03_test_novel_selectors.py   # Test language-aware selectors
│   ├── 04_compare_selectors.py      # Selector comparison visualization
│   ├── 05_codeswitch_analysis.py    # Code-switch benefit analysis
│   ├── 06_compare_analyses.py       # Compare evaluation datasets
│   ├── 07_codeswitch_entropy.py     # Language entropy for code-switch
│   ├── 08_r1_qwen3_analysis.py      # R1-Qwen3 language accuracy
│   ├── 09_entropy_analysis.py       # Entropy analysis (configurable)
│   ├── 10_truncation_entropy.py     # Entropy-truncation relationship
│   ├── 11_neuron_activation.py      # Neuron activation patterns
│   ├── 12_accuracy_neuron_corr.py   # Accuracy-neuron correlation
│   ├── 13_quality_neurons.py        # Quality reasoning neurons
│   ├── 14_truncation_neuron.py      # Truncation-neuron correlation
│   └── 15_selector_comparison.py    # Full selector comparison suite
├── insight_selectors/         # 6 custom insight-based selectors
├── docs/                      # Consolidated documentation
│   ├── findings.md            # Research findings
│   ├── methodology.md         # Methods and FAQ
│   └── selectors.md           # Selector design docs
└── results/examples/          # Example output (gitkeep)
```

## Configuration System

All scripts use `config.py` for path configuration. Priority: CLI args > env vars > config.yaml > defaults.

```bash
# Option 1: config.yaml
cp config.yaml.example config.yaml
# Edit config.yaml with your paths

# Option 2: CLI args
python scripts/01_language_accuracy.py --cache-root /path/to/cache --eval-file /path/to/eval.json

# Option 3: Environment variables
export MNA_CACHE_ROOT=/path/to/cache
export MNA_EVAL_FILE=/path/to/eval.json
```

## Key Shared Utilities (utils.py)

- `extract_language(problem_id)` — "top-ar-5" → "ar"
- `extract_problem_number(problem_id)` — "top-ar-5" → 5
- `load_meta(cache_root)` — Load meta.json from cache
- `load_eval_data(eval_file)` — Load evaluation JSON (handles list/dict formats)
- `build_accuracy_map(eval_data)` — Build {problem_id: 0|1} mapping
- `detect_language_distribution(text)` — Unicode-based language character counting
- `setup_plotting()` — Configure matplotlib/seaborn defaults
- `LANGUAGE_NAMES` — {code: full_name} dictionary for 18 languages
- `LANGUAGE_RANGES` — Unicode ranges for language detection

## Data Structure

### Problem ID Format
- Pattern: `"top-{language_code}-{problem_number}"`
- Example: `"top-ar-5"` → Arabic, problem 5
- Language extraction: `problem_id.split('-')[1]`

### Cache Format
NAD_Next CSR-format cache with `meta.json`, `base/`, `index/`, `token_data/`, `rows/`.

### Evaluation Results
JSON with per-sample accuracy. Supports both `[...]` (list) and `{"results": [...]}` (dict) formats.

## Running Scripts

```bash
# All scripts support --help
python scripts/01_language_accuracy.py --help

# Scripts that need NAD_Next (02, 03, 11-15):
# Set nad_next_path in config.yaml or ensure nad is importable

# Scripts that only need eval file (05-10):
# Only require --eval-file, not --cache-root
```

## Dependencies

- Core: numpy, matplotlib, seaborn, scipy, pyroaring, pyyaml
- Optional: scikit-learn (for t-SNE in script 11)
- NAD_Next: Required for scripts 02, 03, 11-15

## Parent Project Reference

This project uses components from **NAD_Next** (parent directory):
- `nad.core.distance.engine` — Distance computation
- `nad.core.views.reader` — Cache reading
- `nad.core.selectors.impl` — Sample selection algorithms
