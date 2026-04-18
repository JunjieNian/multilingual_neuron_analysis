"""Shared utility functions for multilingual neuron analysis scripts."""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

# ---------------------------------------------------------------------------
# Language metadata
# ---------------------------------------------------------------------------

LANGUAGE_NAMES: Dict[str, str] = {
    "ar": "Arabic",
    "bn": "Bengali",
    "de": "German",
    "en": "English",
    "es": "Spanish",
    "fr": "French",
    "id": "Indonesian",
    "it": "Italian",
    "ja": "Japanese",
    "ko": "Korean",
    "ms": "Malay",
    "pt": "Portuguese",
    "ru": "Russian",
    "sw": "Swahili",
    "te": "Telugu",
    "th": "Thai",
    "vi": "Vietnamese",
    "zh": "Chinese",
}

# Unicode ranges for language detection in generated text
LANGUAGE_RANGES: Dict[str, List[Tuple[int, int]]] = {
    "en": [(0x0041, 0x005A), (0x0061, 0x007A)],
    "zh": [(0x4E00, 0x9FFF)],
    "ar": [(0x0600, 0x06FF)],
    "ja": [(0x3040, 0x309F), (0x30A0, 0x30FF)],
    "ko": [(0xAC00, 0xD7AF)],
    "ru": [(0x0400, 0x04FF)],
    "th": [(0x0E00, 0x0E7F)],
    "bn": [(0x0980, 0x09FF)],
    "te": [(0x0C00, 0x0C7F)],
    "vi": [(0x0041, 0x005A), (0x0061, 0x007A), (0x00C0, 0x017F)],
    "id": [(0x0041, 0x005A), (0x0061, 0x007A)],
    "ms": [(0x0041, 0x005A), (0x0061, 0x007A)],
    "sw": [(0x0041, 0x005A), (0x0061, 0x007A)],
    "it": [(0x0041, 0x005A), (0x0061, 0x007A), (0x00C0, 0x017F)],
    "fr": [(0x0041, 0x005A), (0x0061, 0x007A), (0x00C0, 0x017F)],
    "de": [(0x0041, 0x005A), (0x0061, 0x007A), (0x00C0, 0x017F)],
    "es": [(0x0041, 0x005A), (0x0061, 0x007A), (0x00C0, 0x017F)],
    "pt": [(0x0041, 0x005A), (0x0061, 0x007A), (0x00C0, 0x017F)],
}


# ---------------------------------------------------------------------------
# Problem ID helpers
# ---------------------------------------------------------------------------

def extract_language(problem_id: str) -> str:
    """Extract language code from problem_id.

    Format: ``"top-{lang}-{num}"`` → ``"{lang}"``

    Example::

        >>> extract_language("top-ar-5")
        'ar'
    """
    parts = problem_id.split("-")
    if len(parts) >= 2:
        return parts[1]
    return "unknown"


def extract_problem_number(problem_id: str) -> int:
    """Extract problem number from problem_id.

    Example::

        >>> extract_problem_number("top-ar-5")
        5
    """
    parts = problem_id.split("-")
    if len(parts) >= 3:
        try:
            return int(parts[2])
        except ValueError:
            pass
    return -1


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def load_meta(cache_root: Path | str) -> dict:
    """Load ``meta.json`` from a cache directory."""
    path = Path(cache_root) / "meta.json"
    with open(path, "r") as f:
        return json.load(f)


def load_eval_data(eval_file: Path | str) -> List[dict]:
    """Load evaluation JSON and return the list of result records.

    Handles both ``[...]`` (list) and ``{"results": [...]}`` (dict) formats.
    """
    with open(eval_file, "r", encoding="utf-8") as f:
        data = json.load(f)

    if isinstance(data, list):
        return data
    if isinstance(data, dict) and "results" in data:
        return data["results"]
    return data if isinstance(data, list) else []


def build_accuracy_map(eval_data: List[dict], threshold: float = 50.0) -> Dict[str, int]:
    """Build a ``{problem_id: 0|1}`` mapping from evaluation records.

    Accuracy values above *threshold* are treated as correct (1).
    """
    acc_map: Dict[str, int] = {}
    for record in eval_data:
        if not isinstance(record, dict):
            continue
        pid = record.get("problem_id")
        stats = record.get("statistics", {})
        accuracy = stats.get("accuracy")
        if pid and accuracy is not None:
            acc_map[pid] = 1 if float(accuracy) > threshold else 0
    return acc_map


# ---------------------------------------------------------------------------
# Language detection in text
# ---------------------------------------------------------------------------

def detect_language_distribution(text: str) -> Tuple[Dict[str, int], int]:
    """Count characters belonging to each language's Unicode range.

    Returns ``(lang_counts, total_detected)`` where *lang_counts* maps
    language codes to character counts.
    """
    lang_counts: Dict[str, int] = defaultdict(int)
    for char in text:
        code = ord(char)
        for lang, ranges in LANGUAGE_RANGES.items():
            for start, end in ranges:
                if start <= code <= end:
                    lang_counts[lang] += 1
                    break
    return dict(lang_counts), sum(lang_counts.values())


# ---------------------------------------------------------------------------
# Plotting helpers
# ---------------------------------------------------------------------------

def setup_plotting():
    """Configure matplotlib/seaborn defaults for publication-quality figures."""
    import matplotlib.pyplot as plt
    import seaborn as sns

    sns.set_style("whitegrid")
    plt.rcParams.update({
        "figure.dpi": 150,
        "savefig.dpi": 150,
        "font.size": 10,
        "axes.titlesize": 12,
        "axes.labelsize": 10,
    })


# ---------------------------------------------------------------------------
# I/O helpers
# ---------------------------------------------------------------------------

def save_results(data: Any, output_dir: Path | str, name: str, *,
                 indent: int = 2) -> Path:
    """Save *data* as JSON to ``output_dir/name.json`` and return the path."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"{name}.json"
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=indent, ensure_ascii=False)
    return path


def load_json(path: Path | str) -> Any:
    """Load and return parsed JSON from *path*."""
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)
