"""Unified configuration loader for multilingual neuron analysis.

Priority: CLI args > environment variables > config.yaml > defaults.
"""

from __future__ import annotations

import argparse
import os
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import yaml


@dataclass
class Config:
    """Project-wide configuration."""

    cache_root: Path
    eval_file: Path
    output_dir: Path = field(default_factory=lambda: Path("./results"))
    nad_next_path: Optional[Path] = None
    quality_neuron_path: Optional[Path] = None

    def __post_init__(self):
        self.cache_root = Path(self.cache_root)
        self.eval_file = Path(self.eval_file)
        self.output_dir = Path(self.output_dir)
        if self.nad_next_path is not None:
            self.nad_next_path = Path(self.nad_next_path)
        if self.quality_neuron_path is not None:
            self.quality_neuron_path = Path(self.quality_neuron_path)

    def validate(self, require_cache: bool = True, require_eval: bool = True):
        """Check that required paths exist, raise with friendly messages."""
        if require_cache and not self.cache_root.exists():
            raise FileNotFoundError(
                f"Cache root not found: {self.cache_root}\n"
                "  Set it in config.yaml, via --cache-root, or MNA_CACHE_ROOT env var."
            )
        if require_eval and not self.eval_file.exists():
            raise FileNotFoundError(
                f"Evaluation file not found: {self.eval_file}\n"
                "  Set it in config.yaml, via --eval-file, or MNA_EVAL_FILE env var."
            )

    def ensure_output_dir(self, subdir: str = "") -> Path:
        """Create and return the output directory (optionally with a subdirectory)."""
        out = self.output_dir / subdir if subdir else self.output_dir
        out.mkdir(parents=True, exist_ok=True)
        return out

    def setup_nad_path(self):
        """Add NAD_Next to sys.path if configured and not already importable."""
        try:
            import nad  # noqa: F401
        except ImportError:
            if self.nad_next_path and self.nad_next_path.exists():
                sys.path.insert(0, str(self.nad_next_path))


def add_config_args(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    """Add standard --config, --cache-root, --eval-file, --output-dir arguments."""
    parser.add_argument("--config", type=str, default=None,
                        help="Path to config.yaml (default: ./config.yaml)")
    parser.add_argument("--cache-root", type=str, default=None,
                        help="Path to neuron activation cache directory")
    parser.add_argument("--eval-file", type=str, default=None,
                        help="Path to evaluation JSON file")
    parser.add_argument("--output-dir", type=str, default=None,
                        help="Output directory for results (default: ./results)")
    return parser


def load_config(args: argparse.Namespace | None = None) -> Config:
    """Build a Config by merging CLI args, env vars, and config.yaml.

    Priority: CLI args > environment variables > config.yaml > defaults.
    """
    # --- Defaults ---------------------------------------------------------
    values: dict = {
        "cache_root": None,
        "eval_file": None,
        "output_dir": "./results",
        "nad_next_path": None,
        "quality_neuron_path": None,
    }

    # --- config.yaml layer ------------------------------------------------
    config_path_candidates = ["config.yaml"]
    if args and getattr(args, "config", None):
        config_path_candidates.insert(0, args.config)

    for candidate in config_path_candidates:
        p = Path(candidate)
        if p.exists():
            with open(p) as f:
                yaml_cfg = yaml.safe_load(f) or {}
            for key in values:
                if key in yaml_cfg and yaml_cfg[key] is not None:
                    values[key] = yaml_cfg[key]
            break

    # --- Environment variable layer ---------------------------------------
    env_mapping = {
        "cache_root": "MNA_CACHE_ROOT",
        "eval_file": "MNA_EVAL_FILE",
        "output_dir": "MNA_OUTPUT_DIR",
        "nad_next_path": "MNA_NAD_NEXT_PATH",
        "quality_neuron_path": "MNA_QUALITY_NEURON_PATH",
    }
    for key, env_var in env_mapping.items():
        val = os.environ.get(env_var)
        if val:
            values[key] = val

    # --- CLI args layer ---------------------------------------------------
    if args:
        cli_mapping = {
            "cache_root": "cache_root",
            "eval_file": "eval_file",
            "output_dir": "output_dir",
        }
        for cfg_key, arg_key in cli_mapping.items():
            val = getattr(args, arg_key, None)
            if val is not None:
                values[cfg_key] = val

    # --- Build config -----------------------------------------------------
    if values["cache_root"] is None:
        raise ValueError(
            "cache_root is required.\n"
            "  Provide it via --cache-root, MNA_CACHE_ROOT env var, or config.yaml."
        )
    if values["eval_file"] is None:
        raise ValueError(
            "eval_file is required.\n"
            "  Provide it via --eval-file, MNA_EVAL_FILE env var, or config.yaml."
        )

    return Config(**values)
