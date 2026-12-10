"""Conventions for mutable runtime artifacts outside the source package."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class RuntimePaths:
    """Resolved artifact locations for one engine and run."""

    run_dir: Path
    log_file: Path


#! need to remove this
