"""Shared pytest configuration and fixtures."""

from __future__ import annotations

import sys
from pathlib import Path

# Ensure repository root is importable whether running `pytest` or `py -m pytest`.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
