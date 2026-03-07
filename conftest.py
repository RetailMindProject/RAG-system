"""
Top-level pytest configuration.

This file exists to:
- Register pytest plugins at the repository root (required by newer pytest versions)
- Ensure `src/` is importable in tests without relying on per-test sys.path hacks
"""

import os
import sys

pytest_plugins = ("pytest_asyncio",)

# pytest-asyncio configuration
pytest_asyncio_mode = "auto"

# Ensure repo root and src/ are importable
REPO_ROOT = os.path.dirname(os.path.abspath(__file__))
SRC_DIR = os.path.join(REPO_ROOT, "src")

if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)
if SRC_DIR not in sys.path:
    # Add after repo root so `tests/` at repo root wins over `src/tests` (namespace package).
    sys.path.insert(1, SRC_DIR)

