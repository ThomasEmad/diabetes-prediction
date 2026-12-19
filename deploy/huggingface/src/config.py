"""Shared configuration: paths, palette and small helpers.

Keeping this in one place lets the Streamlit app, the CLI pipeline and the
report generator share the same look and the same file layout.
"""
from __future__ import annotations

import tempfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"


def _writable(path: Path) -> Path:
    """Return ``path`` if it can be written to, else a temp directory.

    Hosted deployments (Streamlit Community Cloud, Hugging Face Spaces) mount
    the repository read-only, so anything that writes - the generated PDF
    report, the saved model - falls back to a temp directory instead of
    crashing the whole app at import time.
    """
    try:
        path.mkdir(parents=True, exist_ok=True)
        probe = path / ".write_probe"
        probe.write_text("ok", encoding="utf-8")
        probe.unlink()
        return path
    except OSError:
        fallback = Path(tempfile.gettempdir()) / "ckd-project" / path.name
        fallback.mkdir(parents=True, exist_ok=True)
        return fallback


REPORT_DIR = _writable(PROJECT_ROOT / "reports")
FIG_DIR = _writable(REPORT_DIR / "figures")
MODEL_DIR = _writable(PROJECT_ROOT / "models")
# The model that ships with the project is always read from the repository,
# even when the deployment mounts it read-only.
SHIPPED_MODEL = PROJECT_ROOT / "models" / "readmission_model.joblib"

# The hosted demo runs on a small free instance (0.1 CPU, 512 MB). Reading and re-profiling the full
# 101,766-row file there takes 30-90 seconds per click and the session can drop, so the deployment sets
# DEMO_SAMPLE_ROWS to run on a stated sample instead. Empty means no sampling: the local app, the notebook,
# the report and the slides all use the full file.
import os
# Render sets RENDER=true on its own instances, so the hosted demo samples by default without any dashboard
# configuration; DEMO_SAMPLE_ROWS overrides it either way (0 turns sampling off).
_DEFAULT_SAMPLE = 25000 if os.environ.get("RENDER") else 0
DEMO_SAMPLE_ROWS = int(os.environ.get("DEMO_SAMPLE_ROWS") or _DEFAULT_SAMPLE)

# Palette (Ink / Sand / Teal), used by every chart so the whole project reads as one piece.
PALETTE = {
    "ink": "#251f21",
    "ink2": "#585254",
    "ink4": "#c0bebf",
    "sand": "#f4efec",
    "hairline": "#eae9ea",
    "teal": "#73a89a",
    "teal_dark": "#4f8a7c",
    "red": "#ed313e",
    "amber": "#d9a441",
    "blue": "#5b7fa6",
}

CHART_COLORS = [PALETTE["teal"], PALETTE["blue"], PALETTE["amber"], PALETTE["red"], "#8a6fa8", "#7c8b6f"]

RANDOM_STATE = 42
