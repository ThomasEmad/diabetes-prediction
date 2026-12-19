#!/usr/bin/env python3
"""Assemble a self-contained folder ready to push to a Hugging Face Space.

Hugging Face needs a README with YAML front-matter (sdk: streamlit), the app at
app_file, and every file the app imports. This script copies exactly those, so
the Space has no dependency on reports/, scripts/ or the notebook.
"""
from __future__ import annotations

import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "deploy" / "huggingface"

README = """---
title: Hospital Readmission Prediction - Data Mining Project
emoji: 🏥
colorFrom: green
colorTo: gray
sdk: streamlit
sdk_version: 1.65.0
app_file: app.py
pinned: false
license: mit
---

# 30-Day Hospital Readmission prediction

Interactive Streamlit application for the Data Mining final project.

- Loads the UCI Diabetes 130-US hospitals dataset (101,766 visits, 50 columns) by default.
- Eight pages: Dashboard, Data Explorer, Data Cleaning, EDA, Visualization, Preprocessing, Machine Learning, Export.
- Any CSV or Excel file can be uploaded; the general pages adapt to its columns.
- Trained model and every analysis table are included, so the app works with no upload.

Source code: the same folder as this Space (app.py, src/, data/, models/).
"""


def main() -> None:
    if OUT.exists():
        shutil.rmtree(OUT)
    OUT.mkdir(parents=True)
    (OUT / "README.md").write_text(README, encoding="utf-8")
    shutil.copy(ROOT / "app.py", OUT / "app.py")
    shutil.copy(ROOT / "requirements.txt", OUT / "requirements.txt")
    shutil.copytree(ROOT / "src", OUT / "src", ignore=shutil.ignore_patterns("__pycache__"))
    (OUT / "data").mkdir()
    for f in ("diabetic_data.csv.gz", "uci_ckd.csv", "titanic.csv"):
        shutil.copy(ROOT / "data" / f, OUT / "data" / f)
    (OUT / "models").mkdir()
    for model in ("readmission_model.joblib", "best_model.joblib"):
        src = ROOT / "models" / model
        if src.exists():
            shutil.copy(src, OUT / "models" / model)
    (OUT / "reports").mkdir()
    (OUT / "reports" / "screenshots").mkdir(parents=True, exist_ok=True)
    total = sum(p.stat().st_size for p in OUT.rglob("*") if p.is_file())
    print(f"{OUT} ready: {len(list(OUT.rglob('*')))} entries, {total/1e6:.1f} MB")


if __name__ == "__main__":
    main()
