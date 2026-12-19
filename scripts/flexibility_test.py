#!/usr/bin/env python3
"""Requirement 6.3: test the application's general pipeline on a NEW dataset.

The Titanic file plays no part in development; the point is to show that the
general pages (quality, cleaning, EDA, preprocessing, models) run on a schema
they have never seen. Writes reports/flexibility_test.txt.
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import cleaning, eda, io_utils, modeling, preprocessing, quality
from src.config import DATA_DIR, REPORT_DIR


def run(path: Path, target: str, name: str) -> list:
    lines = [f"Dataset: {name}", "=" * 60]
    df, log = io_utils.load_dataset(path)
    lines.append(f"Loaded: {df.shape[0]} rows x {df.shape[1]} columns")
    lines += [f"  loader: {l}" for l in log]

    q = quality.quality_report(df)
    lines.append(f"Quality score: {q['scores']['overall']}%  (completeness {q['scores']['completeness']}%, "
                 f"uniqueness {q['scores']['uniqueness']}%)")
    for issue in q["issues"]:
        lines.append(f"  [{issue['severity']}] {issue['issue']}: {issue['detail']}")

    roles = io_utils.column_roles(df)
    lines.append(f"Roles: {len(roles['numeric'])} numeric, {len(roles['categorical'])} categorical, "
                 f"{len(roles['text'])} text")

    # clean generically
    df2, l = cleaning.drop_duplicates(df)
    plan = {row["column"]: row["suggested"] for _, row in cleaning.missing_table(df2).iterrows() if row["missing"] > 0}
    df2, l2 = cleaning.impute(df2, plan)
    lines.append(f"Cleaning: {len(l) + len(l2)} steps, missing cells now {int(df2.isna().sum().sum())}")

    # EDA on the new schema
    assoc = eda.target_association(df2, target)
    if not assoc.empty:
        lines.append("Top associations with the target:")
        for _, r in assoc.head(3).iterrows():
            lines.append(f"  {r['feature']} ({r['type']}, {r['test']}) = {r['statistic']}")

    # models on the new schema
    feats = [c for c in df2.columns if c != target]
    Xtr, Xte, ytr, yte = preprocessing.split_data(df2, target, feats, 0.2, True)
    ytr_e, le = preprocessing.encode_target(ytr)
    yte_e, _ = preprocessing.encode_target(yte)
    num = [c for c in feats if c in roles["numeric"]]
    cat = [c for c in feats if c in roles["categorical"] and c not in num]
    if not num and not cat:
        lines.append("No usable features detected - the general pipeline still ran without errors.")
        return lines
    fac = lambda: preprocessing.build_preprocessor(num, cat, "standard", "onehot", "median", "most_frequent")
    zoo = {"Logistic Regression": modeling.classification_zoo()["Logistic Regression"],
           "Random Forest": modeling.classification_zoo()["Random Forest"]}
    res, _ = modeling.train_many(zoo, fac, Xtr, ytr_e, Xte, yte_e, "classification", cv=3)
    lines.append("Models trained on the new schema without any code change:")
    for _, r in res.iterrows():
        lines.append(f"  {r['model']}: accuracy {r['accuracy']}, F1 {r['f1']}, CV F1 {r['cv_f1_mean']}")
    return lines


def main():
    out = []
    ckd = run(DATA_DIR / "uci_ckd.csv", "class", "CKD (development dataset, for comparison)")
    titanic = run(DATA_DIR / "titanic.csv", "Survived", "Titanic (new dataset, never used in development)")
    text = "\n".join(ckd) + "\n\n" + "\n".join(titanic) + "\n"
    (REPORT_DIR / "flexibility_test.txt").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
