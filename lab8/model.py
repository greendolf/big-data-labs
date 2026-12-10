"""Baseline model and reusable TSTR helper for Lab8."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / "mock"
RESULTS = ROOT / "results"
RESULTS.mkdir(parents=True, exist_ok=True)

NUMERIC = [
    "birth_year", "enroll_year", "age_at_enroll", "n_enrollments",
    "n_attempts", "failed_attempts", "avg_grade", "max_semester",
    "n_debts", "has_debt", "academic_debts", "financial_debts", "paid",
]
CATEGORICAL = ["region", "program", "scholarship", "debt_range"]
FEATURES = NUMERIC + CATEGORICAL


def make_pipeline() -> Pipeline:
    pre = ColumnTransformer([
        ("num", StandardScaler(), NUMERIC),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL),
    ])
    clf = HistGradientBoostingClassifier(
        max_iter=200,
        learning_rate=0.05,
        max_leaf_nodes=31,
        class_weight="balanced",
        random_state=42,
    )
    return Pipeline([("pre", pre), ("clf", clf)])


def fit_predict(train: pd.DataFrame, test: pd.DataFrame) -> dict:
    pipe = make_pipeline()
    pipe.fit(train[FEATURES], train["at_risk"])
    pred = pipe.predict(test[FEATURES])
    proba = pipe.predict_proba(test[FEATURES])[:, 1]
    return {
        "roc_auc": float(roc_auc_score(test["at_risk"], proba)),
        "accuracy": float(accuracy_score(test["at_risk"], pred)),
        "f1": float(f1_score(test["at_risk"], pred)),
        "n_train": len(train),
        "n_test": len(test),
        "positive_rate_train": float(train["at_risk"].mean()),
        "positive_rate_test": float(test["at_risk"].mean()),
    }


def main() -> None:
    df = pd.read_csv(DATA / "features_real.csv")
    train, test = train_test_split(df, test_size=0.2, random_state=42, stratify=df["at_risk"])
    train.to_csv(DATA / "features_train.csv", index=False)
    test.to_csv(DATA / "features_test.csv", index=False)
    metrics = fit_predict(train, test)
    out = {"baseline_real_train_test": metrics}
    (RESULTS / "baseline_metrics.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
