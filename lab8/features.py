"""Build the student-level feature table from the five mock BI tables."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / "mock"
RESULTS = ROOT / "results"
RESULTS.mkdir(parents=True, exist_ok=True)

GRADE_SCORE = {
    "не сдано": 0,
    "удовлетворительно": 3,
    "хорошо": 4,
    "отлично": 5,
    "зачёт": 5,
}

CATEGORICAL = ["region", "program", "scholarship", "debt_range"]
NUMERIC = [
    "birth_year",
    "enroll_year",
    "age_at_enroll",
    "n_enrollments",
    "n_attempts",
    "failed_attempts",
    "avg_grade",
    "max_semester",
    "n_debts",
    "has_debt",
    "academic_debts",
    "financial_debts",
    "paid",
]


def build_features(data_dir: Path = DATA) -> pd.DataFrame:
    students = pd.read_csv(data_dir / "students.csv")
    enrollments = pd.read_csv(data_dir / "enrollments.csv")
    debts = pd.read_csv(data_dir / "debts.csv")
    finance = pd.read_csv(data_dir / "finance.csv")

    enrollments["grade_score"] = enrollments["grade"].map(GRADE_SCORE).fillna(0)
    enrollments["failed"] = (enrollments["grade"] == "не сдано").astype(int)
    enroll_agg = enrollments.groupby("pseudonym").agg(
        n_enrollments=("course_id", "size"),
        n_attempts=("attempt", "sum"),
        failed_attempts=("failed", "sum"),
        avg_grade=("grade_score", "mean"),
        max_semester=("semester", "max"),
    ).reset_index()

    debts["academic"] = (debts["debt_type"] == "академический").astype(int)
    debts["financial"] = (debts["debt_type"] == "финансовый").astype(int)
    debts["both"] = (debts["debt_type"] == "оба").astype(int)
    debts["academic_or_both"] = debts["academic"] + debts["both"]
    debts["financial_or_both"] = debts["financial"] + debts["both"]
    debt_agg = debts.groupby("pseudonym").agg(
        n_debts=("course_id", "size"),
        academic_debts=("academic_or_both", "sum"),
        financial_debts=("financial_or_both", "sum"),
    ).reset_index()

    df = students.merge(enroll_agg, on="pseudonym", how="left")
    df = df.merge(debt_agg, on="pseudonym", how="left")
    df = df.merge(finance, on="pseudonym", how="left")

    df["n_enrollments"] = df["n_enrollments"].fillna(0)
    df["n_attempts"] = df["n_attempts"].fillna(0)
    df["failed_attempts"] = df["failed_attempts"].fillna(0)
    df["avg_grade"] = df["avg_grade"].fillna(0)
    df["max_semester"] = df["max_semester"].fillna(0)
    df["n_debts"] = df["n_debts"].fillna(0)
    df["academic_debts"] = df["academic_debts"].fillna(0)
    df["financial_debts"] = df["financial_debts"].fillna(0)
    df["paid"] = df["paid"].astype(int)
    df["has_debt"] = (df["n_debts"] > 0).astype(int)
    df["age_at_enroll"] = df["enroll_year"] - df["birth_year"]
    df["at_risk"] = (df["status"] == "в зоне риска").astype(int)

    cols = ["pseudonym", "at_risk"] + NUMERIC + CATEGORICAL
    return df[cols]


def main() -> None:
    df = build_features()
    df.to_csv(DATA / "features_real.csv", index=False)
    meta = {
        "rows": len(df),
        "target": "at_risk (status == 'в зоне риска')",
        "positive_rate": float(df["at_risk"].mean()),
        "numeric": NUMERIC,
        "categorical": CATEGORICAL,
    }
    (RESULTS / "features_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(meta, ensure_ascii=False, indent=2))
    print(df.head().to_string())


if __name__ == "__main__":
    main()
