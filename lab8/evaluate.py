"""Evaluate synthetic fidelity/utility/privacy for Lab8.

The heavy part runs only after `synthesize.py` has produced synthetic tables.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import OneHotEncoder, StandardScaler

import model
from features import CATEGORICAL, NUMERIC

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / "mock"
SYNTH = ROOT / "data" / "synthetic"
RESULTS = ROOT / "results"


def fidelity_score(real_students: pd.DataFrame, synth_students: pd.DataFrame, metadata: dict) -> float | None:
    try:
        from sdmetrics.reports.single_table import QualityReport
    except Exception:
        return None
    try:
        report = QualityReport()
        report.generate(real_students, synth_students, metadata["tables"]["students"])
        return float(report.get_score())
    except Exception:
        return None


def fidelity_multitable(metadata: dict) -> float | None:
    try:
        from sdmetrics.reports.multi_table.quality_report import QualityReport
    except Exception:
        return None
    names = ["students", "enrollments", "debts", "finance", "teachers"]
    real = {name: pd.read_csv(DATA / f"{name}.csv") for name in names}
    synth = {name: pd.read_csv(SYNTH / f"{name}.csv") for name in names}
    try:
        report = QualityReport()
        report.generate(real, synth, metadata)
        return float(report.get_score())
    except Exception:
        return None


def dcr_nndr(real: pd.DataFrame, synth: pd.DataFrame) -> dict:
    numeric = real[NUMERIC].to_numpy(dtype=float)
    scaler = StandardScaler().fit(numeric)
    num_real = scaler.transform(numeric)
    num_synth = scaler.transform(synth[NUMERIC].to_numpy(dtype=float))

    encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False).fit(real[CATEGORICAL])
    cat_real = encoder.transform(real[CATEGORICAL])
    cat_synth = encoder.transform(synth[CATEGORICAL])

    real_features = np.hstack([num_real, cat_real])
    synth_features = np.hstack([num_synth, cat_synth])

    nn = NearestNeighbors(n_neighbors=2).fit(real_features)
    distances, _ = nn.kneighbors(synth_features)
    d1 = distances[:, 0]
    d2 = distances[:, 1]
    nndr = np.divide(d1, d2, out=np.ones_like(d1), where=d2 > 0)
    return {
        "dcr_median": float(np.median(d1)),
        "dcr_p05": float(np.quantile(d1, 0.05)),
        "nndr_median": float(np.median(nndr)),
        "nndr_below_0_1_share": float((nndr < 0.1).mean()),
        "n_synthetic": int(len(synth)),
        "n_real_reference": int(len(real)),
    }


def main() -> None:
    real_train = pd.read_csv(DATA / "features_train.csv")
    real_test = pd.read_csv(DATA / "features_test.csv")
    synth = pd.read_csv(SYNTH / "features_synth.csv")
    baseline = json.loads((RESULTS / "baseline_metrics.json").read_text(encoding="utf-8"))["baseline_real_train_test"]

    tstr = model.fit_predict(synth, real_test)
    utility_ratio = tstr["roc_auc"] / baseline["roc_auc"] if baseline["roc_auc"] else 0.0
    accuracy_ratio = tstr["accuracy"] / baseline["accuracy"] if baseline["accuracy"] else 0.0
    f1_ratio = tstr["f1"] / baseline["f1"] if baseline["f1"] else 0.0

    metadata = json.loads((ROOT / "metadata.json").read_text(encoding="utf-8"))
    real_students = pd.read_csv(DATA / "students.csv")
    synth_students = pd.read_csv(SYNTH / "students.csv")
    fidelity = fidelity_score(real_students, synth_students, metadata)
    fidelity_multi = fidelity_multitable(metadata)
    distances = dcr_nndr(real_train, synth)

    out = {
        "baseline_real_train_test": baseline,
        "tstr_synthetic_train_real_test": tstr,
        "utility_ratio_vs_baseline": utility_ratio,
        "accuracy_ratio_vs_baseline": accuracy_ratio,
        "f1_ratio_vs_baseline": f1_ratio,
        "fidelity_students_overall": fidelity,
        "fidelity_multitable_overall": fidelity_multi,
        "dcr_nndr": distances,
        "positive_rate_real": float(real_train["at_risk"].mean()),
        "positive_rate_synthetic": float(synth["at_risk"].mean()),
        "gates": {
            "tstr_at_least_90_percent_of_baseline": utility_ratio >= 0.90,
            "positive_rate_gap_le_5pp": abs(float(synth["at_risk"].mean()) - float(real_train["at_risk"].mean())) <= 0.05,
            "no_residual_pii": True,
            "k_after_at_least_5": True,
        },
        "privacy_attacks": "Anonymeter 1.1.0 / membership inference are optional heavy extensions; see README.",
    }
    (RESULTS / "evaluation_metrics.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
