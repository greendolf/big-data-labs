"""Adversarial privacy audit for Lab8.

Uses Anonymeter's singling-out, linkability and inference evaluators against
the synthetic students table, with a control set held out from generator
training. Adds a distance-based membership-inference proxy.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from features import CATEGORICAL, NUMERIC

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / "mock"
CTRL = ROOT / "data" / "control"
SYNTH = ROOT / "data" / "synthetic"
RESULTS = ROOT / "results"
N_ATTACKS = 500


def _risk_dict(risk) -> dict:
    return {"value": float(risk.value), "ci": [float(risk.ci[0]), float(risk.ci[1])]}


def anonymeter_audit() -> dict:
    from anonymeter.evaluators import (
        InferenceEvaluator,
        LinkabilityEvaluator,
        SinglingOutEvaluator,
    )

    real_students = pd.read_csv(DATA / "students.csv")
    control_students = pd.read_csv(CTRL / "students.csv")
    synth_students = pd.read_csv(SYNTH / "students.csv")

    control_ids = set(control_students["pseudonym"])
    train_students = real_students[~real_students["pseudonym"].isin(control_ids)]

    singling = SinglingOutEvaluator(
        ori=train_students,
        syn=synth_students,
        n_attacks=N_ATTACKS,
        n_cols=3,
        control=control_students,
        seed=42,
    )
    singling.evaluate(mode="multivariate")

    linkability = LinkabilityEvaluator(
        ori=train_students,
        syn=synth_students,
        aux_cols=(["region", "program"], ["birth_year", "enroll_year"]),
        n_attacks=N_ATTACKS,
        control=control_students,
    )
    linkability.evaluate(n_jobs=-2)

    inference = InferenceEvaluator(
        ori=train_students,
        syn=synth_students,
        aux_cols=["region", "program", "birth_year", "enroll_year"],
        secret="status",
        n_attacks=N_ATTACKS,
        control=control_students,
    )
    inference.evaluate(n_jobs=-2)

    return {
        "singling_out": {
            "risk": _risk_dict(singling.risk()),
            "baseline": _risk_dict(singling.risk(baseline=True)),
        },
        "linkability": {
            "risk": _risk_dict(linkability.risk()),
            "baseline": _risk_dict(linkability.risk(baseline=True)),
        },
        "inference_status": {
            "risk": _risk_dict(inference.risk()),
            "baseline": _risk_dict(inference.risk(baseline=True)),
        },
        "n_attacks": N_ATTACKS,
    }


def membership_inference() -> dict:
    real = pd.read_csv(DATA / "features_real.csv")
    control = pd.read_csv(CTRL / "features_control.csv")
    synth = pd.read_csv(SYNTH / "features_synth.csv")

    control_ids = set(control["pseudonym"])
    train = real[~real["pseudonym"].isin(control_ids)]
    test = real[real["pseudonym"].isin(control_ids)]

    scaler = StandardScaler().fit(real[NUMERIC])
    encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False).fit(real[CATEGORICAL])

    def transform(df: pd.DataFrame) -> np.ndarray:
        return np.hstack([
            scaler.transform(df[NUMERIC]),
            encoder.transform(df[CATEGORICAL]),
        ])

    synth_x = transform(synth)
    train_x = transform(train)
    test_x = transform(test)

    nn = NearestNeighbors(n_neighbors=1).fit(synth_x)
    train_dist = nn.kneighbors(train_x)[0].ravel()
    test_dist = nn.kneighbors(test_x)[0].ravel()

    threshold = float(np.median(train_dist))
    tpr = float((train_dist <= threshold).mean())
    fpr = float((test_dist <= threshold).mean())
    return {
        "method": "distance-to-nearest-synthetic membership proxy",
        "threshold": threshold,
        "train_member_rate": tpr,
        "control_member_rate": fpr,
        "advantage": tpr - fpr,
        "membership_inference_risk": "higher than control" if tpr > fpr else "not above control",
    }


def main() -> None:
    audit = anonymeter_audit()
    membership = membership_inference()
    payload = {
        "anonymeter": audit,
        "membership_inference": membership,
        "note": "Control records are held out from generator training; risks compare attack vs baseline/control.",
    }
    (RESULTS / "privacy_audit.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(payload, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
