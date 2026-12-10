"""Train a multi-table SDV generator and sample a synthetic Lab8 dataset.

This step is intentionally optional/heavy. It is not run by the light setup.
SDV 1.38.3 is BSL 1.1 (not an OSI license), as noted in the assignment.

The original tables are split by student pseudonym: 80% train, 20% control.
The control tables are held out from generator training and are used by the
privacy audit (Anonymeter / membership inference).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / "mock"
SYNTH = ROOT / "data" / "synthetic"
CONTROL = ROOT / "data" / "control"
RESULTS = ROOT / "results"
SYNTH.mkdir(parents=True, exist_ok=True)
CONTROL.mkdir(parents=True, exist_ok=True)
RESULTS.mkdir(parents=True, exist_ok=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scale", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--control-fraction", type=float, default=0.2)
    args = parser.parse_args()

    try:
        from sdv.metadata import Metadata
        from sdv.multi_table import HMASynthesizer
    except ImportError as exc:
        raise SystemExit("Install sdv==1.38.3 to run the heavy synthesis step.") from exc

    metadata = Metadata.load_from_json(ROOT / "metadata.json")
    tables = {
        name: pd.read_csv(DATA / f"{name}.csv")
        for name in ["students", "enrollments", "debts", "finance", "teachers"]
    }

    # Split by student pseudonym so that no child rows from control students
    # leak into generator training.
    students = tables["students"]
    control = students.sample(frac=args.control_fraction, random_state=args.seed)
    control_ids = set(control["pseudonym"])
    train_ids = set(students["pseudonym"]) - control_ids

    train_tables = {
        "students": students[students["pseudonym"].isin(train_ids)],
        "enrollments": tables["enrollments"][tables["enrollments"]["pseudonym"].isin(train_ids)],
        "debts": tables["debts"][tables["debts"]["pseudonym"].isin(train_ids)],
        "finance": tables["finance"][tables["finance"]["pseudonym"].isin(train_ids)],
        "teachers": tables["teachers"].sample(frac=1 - args.control_fraction, random_state=args.seed),
    }
    control_tables = {
        "students": control,
        "enrollments": tables["enrollments"][tables["enrollments"]["pseudonym"].isin(control_ids)],
        "debts": tables["debts"][tables["debts"]["pseudonym"].isin(control_ids)],
        "finance": tables["finance"][tables["finance"]["pseudonym"].isin(control_ids)],
        "teachers": tables["teachers"].drop(train_tables["teachers"].index),
    }

    for name, df in control_tables.items():
        df.to_csv(CONTROL / f"{name}.csv", index=False)

    synth = HMASynthesizer(metadata)
    synth.fit(train_tables)
    sampled = synth.sample(scale=args.scale)

    for name, df in sampled.items():
        df.to_csv(SYNTH / f"{name}.csv", index=False)

    # Rebuild the same student-level features from synthetic tables.
    import features
    features_df = features.build_features(SYNTH)
    features_df.to_csv(SYNTH / "features_synth.csv", index=False)

    control_features = features.build_features(CONTROL)
    control_features.to_csv(CONTROL / "features_control.csv", index=False)

    meta = {
        "generator": "SDV HMASynthesizer 1.38.3",
        "license": "BSL 1.1 (not OSI)",
        "scale": args.scale,
        "seed": args.seed,
        "control_fraction": args.control_fraction,
        "train_students": len(train_tables["students"]),
        "control_students": len(control_tables["students"]),
        "synthetic_tables": {k: len(v) for k, v in sampled.items()},
        "synthetic_features": len(features_df),
        "control_features": len(control_features),
        "positive_rate_synthetic": float(features_df["at_risk"].mean()),
    }
    (RESULTS / "synthesis_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(meta, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
