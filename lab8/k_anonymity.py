"""k-anonymity before/after simple generalization for Lab8."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

try:
    from pycanon import anonymity
except ImportError:
    anonymity = None

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / "mock"
RESULTS = ROOT / "results"
RESULTS.mkdir(parents=True, exist_ok=True)

QI_RAW = ["birth_year", "region", "program", "enroll_year"]
QI_GEN = ["birth_year_bin", "region_group", "program", "enroll_year"]


def rare_combos(df: pd.DataFrame, qi: list[str]) -> dict:
    counts = df.groupby(qi, dropna=False).size()
    return {
        "k_min": int(counts.min()),
        "combos_le_2": int((counts <= 2).sum()),
        "singletons": int((counts == 1).sum()),
        "n_combos": int(len(counts)),
    }


def k_value(df: pd.DataFrame, qi: list[str]) -> int:
    if anonymity is not None:
        return int(anonymity.k_anonymity(df, qi))
    return rare_combos(df, qi)["k_min"]


def main() -> None:
    df = pd.read_csv(DATA / "students.csv")
    raw = rare_combos(df, QI_RAW)
    k_raw = k_value(df, QI_RAW)

    gen = df.copy()
    gen["birth_year_bin"] = (gen["birth_year"] // 5) * 5
    gen["region_group"] = "RU"
    after = rare_combos(gen, QI_GEN)
    k_after = k_value(gen, QI_GEN)

    # Information-loss curve: wider birth bins lower the number of distinct
    # quasi-identifier combinations while raising k.
    curve = []
    for width in [1, 2, 3, 5, 10]:
        variant = df.copy()
        variant["birth_year_bin"] = (variant["birth_year"] // width) * width
        variant["region_group"] = "RU"
        stats = rare_combos(variant, QI_GEN)
        curve.append({
            "birth_bin_width": width,
            "k": k_value(variant, QI_GEN),
            "n_combos": stats["n_combos"],
            "information_loss": 1 - stats["n_combos"] / raw["n_combos"],
        })

    out = {
        "qi_raw": QI_RAW,
        "qi_generalized": QI_GEN,
        "raw": {**raw, "k_pycanon": int(k_raw)},
        "after": {**after, "k_pycanon": int(k_after)},
        "information_loss": 1 - after["n_combos"] / raw["n_combos"],
        "curve": curve,
    }
    (RESULTS / "k_anonymity.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")

    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot([p["k"] for p in curve], [p["information_loss"] for p in curve], marker="o")
    ax.set_xlabel("k after generalization")
    ax.set_ylabel("information loss (share of QI combinations removed)")
    ax.set_title("Lab8: k-anonymity vs information loss")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(RESULTS / "k_anonymity.png", dpi=150)
    plt.close(fig)

    print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
