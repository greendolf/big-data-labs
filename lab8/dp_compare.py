"""Optional DP-SGD comparison with Opacus for Lab8.

This is a heavy extension and is not run by the light setup. It trains a small
MLP on real mock student features and reports the privacy budget and utility.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from features import CATEGORICAL, NUMERIC

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / "mock"
RESULTS = ROOT / "results"


def make_transform(train_df: pd.DataFrame):
    scaler = StandardScaler().fit(train_df[NUMERIC])
    encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False).fit(train_df[CATEGORICAL])

    def transform(df: pd.DataFrame):
        X = np.hstack([scaler.transform(df[NUMERIC]), encoder.transform(df[CATEGORICAL])])
        return torch.tensor(X, dtype=torch.float32), torch.tensor(df["at_risk"].to_numpy(), dtype=torch.float32)

    return transform


def train(eps: float, train_df: pd.DataFrame, test_df: pd.DataFrame) -> dict:
    try:
        from opacus import PrivacyEngine
    except ImportError as exc:
        raise SystemExit("Install opacus==1.6.0 and torch==2.14.0 for the DP comparison.") from exc

    transform = make_transform(train_df)
    X_train, y_train = transform(train_df)
    X_test, y_test = transform(test_df)
    loader = DataLoader(TensorDataset(X_train, y_train), batch_size=128, shuffle=True)

    model = nn.Sequential(
        nn.Linear(X_train.shape[1], 32),
        nn.ReLU(),
        nn.Linear(32, 1),
    )
    optimizer = torch.optim.SGD(model.parameters(), lr=0.05)
    engine = PrivacyEngine()
    model, optimizer, loader = engine.make_private_with_epsilon(
        module=model,
        optimizer=optimizer,
        data_loader=loader,
        epochs=10,
        target_epsilon=eps,
        target_delta=1e-5,
        max_grad_norm=1.0,
    )
    loss_fn = nn.BCEWithLogitsLoss()
    for _ in range(10):
        for xb, yb in loader:
            optimizer.zero_grad()
            loss = loss_fn(model(xb).squeeze(-1), yb)
            loss.backward()
            optimizer.step()

    with torch.no_grad():
        proba = torch.sigmoid(model(X_test).squeeze(-1)).numpy()
        pred = (proba >= 0.5).astype(int)
    return {
        "epsilon": eps,
        "delta": 1e-5,
        "accountant": "Opacus RDP",
        "roc_auc": float(roc_auc_score(y_test.numpy(), proba)),
        "accuracy": float(accuracy_score(y_test.numpy(), pred)),
        "final_epsilon": float(engine.get_epsilon(1e-5)),
    }


def main() -> None:
    train_df = pd.read_csv(DATA / "features_train.csv")
    test_df = pd.read_csv(DATA / "features_test.csv")
    out = []
    for eps in [1.0, 5.0]:
        out.append(train(eps, train_df, test_df))
    payload = {
        "comparison": out,
        "note": "DP model is trained on real mock data; compare its utility to the synthetic-data TSTR result.",
    }
    (RESULTS / "dp_comparison.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(payload, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
