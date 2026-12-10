"""Prepare lab7 variant-0 data locally and cache a 20% stratified subset.

Dataset: ashraq/fashion-product-images-small
Source: https://huggingface.co/datasets/ashraq/fashion-product-images-small
License: the dataset card does not state a license; the README records this.

The Hugging Face file CDN was blocked on this machine, so the full Parquet
shards are fetched from the public Gitee mirror of the same dataset. The
script concatenates the shards, decodes image bytes, and keeps a stratified
20% subset (teacher explicitly allowed downloading part of the dataset).

Data stays in lab7/data/ and is ignored by Git.
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import requests

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
GITE = DATA / "gitee"
DATA.mkdir(parents=True, exist_ok=True)
GITE.mkdir(parents=True, exist_ok=True)
OUT = DATA / "fashion.parquet"
META_OUT = DATA / "metadata_all.parquet"

GITE_BASE = "https://gitee.com/hf-datasets/fashion-product-images-small/raw/main/data/"
FILES = [
    "train-00000-of-00002-6cff4c59f91661c3.parquet",
    "train-00001-of-00002-bb459e5ac5f01e71.parquet",
]
COLUMNS = [
    "id",
    "gender",
    "masterCategory",
    "subCategory",
    "articleType",
    "baseColour",
    "season",
    "year",
    "usage",
    "productDisplayName",
]
SEED = 42
TOTAL_ROWS = 44072


def download_one(name: str) -> Path:
    path = GITE / name
    if path.exists() and path.stat().st_size > 100_000_000:
        print(f"already present: {path.name} ({path.stat().st_size} bytes)")
        return path

    url = GITE_BASE + name
    curl = shutil.which("curl")
    if curl:
        subprocess.run(
            [curl, "-L", "--retry", "3", "--connect-timeout", "30",
             "--max-time", "900", "-o", str(path), url],
            check=True,
        )
    else:
        with requests.get(url, stream=True, timeout=120) as response:
            response.raise_for_status()
            tmp = path.with_suffix(".part")
            with tmp.open("wb") as fh:
                for chunk in response.iter_content(chunk_size=1024 * 1024):
                    fh.write(chunk)
            tmp.replace(path)
    print(f"saved {path.name} ({path.stat().st_size} bytes)")
    return path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--fraction", type=float, default=0.2,
                        help="stratified fraction of full rows (default 0.2)")
    parser.add_argument("--full", action="store_true")
    args = parser.parse_args()

    shards = [download_one(name) for name in FILES]
    tables = [pq.read_table(path, columns=COLUMNS + ["image"]) for path in shards]
    table = pa.concat_tables(tables)
    df = table.to_pandas()
    df["image_bytes"] = df["image"].map(lambda value: value["bytes"])
    df = df.drop(columns=["image"])
    df.to_parquet(META_OUT, index=False)
    print(f"full rows: {len(df)} (expected {TOTAL_ROWS})")

    if args.full:
        sampled = df.copy()
    else:
        pieces = []
        for _, group in df.groupby("masterCategory"):
            n = max(1, int(round(len(group) * args.fraction)))
            pieces.append(group.sample(n=n, random_state=SEED))
        sampled = pd.concat(pieces).sort_values("id").reset_index(drop=True)

    sampled = sampled[COLUMNS + ["image_bytes"]]
    sampled.to_parquet(OUT, index=False)
    print(f"saved {len(sampled)} rows to {OUT}")
    print("class counts:")
    print(sampled["masterCategory"].value_counts().to_string())
    print(sampled[COLUMNS].head().to_string())
    print(sampled["image_bytes"].str.len().describe())


if __name__ == "__main__":
    main()
