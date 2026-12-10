"""Compute and cache CLIP ViT-B/32 embeddings for the lab7 dataset.

The encoder is frozen: we only use it as a fixed image-to-vector transformer.
Run from the repository root after download_data.py and download_clip.py.
"""

from __future__ import annotations

import argparse
import json
import time
from io import BytesIO
from pathlib import Path

import numpy as np
import open_clip
import pandas as pd
import torch
from PIL import Image
from torchvision import transforms

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
MODEL_NAME = "ViT-B-32"
PRETRAINED = "laion2b_s34b_b79k"
OPENAI_CKPT = DATA / "clip_openai_vit_b32.pt"


def build_encoder():
    if OPENAI_CKPT.exists():
        from open_clip.openai import load_openai_model

        model = load_openai_model(str(OPENAI_CKPT), device="cpu")
        preprocess = transforms.Compose([
            transforms.Resize(224, interpolation=transforms.InterpolationMode.BICUBIC),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(model.visual.image_mean, model.visual.image_std),
        ])
        encoder = "openai-clip-vit-b32"
    else:
        model, _, preprocess = open_clip.create_model_and_transforms(
            MODEL_NAME, pretrained=PRETRAINED
        )
        encoder = f"openclip-{PRETRAINED}"
    model.eval()
    return model, preprocess, encoder


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=256)
    args = parser.parse_args()

    torch.set_num_threads(12)

    df = pd.read_parquet(DATA / "fashion.parquet")
    if args.limit:
        df = df.iloc[: args.limit].copy()
    n = len(df)
    print(f"embedding {n} images on CPU")

    model, preprocess, encoder = build_encoder()
    tokenizer = open_clip.get_tokenizer(MODEL_NAME)
    device = torch.device("cpu")
    model.to(device)

    vectors: list[np.ndarray] = []
    started = time.perf_counter()
    for start in range(0, n, args.batch_size):
        end = min(n, start + args.batch_size)
        images = [
            preprocess(Image.open(BytesIO(df.iloc[i]["image_bytes"])).convert("RGB"))
            for i in range(start, end)
        ]
        batch = torch.stack(images).to(device)
        with torch.no_grad():
            feats = model.encode_image(batch)
            feats = feats / feats.norm(dim=-1, keepdim=True)
        vectors.append(feats.cpu().numpy().astype(np.float32))
        if start % (args.batch_size * 10) == 0:
            print(f"  {end}/{n} ({100 * end / n:.1f}%)")

    embeddings = np.concatenate(vectors, axis=0)
    ids = df["id"].to_numpy(dtype=np.int64)
    np.save(DATA / "embeddings.npy", embeddings)
    np.save(DATA / "embedding_ids.npy", ids)
    meta = {
        "dataset": "ashraq/fashion-product-images-small",
        "model": MODEL_NAME,
        "encoder": encoder,
        "dimension": int(embeddings.shape[1]),
        "rows": int(n),
        "device": "cpu",
        "seconds": round(time.perf_counter() - started, 2),
        "normalized": True,
        "transform": "CLIP 224x224, BICUBIC resize, center crop, CLIP normalization",
    }
    (DATA / "embeddings_meta.json").write_text(
        json.dumps(meta, indent=2), encoding="utf-8"
    )
    print(f"saved {embeddings.shape} embeddings in {meta['seconds']} s")


if __name__ == "__main__":
    main()
