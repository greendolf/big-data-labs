"""Download the CLIP ViT-B/32 checkpoint used by this lab.

The assignment recommends open_clip's laion2b_s34b_b79k. On this machine the
Hugging Face file CDN was blocked (Xet/TLS reset), while OpenAI's public CLIP
checkpoint was reachable. The notebook loads this local checkpoint if present
and otherwise falls back to open_clip's laion2b checkpoint.
"""

from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "data" / "clip_openai_vit_b32.pt"
URL = (
    "https://openaipublic.azureedge.net/clip/models/"
    "40d365715913c9da98579312b702a82c18be219cc2a73407c4526f58eba950af/"
    "ViT-B-32.pt"
)


def main() -> None:
    OUT.parent.mkdir(parents=True, exist_ok=True)
    if OUT.exists() and OUT.stat().st_size > 300_000_000:
        print(f"already present: {OUT} ({OUT.stat().st_size} bytes)")
        return
    with requests.get(URL, stream=True, timeout=120) as response:
        response.raise_for_status()
        tmp = OUT.with_suffix(".part")
        with tmp.open("wb") as fh:
            for chunk in response.iter_content(chunk_size=1024 * 1024):
                fh.write(chunk)
        tmp.replace(OUT)
    print(f"saved {OUT} ({OUT.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
