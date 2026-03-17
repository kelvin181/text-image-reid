"""Download CUHK-PEDES from HuggingFace and save images + metadata to disk.

Source: MaulikMadhavi/CUHK-PEDES-processed (pre-processed)
Dataset viewer: https://huggingface.co/datasets/MaulikMadhavi/CUHK-PEDES-processed/viewer
Structure: one row per unique image; 'text' is a list of captions; 'filename'
           is the original filename which encodes person identity.

Filename conventions observed in the dataset:
  0363004.png  ->  person_id = "0363"  (4-digit prefix)
  p8130_s10935.jpg  ->  person_id = "p8130"  (part before "_s")

Output metadata.jsonl schema (one line per caption-image pair):
  {"idx": int, "filename": str, "caption": str, "person_id": str}
"""

from __future__ import annotations

import argparse
import json
import os
import re

from datasets import load_dataset
from tqdm import tqdm


def _person_id(filename: str) -> str:
    """Extract person identity from original CUHK-PEDES filename."""
    stem = os.path.splitext(filename)[0]
    # Format: p<id>_s<sample>  e.g. p8130_s10935
    m = re.match(r"(p\d+)_s\d+", stem)
    if m:
        return m.group(1)
    # Format: <4-digit person><3-digit index>  e.g. 0363004
    m = re.match(r"(\d{4})\d+", stem)
    if m:
        return m.group(1)
    return stem  # fallback: use full stem


def main():
    parser = argparse.ArgumentParser(description="Download CUHK-PEDES dataset to disk.")
    parser.add_argument("--output-dir", default="./data", help="Directory to save images and metadata")
    parser.add_argument("--split", default="train", help="Dataset split (only 'train' is available)")
    args = parser.parse_args()

    output_dir = args.output_dir
    images_dir = os.path.join(output_dir, "images")
    os.makedirs(images_dir, exist_ok=True)

    print(f"Loading dataset MaulikMadhavi/CUHK-PEDES-processed (split={args.split})...")
    ds = load_dataset("MaulikMadhavi/CUHK-PEDES-processed", split=args.split)
    print(f"Dataset loaded: {len(ds)} rows (one per unique image)")

    metadata_path = os.path.join(output_dir, "metadata.jsonl")
    idx = 0
    with open(metadata_path, "w") as f:
        for row in tqdm(ds, desc="Saving images"):
            filename = row["filename"]
            person_id = _person_id(filename)

            img_path = os.path.join(images_dir, filename)
            if not os.path.exists(img_path):
                row["image"].convert("RGB").save(img_path)

            for caption in row["text"]:
                json.dump({
                    "idx": idx,
                    "filename": filename,
                    "caption": caption,
                    "person_id": person_id,
                }, f)
                f.write("\n")
                idx += 1

    print(f"\nDone. {len(ds)} images, {idx} caption rows -> {images_dir}")
    print(f"Metadata written to {metadata_path}")


if __name__ == "__main__":
    main()
