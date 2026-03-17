"""CLI demo: rank a gallery of images by similarity to a text query.

Usage:
    python demo.py --gallery ./images --query "a woman in a blue dress"
    python demo.py --gallery ./images --query "a red car" --top-k 5 --device cuda
    python demo.py --gallery ./images --query "people hiking" --rebuild-cache
    python demo.py --gallery ./images --query "sunset" --top-k 20 --output results.tsv
"""

import argparse
import sys
import torch
import clip

from models.model import load_model
from gallery import build_gallery
from retrieval import retrieve


def parse_args():
    parser = argparse.ArgumentParser(description='Text-to-image retrieval using CFine architecture')
    parser.add_argument('--gallery', required=True, help='Path to directory of gallery images')
    parser.add_argument('--query', required=True, help='Text query string')
    parser.add_argument('--top-k', type=int, default=None, help='Show only top-k results (default: all)')
    parser.add_argument('--device', default=None, help='Torch device (default: cuda if available, else cpu)')
    parser.add_argument('--rebuild-cache', action='store_true', help='Force re-embedding even if cache exists')
    parser.add_argument('--output', default=None, help='Write results to this file (TSV: rank, path, score)')
    return parser.parse_args()


def main():
    args = parse_args()

    device = args.device or ('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    print("Loading model...")
    model = load_model(device=device)
    model = model.to(device)

    _, clip_preprocess = clip.load("ViT-B/16", device=device)

    gallery = build_gallery(
        image_dir=args.gallery,
        model=model,
        clip_preprocess=clip_preprocess,
        device=device,
        rebuild=args.rebuild_cache,
    )

    print(f'\nRanking {gallery.size} images for query: "{args.query}"\n')
    results = retrieve(
        query_str=args.query,
        model=model,
        gallery=gallery,
        device=device,
        top_k=args.top_k,
    )

    for rank, (path, score) in enumerate(results, start=1):
        print(f"Rank {rank:<4} (score: {score:.4f})  {path}")

    if args.output:
        with open(args.output, 'w') as f:
            f.write("rank\tpath\tscore\n")
            for rank, (path, score) in enumerate(results, start=1):
                f.write(f"{rank}\t{path}\t{score:.6f}\n")
        print(f"\nResults written to {args.output}")


if __name__ == '__main__':
    main()
