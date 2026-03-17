"""Build gallery, run text queries against CUHK-PEDES, write results to TSV."""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time

import numpy as np
import torch
from tqdm import tqdm

from gallery import build_gallery
from models.model import load_model
from retrieval import retrieve_batch

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_DEFAULT_OUTPUT = os.path.join(_SCRIPT_DIR, "results", "results.tsv")

log = logging.getLogger(__name__)


def _setup_logging(log_file: str, level: str) -> None:
    numeric = getattr(logging, level.upper(), logging.INFO)
    fmt = "%(asctime)s [%(levelname)s] %(name)s: %(message)s"
    datefmt = "%Y-%m-%d %H:%M:%S"

    root = logging.getLogger()
    root.setLevel(logging.DEBUG)  # capture everything; handlers filter

    # Console: user-chosen level
    console = logging.StreamHandler(sys.stdout)
    console.setLevel(numeric)
    console.setFormatter(logging.Formatter(fmt, datefmt))
    root.addHandler(console)

    # File: always DEBUG for full detail
    os.makedirs(os.path.dirname(os.path.abspath(log_file)), exist_ok=True)
    fh = logging.FileHandler(log_file, mode="a")
    fh.setLevel(logging.DEBUG)
    fh.setFormatter(logging.Formatter(fmt, datefmt))
    root.addHandler(fh)

    log.info("Logging to %s (file=DEBUG, console=%s)", log_file, level.upper())


def _checkpoint_path(output: str) -> str:
    base, _ = os.path.splitext(output)
    return base + ".checkpoint.json"


def _load_checkpoint(output: str) -> tuple[set[int], list[float], list[float], int]:
    """Return (completed_idxs, ap_scores, cmc_scores, queries_with_gt)."""
    ckpt = _checkpoint_path(output)
    if os.path.exists(ckpt):
        with open(ckpt) as f:
            data = json.load(f)
        n = len(data["completed_idxs"])
        log.info("Resuming from checkpoint: %d queries already done.", n)
        return (
            set(data["completed_idxs"]),
            data["ap_scores"],
            data["cmc_scores"],
            data["queries_with_gt"],
        )
    return set(), [], [], 0


def _save_checkpoint(
    output: str,
    completed_idxs: set[int],
    ap_scores: list[float],
    cmc_scores: list[float],
    queries_with_gt: int,
) -> None:
    ckpt = _checkpoint_path(output)
    with open(ckpt, "w") as f:
        json.dump(
            {
                "completed_idxs": list(completed_idxs),
                "ap_scores": ap_scores,
                "cmc_scores": cmc_scores,
                "queries_with_gt": queries_with_gt,
            },
            f,
        )


def main():
    parser = argparse.ArgumentParser(description="Run text queries against CUHK-PEDES gallery.")
    parser.add_argument("--data-dir", required=True, help="Directory produced by prepare_data.py")
    parser.add_argument("--output", default=_DEFAULT_OUTPUT, help="Output TSV file")
    parser.add_argument("--top-k", type=int, default=5, help="Top-k results per query written to TSV")
    parser.add_argument("--num-queries", type=int, default=500,
                        help="Number of queries to run (0 = all)")
    parser.add_argument("--device", default="auto", help="Torch device (auto, cpu, cuda, mps)")
    parser.add_argument("--rebuild-cache", action="store_true", help="Force re-embedding the gallery")
    parser.add_argument("--max-gallery", type=int, default=0,
                        help="Limit gallery to first N images (0 = all). Useful for quick runs.")
    parser.add_argument("--batch-size", type=int, default=64,
                        help="Batch size for gallery embedding (default: 64)")
    parser.add_argument("--write-batch", type=int, default=10,
                        help="Flush results and save checkpoint every N queries (default: 10)")
    parser.add_argument("--gallery-save-every", type=int, default=50,
                        help="Save gallery resume checkpoint every N embedding batches (default: 50)")
    parser.add_argument("--text-batch-size", type=int, default=128,
                        help="Number of captions to encode in a single forward pass (default: 128)")
    parser.add_argument("--cmc-topk", default="1,5,10",
                        help="Comma-separated k values for Recall@k (default: 1,5,10)")
    parser.add_argument("--log-level", default="INFO",
                        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
                        help="Console log level (default: INFO). File always gets DEBUG.")
    parser.add_argument("--model", default="clip-vit-b-16",
                        choices=["clip-vit-b-16", "cfine-baseline"],
                        help="Model to use for embedding (default: clip-vit-b-16)")
    args = parser.parse_args()

    # Ensure output directory exists and set up logging
    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    log_file = os.path.join(os.path.dirname(os.path.abspath(args.output)), "run.log")
    _setup_logging(log_file, args.log_level)

    # Device
    if args.device == "auto":
        if torch.cuda.is_available():
            device = "cuda"
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            device = "mps"
        else:
            device = "cpu"
    else:
        device = args.device
    log.info("Using device: %s", device)

    cmc_topk = [int(k) for k in args.cmc_topk.split(",")]

    # Load metadata
    metadata_path = os.path.join(args.data_dir, "metadata.jsonl")
    if not os.path.exists(metadata_path):
        log.error("metadata.jsonl not found in %s. Run prepare_data.py first.", args.data_dir)
        sys.exit(1)

    with open(metadata_path) as f:
        metadata = [json.loads(line) for line in f]

    # Optionally cap the gallery
    if args.max_gallery > 0:
        metadata = metadata[:args.max_gallery]
        log.info("Gallery capped to first %d images (--max-gallery).", len(metadata))

    num_queries = len(metadata) if args.num_queries == 0 else args.num_queries
    num_queries = min(num_queries, len(metadata))
    log.info("Running %d queries against %d gallery images.", num_queries, len(metadata))

    # Load model
    log.info("Loading model: %s", args.model)
    t0 = time.monotonic()
    model = load_model(device=device, model_name=args.model)
    clip_preprocess = model.preprocess
    log.info("Model loaded in %.1fs.", time.monotonic() - t0)

    # Build gallery from unique images only (metadata has one row per caption)
    images_dir = os.path.join(args.data_dir, "images")
    seen: set[str] = set()
    gallery_image_paths: list[str] = []
    for row in metadata:
        p = os.path.abspath(os.path.join(images_dir, row["filename"]))
        if p not in seen:
            seen.add(p)
            gallery_image_paths.append(p)
    log.info("Gallery: %d unique images from %d metadata rows.", len(gallery_image_paths), len(metadata))
    t0 = time.monotonic()
    gallery = build_gallery(
        image_dir=images_dir,
        model=model,
        clip_preprocess=clip_preprocess,
        device=device,
        rebuild=args.rebuild_cache,
        batch_size=args.batch_size,
        explicit_paths=gallery_image_paths,
        save_every=args.gallery_save_every,
    )
    log.info("Gallery ready (%d images) in %.1fs.", gallery.size, time.monotonic() - t0)

    # Build ground-truth lookup: person_id → set of absolute gallery paths (if available)
    # Falls back to single-image GT when person_id is absent.
    has_person_id = "person_id" in metadata[0]
    if has_person_id:
        from collections import defaultdict
        person_to_paths: dict[str, set[str]] = defaultdict(set)
        gallery_path_set = set(gallery.image_paths)
        for row in metadata:
            p = os.path.abspath(os.path.join(images_dir, row["filename"]))
            if p in gallery_path_set:
                person_to_paths[row["person_id"]].add(p)
    else:
        gallery_path_set = set(gallery.image_paths)

    # Resume from checkpoint if available
    completed_idxs, ap_scores, cmc_scores_list, queries_with_gt = _load_checkpoint(args.output)
    cmc_scores = np.array(cmc_scores_list) if cmc_scores_list else np.zeros(len(cmc_topk))

    columns = ["query_idx", "caption", "rank", "retrieved_path", "score", "is_correct"]

    # Open in append mode if resuming, write mode otherwise
    file_mode = "a" if completed_idxs else "w"
    pending_lines: list[str] = []

    # Transfer gallery to device and pre-normalize once
    from utils.similarity import l2norm
    gallery_f = gallery.embeddings.to(device)
    _N = gallery_f.size(0)
    gallery_f = l2norm(gallery_f.reshape(_N, -1))  # [N, D], normalized
    log.info("Gallery embeddings transferred and normalized on %s.", device)

    # Build path→gallery-index lookup for fast metric computation
    path_to_gallery_idx = {p: i for i, p in enumerate(gallery.image_paths)}

    run_start = time.monotonic()

    with open(args.output, file_mode) as out_f:
        if file_mode == "w":
            out_f.write("\t".join(columns) + "\n")

        queries_to_run = [row for row in metadata[:num_queries] if row["idx"] not in completed_idxs]
        skipped = num_queries - len(queries_to_run)
        if skipped:
            log.info("Skipping %d already-completed queries.", skipped)

        batch_count = 0
        batch_start = time.monotonic()

        for batch_offset in tqdm(
            range(0, len(queries_to_run), args.text_batch_size),
            desc="Querying",
            unit="batch",
        ):
            text_batch = queries_to_run[batch_offset:batch_offset + args.text_batch_size]
            captions = [row["caption"] for row in text_batch]

            t0 = time.monotonic()
            top_results, scores_np = retrieve_batch(
                captions, model, gallery, gallery_f, device=device, top_k=args.top_k
            )
            batch_ms = (time.monotonic() - t0) * 1000
            log.debug("Text batch of %d encoded + ranked in %.1f ms", len(captions), batch_ms)

            for i, (row, top_k_results) in enumerate(zip(text_batch, top_results)):
                idx = row["idx"]
                caption = row["caption"]
                gt_path = os.path.abspath(os.path.join(images_dir, row["filename"]))
                query_scores = scores_np[i]  # [N] numpy array

                # Collect top-k rows for TSV
                for rank, (path, score) in enumerate(top_k_results, 1):
                    is_correct = (path == gt_path)
                    pending_lines.append(
                        f"{idx}\t{caption}\t{rank}\t{path}\t{score:.6f}\t{is_correct}\n"
                    )

                completed_idxs.add(idx)

                # Metric computation — no Python loop over 238k items
                if has_person_id:
                    pid = row.get("person_id")
                    gt_paths = person_to_paths.get(pid, set())
                    has_gt = bool(gt_paths)
                else:
                    gt_paths = {gt_path} if gt_path in gallery_path_set else set()
                    has_gt = bool(gt_paths)

                first_index = None
                if has_gt:
                    gt_indices = [path_to_gallery_idx[p] for p in gt_paths if p in path_to_gallery_idx]
                    if gt_indices:
                        queries_with_gt += 1
                        gt_scores = query_scores[gt_indices]  # [n_relevant]
                        # Rank of each relevant item: # gallery items with strictly higher score
                        ranks = (query_scores[np.newaxis, :] > gt_scores[:, np.newaxis]).sum(axis=1)
                        first_index = int(ranks.min())

                        for j, k in enumerate(cmc_topk):
                            if first_index < k:
                                cmc_scores[j:] += 1
                                break

                        # AP: precision at each relevant item's rank position
                        n_relevant = len(gt_indices)
                        sorted_ranks = np.sort(ranks)  # ascending 0-indexed ranks
                        precisions = np.arange(1, n_relevant + 1) / (sorted_ranks + 1)
                        ap_scores.append(float(precisions.mean()))

                log.debug(
                    "Query %d | rank=%s | correct=%s | caption: %.60s",
                    idx,
                    first_index + 1 if first_index is not None else "N/A",
                    first_index == 0 if first_index is not None else "N/A",
                    caption,
                )

                batch_count += 1

            # Flush every write_batch queries
            if batch_count >= args.write_batch:
                out_f.writelines(pending_lines)
                out_f.flush()
                pending_lines.clear()
                _save_checkpoint(args.output, completed_idxs, ap_scores, cmc_scores.tolist(), queries_with_gt)

                elapsed = time.monotonic() - batch_start
                total_done = len(completed_idxs)
                qps = batch_count / elapsed if elapsed > 0 else 0
                running_map = float(np.mean(ap_scores)) if ap_scores else 0.0
                log.info(
                    "Progress: %d / %d queries done | %.2f q/s | running mAP: %.4f",
                    total_done, num_queries, qps, running_map,
                )
                batch_count = 0
                batch_start = time.monotonic()

        # Flush remaining
        if pending_lines:
            out_f.writelines(pending_lines)
            out_f.flush()
            _save_checkpoint(args.output, completed_idxs, ap_scores, cmc_scores.tolist(), queries_with_gt)

        # Summary block
        total_run_time = time.monotonic() - run_start
        if ap_scores:
            map_val = float(np.mean(ap_scores))
            recall_vals = [cmc_scores[j] / len(ap_scores) for j in range(len(cmc_topk))]

            summary_lines = [
                "",
                "# SUMMARY",
                f"# mAP: {map_val:.4f}",
            ]
            for j, k in enumerate(cmc_topk):
                summary_lines.append(f"# Recall@{k}: {recall_vals[j]:.4f}")

            out_f.write("\n".join(summary_lines) + "\n")

            log.info("--- FINAL RESULTS ---")
            log.info("mAP:      %.4f", map_val)
            for j, k in enumerate(cmc_topk):
                log.info("Recall@%d: %.4f", k, recall_vals[j])
        else:
            log.warning("No queries had ground-truth images in the gallery.")

        log.info(
            "Done. %d / %d queries evaluated with ground truth | total time: %.1fs",
            len(ap_scores), num_queries, total_run_time,
        )
        log.info("Results written to %s", args.output)


if __name__ == "__main__":
    main()
