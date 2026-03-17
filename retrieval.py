"""Retrieval: given a text query and a Gallery, return ranked (path, score) results."""

from __future__ import annotations

import logging
import time

import numpy as np
import torch
from gallery import Gallery
from utils.similarity import l2norm, rank_gallery

log = logging.getLogger(__name__)


def retrieve(
    query_str: str,
    model,
    gallery: Gallery,
    gallery_f: torch.Tensor | None = None,
    device: str = 'cpu',
    top_k: int | None = None,
) -> list[tuple[str, float]]:
    """Rank gallery images by similarity to a text query.

    Args:
        query_str: Natural language description, e.g. "a woman in a blue dress".
        model:     CFineModel instance (eval mode).
        gallery:   Gallery with pre-computed image embeddings.
        gallery_f: Pre-transferred gallery embeddings on device. If None, transfers each call.
        device:    Torch device string.
        top_k:     Return only the top-k results. None returns all.

    Returns:
        List of (image_path, similarity_score) sorted most-to-least similar.
    """
    model.eval()
    with torch.no_grad():
        t0 = time.monotonic()
        tokens, segments, input_masks, _ = model.language_model.pre_process([query_str])
        tokens = tokens.to(device)
        if segments is not None:
            segments = segments.to(device)
        if input_masks is not None:
            input_masks = input_masks.to(device)
        query_f = model.encode_text(tokens, segments, input_masks)  # [1, 1, 512]
        text_embed_ms = (time.monotonic() - t0) * 1000

    if gallery_f is None:
        gf = gallery.embeddings.to(device)
        N = gf.size(0)
        gallery_f = l2norm(gf.reshape(N, -1))

    t1 = time.monotonic()
    sorted_idx, scores = rank_gallery(query_f, gallery_f)
    rank_ms = (time.monotonic() - t1) * 1000

    log.debug(
        "Text embed: %.1f ms | Ranking %d images: %.1f ms | query: %.60r",
        text_embed_ms, gallery.size, rank_ms, query_str,
    )

    results = [
        (gallery.image_paths[int(idx)], float(scores[i]))
        for i, idx in enumerate(sorted_idx)
    ]
    if top_k is not None:
        results = results[:top_k]
    return results


def retrieve_batch(
    captions: list[str],
    model,
    gallery: Gallery,
    gallery_f: torch.Tensor,
    device: str = 'cpu',
    top_k: int = 5,
) -> tuple[list[list[tuple[str, float]]], np.ndarray]:
    """Rank gallery images for a batch of text queries in a single forward pass.

    Args:
        captions:  List of B natural language descriptions.
        model:     ClipWrapper instance (eval mode).
        gallery:   Gallery with pre-computed image embeddings.
        gallery_f: Pre-normalized gallery embeddings on device [N, D].
        device:    Torch device string.
        top_k:     Return only the top-k (path, score) pairs per query.

    Returns:
        top_results: List of B lists, each with top_k (image_path, score) pairs.
        scores_np:   numpy float32 array [B, N] of cosine similarities.
    """
    model.eval()
    with torch.no_grad():
        tokens, segments, input_masks, _ = model.language_model.pre_process(captions)
        tokens = tokens.to(device)
        if segments is not None:
            segments = segments.to(device)
        if input_masks is not None:
            input_masks = input_masks.to(device)
        query_f = model.encode_text(tokens, segments, input_masks)  # [B, heads, dim]

    B = len(captions)
    N = gallery_f.size(0)

    q = l2norm(query_f.reshape(B, -1))  # [B, D]
    g = gallery_f                        # [N, D] pre-normalized
    scores = torch.matmul(q, g.t())      # [B, N]

    # Single device-to-CPU transfer for the entire batch
    scores_np = scores.cpu().float().numpy()  # [B, N]

    paths = gallery.image_paths
    top_results = []
    for i in range(B):
        s = scores_np[i]
        if top_k < N:
            top_idx = np.argpartition(-s, top_k)[:top_k]
            top_idx = top_idx[np.argsort(-s[top_idx])]
        else:
            top_idx = np.argsort(-s)
        top_results.append([(paths[j], float(s[j])) for j in top_idx])

    return top_results, scores_np
