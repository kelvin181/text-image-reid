"""Gallery management: load images from a directory, extract embeddings, cache to disk."""

from __future__ import annotations

import logging
import os
import pathlib
import time

import numpy as np
import torch
from PIL import Image
from tqdm import tqdm

IMAGE_EXTENSIONS = {'.jpg', '.jpeg', '.png', '.bmp', '.webp'}

log = logging.getLogger(__name__)


class Gallery:
    def __init__(self, embeddings: torch.Tensor, image_paths: list[str]):
        """
        Args:
            embeddings:   [N, heads, dim] float32 tensor
            image_paths:  list of N absolute path strings
        """
        self.embeddings = embeddings
        self.image_paths = image_paths

    @property
    def size(self) -> int:
        return len(self.image_paths)


def _scan_images(image_dir: str) -> list[str]:
    """Return sorted list of absolute image paths under image_dir."""
    root = pathlib.Path(image_dir).resolve()
    paths = [
        str(p) for p in root.rglob('*')
        if p.suffix.lower() in IMAGE_EXTENSIONS
    ]
    return sorted(paths)


def _cache_is_valid(cache_path: str, current_paths: list[str], embed_shape: tuple | None = None) -> bool:
    """Return True if the cache exists, covers exactly current_paths, and (optionally) has the right embedding shape."""
    try:
        data = np.load(cache_path, allow_pickle=True)
        cached_paths = sorted(data['paths'].tolist())
        if cached_paths != sorted(current_paths):
            return False
        emb = data['embeddings']
        if emb.ndim < 2:
            return False
        if embed_shape is not None and emb.shape[1:] != embed_shape:
            log.warning("Cache embedding shape %s doesn't match expected %s — will rebuild.", emb.shape[1:], embed_shape)
            return False
        return True
    except Exception:
        return False


def _partial_cache_path(cache_path: str) -> str:
    return cache_path + ".partial.npz"


def _load_partial_cache(
    cache_path: str, image_paths: list[str]
) -> tuple[int, list[torch.Tensor], list[str]]:
    """
    Try to resume from a partial cache.
    Returns (start_idx, prev_embedding_tensors, prev_paths).
    start_idx=0 means start fresh.
    """
    partial = _partial_cache_path(cache_path)
    if not os.path.exists(partial):
        return 0, [], []
    try:
        data = np.load(partial, allow_pickle=True)
        prev_paths: list[str] = data['paths'].tolist()
        n = len(prev_paths)
        if n == 0:
            return 0, [], []
        if image_paths[:n] != prev_paths:
            log.warning("Partial cache paths don't match current image list — starting fresh.")
            return 0, [], []
        prev_emb = torch.from_numpy(data['embeddings'].astype(np.float32))
        if prev_emb.ndim < 2:
            log.warning("Partial cache has unexpected embedding shape — starting fresh.")
            return 0, [], []
        log.info("Resuming gallery embedding from image %d / %d (%d already done).", n, len(image_paths), n)
        return n, [prev_emb], prev_paths
    except Exception as e:
        log.warning("Couldn't load partial cache (%s) — starting fresh.", e)
        return 0, [], []


def _save_partial(
    cache_path: str,
    all_embeddings: list[torch.Tensor],
    valid_paths: list[str],
) -> None:
    combined = torch.cat(all_embeddings, dim=0)
    np.savez(
        _partial_cache_path(cache_path),
        embeddings=combined.numpy().astype(np.float32),
        paths=np.array(valid_paths, dtype=object),
    )


def build_gallery(
    image_dir: str,
    model,
    clip_preprocess,
    device: str = 'cpu',
    cache_path: str | None = None,
    rebuild: bool = False,
    batch_size: int = 16,
    explicit_paths: list[str] | None = None,
    save_every: int = 50,
) -> Gallery:
    """Load (or rebuild) a gallery of image embeddings.

    On first call (or when rebuild=True), images are embedded via model.encode_image()
    and the result is cached to an .npz file for fast subsequent loads.
    Progress is checkpointed every `save_every` batches so a stopped run can resume.

    Args:
        image_dir:       Directory containing images (searched recursively).
        model:           CFineModel instance (eval mode).
        clip_preprocess: CLIP image preprocessing transform from clip.load().
        device:          Torch device string.
        cache_path:      Path for .npz cache. Defaults to <image_dir>/.gallery_cache.npz.
        rebuild:         If True, ignore existing cache and re-embed.
        batch_size:      Number of images to embed per forward pass.
        save_every:      Save a resume checkpoint every N batches (default: 50).

    Returns:
        Gallery with embeddings and paths.
    """
    image_dir = str(pathlib.Path(image_dir).resolve())
    if cache_path is None:
        cache_path = str(pathlib.Path(image_dir) / '.gallery_cache.npz')

    image_paths = explicit_paths if explicit_paths is not None else _scan_images(image_dir)
    if not image_paths:
        raise ValueError(f"No images found in {image_dir}")

    # Load from final cache if valid
    if not rebuild and _cache_is_valid(cache_path, image_paths, embed_shape=None):
        log.info("Loading gallery from cache (%d images).", len(image_paths))
        data = np.load(cache_path, allow_pickle=True)
        embeddings = torch.from_numpy(data['embeddings'].astype(np.float32))
        return Gallery(embeddings, data['paths'].tolist())

    # Try to resume from a partial checkpoint
    if rebuild:
        start_idx, all_embeddings, valid_image_paths = 0, [], []
    else:
        start_idx, all_embeddings, valid_image_paths = _load_partial_cache(cache_path, image_paths)

    remaining = image_paths[start_idx:]
    total_batches = (len(image_paths) + batch_size - 1) // batch_size
    done_batches = start_idx // batch_size

    log.info(
        "Embedding gallery: %d total images, %d remaining (batch_size=%d, save_every=%d batches).",
        len(image_paths), len(remaining), batch_size, save_every,
    )

    batches_since_save = 0
    batch_start_time = time.monotonic()
    embed_start_time = time.monotonic()

    model.eval()
    with torch.no_grad():
        for i in tqdm(
            range(0, len(remaining), batch_size),
            desc="Indexing gallery",
            initial=done_batches,
            total=total_batches,
        ):
            batch_paths = remaining[i:i + batch_size]
            imgs = []
            batch_valid_paths = []
            for p in batch_paths:
                try:
                    img = clip_preprocess(Image.open(p).convert('RGB'))
                    imgs.append(img)
                    batch_valid_paths.append(p)
                except Exception as e:
                    log.warning("Skipping %s: %s", p, e)
            if not imgs:
                continue

            batch_tensor = torch.stack(imgs).to(device)
            emb = model.encode_image(batch_tensor)  # [B, 3, 768]
            all_embeddings.append(emb.cpu())
            valid_image_paths.extend(batch_valid_paths)
            batches_since_save += 1

            elapsed_batch = time.monotonic() - batch_start_time
            imgs_per_sec = len(imgs) / elapsed_batch if elapsed_batch > 0 else 0
            total_done = len(valid_image_paths)
            log.debug(
                "Gallery batch %d/%d | images done: %d/%d | %.1f imgs/s",
                done_batches + (i // batch_size) + 1,
                total_batches,
                total_done,
                len(image_paths),
                imgs_per_sec,
            )
            batch_start_time = time.monotonic()

            if batches_since_save >= save_every:
                _save_partial(cache_path, all_embeddings, valid_image_paths)
                log.info(
                    "Gallery checkpoint saved: %d / %d images embedded (%.1f%%).",
                    total_done, len(image_paths), 100.0 * total_done / len(image_paths),
                )
                batches_since_save = 0

    if not all_embeddings:
        raise RuntimeError("No images could be embedded.")

    embeddings = torch.cat(all_embeddings, dim=0)  # [N, 3, 768]
    total_embed_time = time.monotonic() - embed_start_time
    log.info(
        "Gallery embedding complete: %d images in %.1fs (%.1f imgs/s).",
        len(valid_image_paths),
        total_embed_time,
        len(valid_image_paths) / total_embed_time if total_embed_time > 0 else 0,
    )

    # Save final cache
    np.savez(
        cache_path,
        embeddings=embeddings.numpy().astype(np.float32),
        paths=np.array(valid_image_paths, dtype=object),
    )
    log.info("Gallery cached to %s", cache_path)

    # Remove partial cache now that we have the final one
    partial = _partial_cache_path(cache_path)
    if os.path.exists(partial):
        os.remove(partial)

    return Gallery(embeddings, valid_image_paths)
