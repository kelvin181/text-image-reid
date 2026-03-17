import torch


def l2norm(x):
    """L2-normalize tensor along the last dimension."""
    norm = x.norm(dim=-1, keepdim=True).clamp(min=1e-8)
    return x / norm


def rank_gallery(query_f, gallery_f):
    """Rank gallery images by cosine similarity to a text query.

    Args:
        query_f:   [1, 3, 768] — single query embedding (3 heads stacked)
        gallery_f: [N, 3, 768] — N gallery image embeddings

    Returns:
        sorted_idx: LongTensor [N] — gallery indices sorted most-to-least similar
        scores:     FloatTensor [N] — corresponding cosine similarity scores
    """
    N = gallery_f.size(0)
    q = l2norm(query_f.reshape(1, -1))      # [1, 2304]
    g = l2norm(gallery_f.reshape(N, -1))    # [N, 2304]
    scores = torch.matmul(q, g.t()).squeeze(0)  # [N]
    sorted_idx = scores.argsort(descending=True)
    return sorted_idx, scores[sorted_idx]
