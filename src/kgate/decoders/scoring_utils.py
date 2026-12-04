"""
Helpers to score a batch of queries against every candidate during link prediction
evaluation and inference, without materializing a [batch_size, candidate_count, dimensions]
tensor.

The decoders' `inference_prepare_candidates` return the candidates as a tensor of shape
[batch_size, candidate_count, dimensions]. In most decoders this tensor is a broadcast
view (`expand`) of a single [candidate_count, dimensions] table: it costs no memory, but
an element-wise product with it followed by `.sum(dim = 2)` allocates the full
[batch_size, candidate_count, dimensions] product. The helpers below detect such shared
candidates and score them with a single matrix product (or `torch.cdist` for distances),
which only allocates the [batch_size, candidate_count] output.

Candidates that are genuinely different for each query (e.g. TransH/TransR/TransD node
projections that depend on the edge of the query) are scored with a batched matrix
product, which also avoids the large intermediate product.
"""

import torch
from torch import Tensor


def shared_candidates(candidates: Tensor) -> Tensor | None:
    """
    Return the [candidate_count, dimensions] table behind `candidates` if `candidates`
    is the same table broadcast along its first (batch) dimension, None otherwise.

    Arguments
    ---------

    **candidates** *(torch.Tensor, shape: [batch_size, candidate_count, dimensions])*
    : The candidates as returned by `inference_prepare_candidates`.

    Returns
    -------

    **table** *(torch.Tensor or None, shape: [candidate_count, dimensions])*
    : The shared candidate table, or None if the candidates differ between queries.
    """
    if candidates.dim() == 3 and (candidates.shape[0] == 1 or candidates.stride(0) == 0):
        return candidates[0]
    return None


def candidate_dot(query: Tensor, candidates: Tensor) -> Tensor:
    """
    Dot product of each query with each of its candidates.

    Equivalent to `(query.unsqueeze(1) * candidates).sum(dim = 2)`, without the
    [batch_size, candidate_count, dimensions] intermediate tensor.

    Arguments
    ---------

    **query** *(torch.Tensor, shape: [batch_size, dimensions])*

    **candidates** *(torch.Tensor, shape: [batch_size, candidate_count, dimensions])*

    Returns
    -------

    **scores** *(torch.Tensor, shape: [batch_size, candidate_count])*
    """
    table = shared_candidates(candidates)
    if table is not None:
        return query @ table.T
    return torch.bmm(candidates, query.unsqueeze(2)).squeeze(2)


def candidate_distance(query: Tensor, candidates: Tensor, p: float) -> Tensor:
    """
    p-norm distance between each query and each of its candidates.

    Equivalent to `(query.unsqueeze(1) - candidates).norm(p = p, dim = 2)`. When the
    candidates are shared between queries, `torch.cdist` is used, which does not
    materialize the [batch_size, candidate_count, dimensions] difference tensor.

    Arguments
    ---------

    **query** *(torch.Tensor, shape: [batch_size, dimensions])*

    **candidates** *(torch.Tensor, shape: [batch_size, candidate_count, dimensions])*

    **p** *(float)*
    : The order of the norm (1 or 2 for the L1 and L2 distances).

    Returns
    -------

    **distances** *(torch.Tensor, shape: [batch_size, candidate_count])*
    """
    table = shared_candidates(candidates)
    if table is not None:
        # The matrix-product formulation of the euclidean distance is much faster but
        # loses precision when the distances are small compared to the norms, which
        # can swap the order of close candidates; ranking needs the exact formulation.
        return torch.cdist(query.unsqueeze(0), table.unsqueeze(0), p = p,
                           compute_mode = "donot_use_mm_for_euclid_dist").squeeze(0)
    return (query.unsqueeze(1) - candidates).norm(p = p, dim = 2)
