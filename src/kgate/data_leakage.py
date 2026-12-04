"""
Data leakage management, specific to KGATE.

Node degree permutation experiment
----------------------------------

A model may use node degree as an illegitimate feature: its predictions are then driven by
the topology of the graph (e.g. "this disease has many known drugs, so it is a likely tail")
rather than by the semantics of the relation. To test it, the tails of the training triplets
of a relation are randomly permuted while preserving the degree of every node, a model is
trained on this permuted graph, and it is evaluated on the original (unpermuted) validation
and test triplets. Compared to a model trained on the original graph:

- a **major drop** of the metrics means the model relies on the semantics of the relation;
- **no change** means the model mostly relies on node degree.

For the comparison to be valid, the permutation must:

- only modify the training triplets: the evaluation triplets stay the true ones, identical
  for the baseline and the permuted model;
- preserve the degree of every node: heads are untouched and tails are shuffled among the
  triplets, so each node keeps its number of occurrences as tail of the relation;
- preserve the schema: tails are only shuffled among triplets of the same triplet type
  (head type, edge, tail type), so no new type combination is created;
- not leak evaluation triplets into training: a permuted triplet never equals a triplet
  that is not permuted (e.g. a validation or test triplet);
- not create self-loops nor duplicated triplets.

`permute_tails(..., preserve_node_degree = False)` gives the random control, in which every
tail is drawn uniformly among the nodes of the right type (node degrees are not preserved).
"""

import logging
import random
import zlib
from collections import Counter
from typing import Iterable, List, Set, Tuple

import torch
from torch import Tensor

from .knowledgegraph import KnowledgeGraph


def _permutable_mask(kg: KnowledgeGraph, mask: Tensor | None) -> Tensor:
    """
    The triplets that may be permuted: `mask` if given, the training triplets otherwise, or
    every triplet (with a warning) if the knowledge graph has no training split.
    """
    if mask is not None:
        mask = torch.as_tensor(mask, dtype = torch.bool).cpu()
        assert mask.shape == (kg.triplet_count,), f"mask must be a boolean tensor of shape [{kg.triplet_count}]."
        return mask

    train_mask = getattr(kg, "train_mask", None)
    if train_mask is not None and train_mask.numel() == kg.triplet_count and bool(train_mask.any()):
        return train_mask.bool().cpu()

    logging.warning("The knowledge graph has no training split: the tails of every triplet of the edge are permuted, "
                    "including the ones that will be evaluated. Generate the masks before permuting so that the model "
                    "trained on the permuted graph is evaluated on the true triplets.")
    return torch.ones(kg.triplet_count, dtype = torch.bool)


def _is_invalid(head: int, tail: int, pair_count: Counter, forbidden: Set[Tuple[int, int]]) -> bool:
    """A (head, tail) pair is invalid if it is a self-loop, a duplicate, or a non-permuted triplet."""
    return head == tail or (head, tail) in forbidden or pair_count[(head, tail)] > 1


def _repair_by_swaps(heads: List[int],
                     tails: List[int],
                     forbidden: Set[Tuple[int, int]],
                     rng: random.Random,
                     max_attempts: int,
                     max_passes: int = 10) -> None:
    """
    Swap the tails of invalid pairs (self-loops, duplicates, non-permuted triplets) with the
    tails of randomly chosen pairs, in place. A swap keeps the multiset of tails, hence the
    node degrees, and is only done if both resulting pairs are valid.
    """
    count = len(heads)
    pair_count = Counter(zip(heads, tails))

    for _ in range(max_passes):
        invalid = [i for i in range(count) if _is_invalid(heads[i], tails[i], pair_count, forbidden)]
        if not invalid or count < 2:
            return

        for i in invalid:
            if not _is_invalid(heads[i], tails[i], pair_count, forbidden):
                continue  # Fixed by an earlier swap
            for _ in range(max_attempts):
                j = rng.randrange(count)
                head_i, tail_i, head_j, tail_j = heads[i], tails[i], heads[j], tails[j]
                new_i, new_j = (head_i, tail_j), (head_j, tail_i)
                if j == i or head_i == tail_j or head_j == tail_i or new_i == new_j \
                        or new_i in forbidden or new_j in forbidden:
                    continue

                pair_count[(head_i, tail_i)] -= 1
                pair_count[(head_j, tail_j)] -= 1
                if pair_count[new_i] > 0 or pair_count[new_j] > 0:
                    pair_count[(head_i, tail_i)] += 1
                    pair_count[(head_j, tail_j)] += 1
                    continue

                pair_count[new_i] += 1
                pair_count[new_j] += 1
                tails[i], tails[j] = tail_j, tail_i
                break


def _repair_by_resampling(heads: List[int],
                          tails: List[int],
                          candidates: List[int],
                          forbidden: Set[Tuple[int, int]],
                          rng: random.Random,
                          max_attempts: int) -> None:
    """
    Draw a new tail among `candidates` for each invalid pair (self-loop, duplicate,
    non-permuted triplet), in place.
    """
    pair_count = Counter(zip(heads, tails))

    for i in range(len(heads)):
        if not _is_invalid(heads[i], tails[i], pair_count, forbidden):
            continue
        for _ in range(max_attempts):
            tail = rng.choice(candidates)
            if heads[i] != tail and (heads[i], tail) not in forbidden and pair_count[(heads[i], tail)] == 0:
                pair_count[(heads[i], tails[i])] -= 1
                pair_count[(heads[i], tail)] += 1
                tails[i] = tail
                break


def _clear_caches(kg: KnowledgeGraph) -> None:
    """
    Drop the caches derived from `graphindices` (device copies, encoder graphs), which are
    keyed on the tensor object and would not see an in-place modification.
    """
    for attribute in getattr(kg, "_CACHE_ATTRIBUTES", ()):
        kg.__dict__.pop(attribute, None)


def permute_tails(kg: KnowledgeGraph,
                edge_type: str,
                preserve_node_degree: bool = True,
                *,
                mask: Tensor | None = None,
                seed: int | None = None,
                max_attempts: int = 100
                ) -> KnowledgeGraph:
    """
    Randomly permute the tails of the triplets of a given edge type, for the node degree
    permutation experiment (see the module documentation).

    By default, only the training triplets are permuted (or every triplet if the knowledge
    graph has no training split). Tails are shuffled within each triplet type, so heads,
    edges, triplet types and node degrees are unchanged. The permuted triplets contain no
    self-loop, and never equal a triplet that is not permuted (e.g. a validation or test
    triplet), which would leak it into the training set. Duplicated triplets are avoided
    when possible (a warning is logged otherwise).

    Arguments
    ---------

    **kg** *(KnowledgeGraph)*
    : Knowledge graph on which the permutation will be done.

    **edge_type** *(str)*
    : The name of the edge type for which `tails` should be permuted.

    **preserve_node_degree** *(bool, optional, default to True)*
    : Whether or not the permuted tails should keep the same node degree.
    : When False (random control), every tail is drawn uniformly at random among the
    : nodes of the tail type of its triplet (node degrees are not preserved).

    **mask** *(torch.Tensor, dtype: torch.bool, shape: [triplet_count], optional, keyword-only)*
    : The triplets that may be permuted. Defaults to the training triplets (`kg.train_mask`),
    : or to every triplet if the knowledge graph has no training split.

    **seed** *(int, optional, keyword-only)*
    : Seed of the permutation. If omitted, Python's global `random` generator is used.

    **max_attempts** *(int, default to 100, keyword-only)*
    : Number of random swaps (or draws) tried to fix each invalid permuted triplet.

    Raises
    ------

    **ValueError**
    : The edge type is not in the knowledge graph.

    **RuntimeError**
    : No valid permutation was found: a self-loop or a triplet equal to a non-permuted
    : triplet remains (e.g. the edge type is too dense).

    **AssertionError**
    : (only when `preserve_node_degree` is True) The tails node degree is not
    : conserved after permutation.

    Returns
    -------

    **kg** *(KnowledgeGraph)*
    : The same knowledge graph instance, modified in place (the tails of the
    : permuted triplets of the given edge type are changed).

    """
    if edge_type not in kg.edge_to_index:
        raise ValueError(f"Edge type {edge_type!r} was not found in the knowledge graph.")

    # Without seed, the generator is seeded from Python's global one (so `random.seed` applies)
    rng = random.Random(seed if seed is not None else random.getrandbits(64))
    edge_index = kg.edge_to_index[edge_type]

    graphindices = kg.graphindices.cpu()
    heads_all, tails_all, edges_all, triplet_types_all = graphindices[0], graphindices[1], graphindices[2], graphindices[3]

    edge_mask = edges_all == edge_index
    permuted_mask = edge_mask & _permutable_mask(kg, mask)
    if not bool(permuted_mask.any()):
        logging.warning(f"No triplet of edge type {edge_type!r} to permute.")
        return kg

    # The triplets of this edge that are kept: a permuted triplet must not be equal to one
    # of them (it would leak a validation or test triplet into the training set).
    kept_mask = edge_mask & ~permuted_mask
    forbidden = set(zip(heads_all[kept_mask].tolist(), tails_all[kept_mask].tolist()))

    new_tails = tails_all.clone()
    unchanged = 0
    duplicates = 0

    # Shuffle within each triplet type (head type, edge, tail type): the schema is kept
    for triplet_type in triplet_types_all[permuted_mask].unique().tolist():
        positions = (permuted_mask & (triplet_types_all == triplet_type)).nonzero(as_tuple = True)[0]
        heads = heads_all[positions].tolist()
        original_tails = tails_all[positions].tolist()

        if preserve_node_degree:
            tails = original_tails[:]
            rng.shuffle(tails)
            _repair_by_swaps(heads, tails, forbidden, rng, max_attempts)

            assert Counter(tails) == Counter(original_tails), "`tails` node degree is not conserved after permutation."
        else:
            tail_type = kg.triplet_types[triplet_type][2]
            tail_type_index = kg.node_type_to_index[tail_type]
            candidates = (kg.node_types.cpu() == tail_type_index).nonzero(as_tuple = True)[0].tolist()
            if not candidates:
                # Node types unknown: draw among the tails of this triplet type
                candidates = sorted(set(original_tails))
            tails = [rng.choice(candidates) for _ in heads]
            _repair_by_resampling(heads, tails, candidates, forbidden, rng, max_attempts)

        pairs = list(zip(heads, tails))
        self_loops = sum(head == tail for head, tail in pairs)
        leaked = sum(pair in forbidden for pair in pairs)
        if self_loops or leaked:
            raise RuntimeError(f"Could not permute the tails of edge type {edge_type!r} (triplet type {kg.triplet_types[triplet_type]}): "
                               f"{self_loops} self-loop(s) and {leaked} triplet(s) equal to non-permuted (e.g. evaluation) triplets remain. "
                               f"The edge type may be too dense to be permuted; try a larger `max_attempts`.")

        duplicates += len(pairs) - len(set(pairs))
        unchanged += sum(tail == original for tail, original in zip(tails, original_tails))
        new_tails[positions] = torch.tensor(tails, dtype = new_tails.dtype)

    permuted_count = int(permuted_mask.sum())
    if duplicates:
        logging.warning(f"{duplicates} duplicated triplet(s) of edge type {edge_type!r} could not be avoided by the permutation.")
    logging.info(f"Permuted the tails of {permuted_count} triplet(s) of edge type {edge_type!r} "
                 f"({'degree-preserving' if preserve_node_degree else 'random'}): "
                 f"{unchanged / permuted_count:.1%} kept their original tail by chance.")

    kg.graphindices[1] = new_tails.to(kg.graphindices.device)
    _clear_caches(kg)

    return kg


def permute_edges(kg: KnowledgeGraph,
                  edge_types: Iterable[str],
                  preserve_node_degree: bool = True,
                  *,
                  mask: Tensor | None = None,
                  seed: int | None = None,
                  max_attempts: int = 100
                  ) -> KnowledgeGraph:
    """
    Permute the tails of several edge types with `permute_tails` (e.g. the `permuted_edges`
    of the `[data_leakage]` configuration section). See `permute_tails` for the arguments.

    The permutation of each edge type uses its own seed derived from `seed`, so that the
    result does not depend on the order of `edge_types`.
    """
    for edge_type in edge_types:
        edge_seed = None if seed is None else zlib.crc32(f"{seed}:{edge_type}".encode())
        permute_tails(kg, edge_type, preserve_node_degree,
                      mask = mask, seed = edge_seed, max_attempts = max_attempts)
    return kg
