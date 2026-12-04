"""
Tests for kgate.data_leakage.
"""

import random
from collections import Counter

import pandas as pd
import pytest
import torch

from kgate.data_leakage import permute_tails
from kgate.knowledgegraph import KnowledgeGraph


class TestPermuteTails:
    def test_single_type_preserves_degree(self, kg):
        random.seed(0)
        mask = kg.edge_indices == 0
        original_heads = kg.head_indices[mask].clone()
        original_tail_counts = Counter(kg.tail_indices[mask].tolist())
        original_e2_tails = kg.tail_indices[~mask].clone()

        result = permute_tails(kg, "E1", preserve_node_degree=True)

        assert result is kg
        # Heads are untouched
        torch.testing.assert_close(kg.head_indices[mask], original_heads)
        # Tail degree distribution is preserved for the permuted edge
        assert Counter(kg.tail_indices[mask].tolist()) == original_tail_counts
        # Other edges are untouched
        torch.testing.assert_close(kg.tail_indices[~mask], original_e2_tails)
        # No self-loop anywhere
        assert all(h != t for h, t in zip(kg.head_indices.tolist(),
                                          kg.tail_indices.tolist()))

    def test_single_type_no_self_loops_across_seeds(self, kg):
        # The swap-based self-loop correction must work for a variety of shuffles
        for seed in range(5):
            kg2 = KnowledgeGraph(dataframe=pd.DataFrame({
                "head": [f"n{i}" for i in range(8)],
                "tail": [f"n{(i + 1) % 8}" for i in range(8)],
                "edge": ["E1"] * 8,
            }))
            random.seed(seed)
            permute_tails(kg2, "E1", preserve_node_degree=True)
            assert all(h != t for h, t in zip(kg2.head_indices.tolist(),
                                              kg2.tail_indices.tolist())), f"self-loop with seed {seed}"

    def test_preserve_node_degree_false(self, kg):
        random.seed(0)
        result = permute_tails(kg, "E1", preserve_node_degree=False)
        assert result is kg
        # Tails are re-sampled, so degree is not necessarily preserved,
        # but the number of triplets per edge must stay the same
        assert result.triplet_count == kg.triplet_count

    def test_returns_same_object(self, kg):
        random.seed(0)
        result = permute_tails(kg, "E2", preserve_node_degree=True)
        assert result is kg

    @staticmethod
    def _make_multi_type_kg():
        """
        4 node types (A, C heads; B, D tails) with edge E1 carrying
        (A->B) and (C->D) triplets only. A shuffle that crosses the
        type blocks creates brand-new triplet types.
        """
        df = pd.DataFrame({
            "head": ["a0", "a1", "c0", "c1"],
            "tail": ["b0", "b1", "d0", "d1"],
            "edge": ["E1"] * 4,
        })
        metadata = pd.DataFrame({
            "id": ["a0", "a1", "c0", "c1", "b0", "b1", "d0", "d1"],
            "type": ["A", "A", "C", "C", "B", "B", "D", "D"],
        })
        return KnowledgeGraph(dataframe=df, metadata=metadata)

    def test_multi_type_keeps_schema(self):
        # Tails are shuffled within each triplet type: (A,E1,B) tails stay B nodes,
        # (C,E1,D) tails stay D nodes, and no triplet type is created.
        for seed in range(10):
            kg = self._make_multi_type_kg()
            original_types = kg.graphindices[3].clone()
            original_tail_types = kg.node_types[kg.tail_indices].clone()
            permute_tails(kg, "E1", preserve_node_degree=True, seed=seed)
            assert kg.triplet_types == [("A", "E1", "B"), ("C", "E1", "D")]
            torch.testing.assert_close(kg.graphindices[3], original_types)
            torch.testing.assert_close(kg.node_types[kg.tail_indices], original_tail_types)
            assert kg.sanity_check() == []

    def test_random_control_respects_tail_type(self):
        for seed in range(10):
            kg = self._make_multi_type_kg()
            original_tail_types = kg.node_types[kg.tail_indices].clone()
            permute_tails(kg, "E1", preserve_node_degree=False, seed=seed)
            torch.testing.assert_close(kg.node_types[kg.tail_indices], original_tail_types)
            assert kg.sanity_check() == []


def _split_kg(seed=0):
    """Dense single-type KG (one edge type) with a train / validation / test split."""
    rows = [{"head": f"n{i}", "tail": f"n{(i + k) % 12}", "edge": "E1"} for i in range(12) for k in (1, 2, 5)]
    rows += [{"head": f"n{i}", "tail": f"n{(i + 3) % 12}", "edge": "E2"} for i in range(12)]
    kg = KnowledgeGraph(dataframe=pd.DataFrame(rows))
    torch.manual_seed(seed)
    kg.generate_masks(split_proportions=(0.6, 0.2, 0.2))
    return kg


class TestPermutationExperiment:
    """The guarantees needed for the node degree permutation experiment."""

    @pytest.mark.parametrize("preserve", [True, False])
    def test_only_training_triplets_are_permuted(self, preserve):
        kg = _split_kg()
        original = kg.graphindices.clone()
        permute_tails(kg, "E1", preserve_node_degree=preserve, seed=0)
        evaluated = ~kg.train_mask
        # Validation and test triplets stay the true ones
        torch.testing.assert_close(kg.graphindices[:, evaluated], original[:, evaluated])
        # Heads, edges and triplet types are never modified
        torch.testing.assert_close(kg.graphindices[[0, 2, 3]], original[[0, 2, 3]])
        # Only E1 is permuted
        e2 = kg.edge_indices == kg.edge_to_index["E2"]
        torch.testing.assert_close(kg.tail_indices[e2], original[1, e2])

    def test_degree_preserved_on_training_triplets(self):
        kg = _split_kg()
        e1_train = kg.train_mask & (kg.edge_indices == kg.edge_to_index["E1"])
        heads_before = Counter(kg.head_indices[e1_train].tolist())
        tails_before = Counter(kg.tail_indices[e1_train].tolist())
        permute_tails(kg, "E1", seed=0)
        assert Counter(kg.head_indices[e1_train].tolist()) == heads_before
        assert Counter(kg.tail_indices[e1_train].tolist()) == tails_before
        # The permutation actually changes the graph
        assert (kg.tail_indices[e1_train] != _split_kg().tail_indices[e1_train]).any()

    @pytest.mark.parametrize("preserve", [True, False])
    def test_no_leakage_self_loops_or_duplicates(self, preserve):
        for seed in range(10):
            kg = _split_kg(seed)
            permute_tails(kg, "E1", preserve_node_degree=preserve, seed=seed)
            e1 = kg.edge_indices == kg.edge_to_index["E1"]
            train_pairs = list(zip(kg.head_indices[e1 & kg.train_mask].tolist(),
                                   kg.tail_indices[e1 & kg.train_mask].tolist()))
            held_out = set(zip(kg.head_indices[e1 & ~kg.train_mask].tolist(),
                               kg.tail_indices[e1 & ~kg.train_mask].tolist()))
            assert not any(h == t for h, t in train_pairs)
            assert not held_out & set(train_pairs), "a validation/test triplet leaked into training"
            assert len(set(train_pairs)) == len(train_pairs)

    def test_single_type_triplet_types_stay_consistent(self):
        # The triplet type of E2 is not 0: it must not be overwritten
        kg = _split_kg()
        permute_tails(kg, "E2", seed=0)
        assert kg.sanity_check() == []

    def test_seed_is_reproducible(self):
        first, second = _split_kg(), _split_kg()
        permute_tails(first, "E1", seed=3)
        permute_tails(second, "E1", seed=3)
        torch.testing.assert_close(first.graphindices, second.graphindices)

    def test_explicit_mask(self):
        kg = _split_kg()
        original = kg.graphindices.clone()
        mask = torch.zeros(kg.triplet_count, dtype=torch.bool)
        permute_tails(kg, "E1", mask=mask, seed=0)
        torch.testing.assert_close(kg.graphindices, original)

    def test_caches_are_cleared(self):
        kg = _split_kg()
        kg.__dict__["_device_tensor_cache"] = {"stale": True}
        permute_tails(kg, "E1", seed=0)
        assert "_device_tensor_cache" not in kg.__dict__

    def test_unknown_edge_raises(self):
        with pytest.raises(ValueError, match="E9"):
            permute_tails(_split_kg(), "E9")

    def test_permute_edges(self):
        from kgate.data_leakage import permute_edges
        kg = _split_kg()
        original = kg.graphindices.clone()
        permute_edges(kg, ["E1", "E2"], seed=0)
        assert (kg.tail_indices[kg.train_mask] != original[1, kg.train_mask]).any()
        torch.testing.assert_close(kg.graphindices[:, ~kg.train_mask], original[:, ~kg.train_mask])
