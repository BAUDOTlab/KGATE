"""
Tests for kgate.knowledgegraph.

Uses small deterministic mock dataframes (see conftest.py) to keep tests
fast and memory-light.
"""

import pandas as pd
import pytest
import torch
from torch_geometric.data import HeteroData

from kgate.knowledgegraph import KnowledgeGraph

from conftest import (
    make_kg_dataframe,
    make_hetero_dataframe,
    make_hetero_metadata,
    add_embeddings,
)


class TestConstruction:
    def test_from_dataframe(self, kg):
        assert len(kg) == 16
        assert kg.node_count == 8
        assert kg.edge_count == 2
        assert kg.triplet_count == 16
        assert set(kg.node_type_to_index) == {"Node"}
        assert kg.node_type_to_index["Node"] == 0

    def test_graphindices(self, kg):
        assert kg.graphindices.shape == (4, 16)
        assert kg.graphindices.dtype == torch.long

    def test_getitem(self, kg):
        triplet = kg[0]
        assert triplet.shape == (4,)
        # First row of the dataframe: (n0, n1, E1)
        assert triplet.tolist() == [0, 1, 0, 0]

    def test_index_properties(self, kg):
        assert len(kg.head_indices) == 16
        assert len(kg.tail_indices) == 16
        assert len(kg.edge_indices) == 16
        assert len(kg.triplets) == 16
        # TorchKGE aliases
        torch.testing.assert_close(kg.tail_idx, kg.tail_indices)
        torch.testing.assert_close(kg.relations, kg.edge_indices)
        torch.testing.assert_close(kg.edge_list, kg.graphindices[:2])

    def test_from_hetero_dataframe(self, hetero_kg):
        kg = hetero_kg
        assert kg.node_count == 8
        assert len(kg) == 8
        assert set(kg.node_type_to_index) == {"A", "B"}
        assert kg.triplet_types[0] == ("A", "E1", "B")
        assert kg.triplet_types[1] == ("B", "E2", "A")
        # One node type per half of the graph
        assert len(kg.node_type_to_global["A"]) == 4
        assert len(kg.node_type_to_global["B"]) == 4

    def test_from_hetero_data(self):
        data = HeteroData()
        data["A"].x = torch.randn(4, 8)
        data["B"].x = torch.randn(4, 8)
        data["A", "E1", "B"].edge_index = torch.tensor([[0, 1, 2, 3], [0, 1, 2, 3]])
        data["B", "E2", "A"].edge_index = torch.tensor([[0, 1, 2, 3], [0, 1, 2, 3]])

        kg = KnowledgeGraph.from_hetero_data(data)
        assert kg.node_count == 8
        assert len(kg) == 8
        assert set(kg.node_type_to_index) == {"A", "B"}
        assert kg.triplet_types == [("A", "E1", "B"), ("B", "E2", "A")]
        # PyG local indices are remapped to global indices (B's nodes start at 4)
        assert kg[0].tolist() == [0, 4, 0, 0]
        assert kg[4].tolist() == [4, 0, 1, 1]
        # Node identifiers are "<node_type>_<local_index>"
        assert kg.node_to_index == {f"A_{i}": i for i in range(4)} | {f"B_{i}": 4 + i for i in range(4)}
        # A metadata dataframe with node ids and types is attached
        assert kg.metadata["id"].tolist() == [f"A_{i}" for i in range(4)] + [f"B_{i}" for i in range(4)]
        assert kg.metadata["type"].tolist() == ["A"] * 4 + ["B"] * 4
        assert kg.node_types.tolist() == [0, 0, 0, 0, 1, 1, 1, 1]

    def test_from_hetero_data_node_types_from_edges_only(self):
        # No x / num_nodes: node types and counts are inferred from the edge_index
        data = HeteroData()
        data["X", "r", "Y"].edge_index = torch.tensor([[0, 1], [1, 2]])

        kg = KnowledgeGraph.from_hetero_data(data)
        assert kg.node_count == 5  # X: 2 nodes, Y: 3 nodes
        assert set(kg.node_type_to_index) == {"X", "Y"}
        assert kg[0].tolist() == [0, 3, 0, 0]  # (X_0, Y_1, r, type 0)
        assert kg[1].tolist() == [1, 4, 0, 0]  # (X_1, Y_2, r, type 0)

    def test_from_hetero_data_shared_relation_name(self):
        # Two PyG edge types sharing a relation name map to a single KGATE edge
        data = HeteroData()
        data["A"].x = torch.randn(2, 4)
        data["B"].x = torch.randn(2, 4)
        data["C"].x = torch.randn(2, 4)
        data["A", "knows", "B"].edge_index = torch.tensor([[0, 1], [0, 1]])
        data["A", "knows", "C"].edge_index = torch.tensor([[1, 0], [1, 0]])

        kg = KnowledgeGraph.from_hetero_data(data)
        assert kg.edge_count == 1
        assert kg.edge_to_index == {"knows": 0}
        assert kg.triplet_types == [("A", "knows", "B"), ("A", "knows", "C")]
        assert len(kg) == 4
        assert kg.node_count == 6

    def test_from_hetero_data_invalid_input(self):
        with pytest.raises(TypeError):
            KnowledgeGraph.from_hetero_data(pd.DataFrame())
        # No node and no edge
        with pytest.raises(ValueError):
            KnowledgeGraph.from_hetero_data(HeteroData())
        # Nodes but no edge
        data = HeteroData()
        data["A"].x = torch.randn(2, 4)
        with pytest.raises(ValueError):
            KnowledgeGraph.from_hetero_data(data)

    def _make_torchkge_kg(self):
        # torchkge.KnowledgeGraph expects the columns "from", "to" and "rel"
        import torchkge
        df = pd.DataFrame({
            "from": ["a", "b", "c"],
            "to": ["b", "c", "a"],
            "rel": ["R0", "R1", "R0"],
        })
        return torchkge.KnowledgeGraph(
            df=df, ent2ix={"a": 0, "b": 1, "c": 2}, rel2ix={"R0": 0, "R1": 1}
        )

    def test_from_torchkge(self):
        tk_kg = self._make_torchkge_kg()
        kg = KnowledgeGraph.from_torchkge(tk_kg)
        assert len(kg) == 3
        assert kg.node_count == 3
        assert kg.edge_count == 2
        assert set(kg.node_type_to_index) == {"Node"}

    def test_from_torchkge_with_metadata(self):
        tk_kg = self._make_torchkge_kg()
        metadata = pd.DataFrame({"id": ["a", "b", "c"], "type": ["X", "Y", "X"]})
        kg = KnowledgeGraph.from_torchkge(tk_kg, metadata=metadata)
        assert set(kg.node_type_to_index) == {"X", "Y"}


class TestMasks:
    def test_generate_masks_by_proportions(self, kg):
        kg.generate_masks(split_proportions=(0.5, 0.25, 0.25))
        total = (kg.train_mask.sum().item()
                 + kg.validation_mask.sum().item()
                 + kg.test_mask.sum().item())
        assert total == 16
        # No triplet is in more than one split
        assert (kg.train_mask & kg.validation_mask).sum().item() == 0
        assert (kg.train_mask & kg.test_mask).sum().item() == 0
        assert (kg.validation_mask & kg.test_mask).sum().item() == 0
        # generate_masks guarantees that every node appears in the training set
        train_nodes = torch.cat([kg.head_indices[kg.train_mask],
                                 kg.tail_indices[kg.train_mask]]).unique()
        assert train_nodes.numel() == kg.node_count

    def test_generate_masks_by_sizes(self, kg):
        kg.generate_masks(split_proportions=(1, 0, 0), sizes=(10, 3, 3))
        assert kg.train_mask.sum().item() == 10
        assert kg.validation_mask.sum().item() == 3
        assert kg.test_mask.sum().item() == 3

    def test_generate_masks_invalid_proportions_raise(self, kg):
        with pytest.raises(AssertionError):
            kg.generate_masks(split_proportions=(0.5, 0.3, 0.1))

    def test_masks_are_mutually_exclusive(self, kg):
        kg.generate_masks(split_proportions=(0.5, 0.25, 0.25))
        combined = (kg.train_mask | kg.validation_mask | kg.test_mask)
        assert combined.sum().item() == 16
        assert (kg.train_mask & kg.validation_mask).sum().item() == 0
        assert (kg.train_mask & kg.test_mask).sum().item() == 0
        assert (kg.validation_mask & kg.test_mask).sum().item() == 0

    def test_get_mask(self, kg):
        train, validation, test = kg.get_mask((0.5, 0.25, 0.25))
        assert train.sum().item() == 8
        assert validation.sum().item() == 4
        assert test.sum().item() == 4

    def test_split_properties(self, kg):
        kg.generate_masks(split_proportions=(0.5, 0.25, 0.25))
        # The sets are graphindices-like tensors of shape [4, n]
        assert kg.train_set.shape[0] == 4
        assert kg.validation_set.shape[0] == 4
        assert kg.test_set.shape[0] == 4
        total = (kg.train_set.size(1) + kg.validation_set.size(1) + kg.test_set.size(1))
        assert total == 16


class TestEdgeManipulation:
    def test_remove_duplicate_triplets(self):
        rows = [
            {"head": "n0", "tail": "n1", "edge": "E1"},
            {"head": "n0", "tail": "n1", "edge": "E1"},  # duplicate
            {"head": "n1", "tail": "n0", "edge": "E1"},  # reverse pair: same sorted pair
            {"head": "n0", "tail": "n2", "edge": "E2"},
            {"head": "n0", "tail": "n2", "edge": "E2"},  # duplicate
        ]
        kg = KnowledgeGraph(dataframe=pd.DataFrame(rows))
        kg.generate_masks((1, 0, 0))
        kg.remove_duplicate_triplets()
        # The duplicate triplets are removed from the training set
        # (one triplet per unique head/tail pair per edge)
        assert kg.train_mask.sum().item() == 2
        # The triplets themselves are still present in the knowledge graph
        assert len(kg) == 5

    def test_add_reverse_edges(self, kg):
        kg.generate_masks((1, 0, 0))
        original_count = len(kg)
        reverse_list = kg.add_reverse_edges(undirected_edges=[0])
        # The reverse edge is appended after the existing edges (index 2)
        assert (0, 2) in reverse_list
        # New reverse edge type exists
        assert kg.edge_count == 3
        # Triplets added: for each E1 triplet, (A, E1_rev, B) and (B, E1, A)
        assert len(kg) > original_count
        assert ("Node", "E1_rev", "Node") in kg.triplet_types

    def test_get_pairs(self, kg):
        pairs = kg.get_pairs(0)
        assert pairs.shape == (2, 8)  # 8 triplets of edge type E1
        # Check first pair: (n0, n1)
        assert pairs[:, 0].tolist() == [0, 1]

    def test_get_pairs_with_split(self, kg):
        kg.generate_masks(split_proportions=(0.5, 0.25, 0.25))
        pairs = kg.get_pairs(0, split="train")
        assert pairs.shape[0] == 2
        expected = kg.train_mask & (kg.edge_indices == 0)
        assert pairs.shape[1] == expected.sum().item()

    def test_duplicates_identical_edges(self):
        # Two edges with exactly the same pairs
        rows = [
            {"head": f"n{i}", "tail": f"n{(i + 1) % 4}", "edge": "E1"} for i in range(4)
        ] + [
            {"head": f"n{i}", "tail": f"n{(i + 1) % 4}", "edge": "E2"} for i in range(4)
        ]
        kg = KnowledgeGraph(dataframe=pd.DataFrame(rows))
        duplicates, reverse_duplicates = kg.duplicates(0.8, 0.8)
        assert (0, 1) in duplicates

    def test_duplicates_reverse_edges(self):
        # E2 pairs are the reverse of E1 pairs
        rows = [
            {"head": f"n{i}", "tail": f"n{(i + 1) % 4}", "edge": "E1"} for i in range(4)
        ] + [
            {"head": f"n{(i + 1) % 4}", "tail": f"n{i}", "edge": "E2"} for i in range(4)
        ]
        kg = KnowledgeGraph(dataframe=pd.DataFrame(rows))
        duplicates, reverse_duplicates = kg.duplicates(0.8, 0.8)
        assert (0, 1) in reverse_duplicates

    def test_cartesian_product_edges(self):
        # E1 is a complete bipartite between {n0, n1} and {n2, n3}
        rows = [
            {"head": h, "tail": t, "edge": "E1"}
            for h in ["n0", "n1"]
            for t in ["n2", "n3"]
        ]
        # E2 is sparse: 2 triplets over a 2x2 node set
        rows.append({"head": "n0", "tail": "n2", "edge": "E2"})
        rows.append({"head": "n1", "tail": "n3", "edge": "E2"})
        kg = KnowledgeGraph(dataframe=pd.DataFrame(rows))
        selected = kg.cartesian_product_edges(theta=0.8)
        # 4 triplets / (2 heads * 2 tails) = 1.0 > 0.8
        assert 0 in selected
        # 2 triplets / (2 heads * 2 tails) = 0.5, not > 0.8
        assert 1 not in selected


class TestMetadataAndIdentity:
    def test_identity_default_is_node_id(self, hetero_kg):
        # Note: the property docstring says DataFrame, but it returns a Series
        # (a single metadata column).
        identity = hetero_kg.identity
        assert isinstance(identity, pd.Series)
        assert identity.tolist() == [f"n{i}" for i in range(8)]

    def test_set_identity_requires_metadata(self, kg):
        with pytest.raises(AssertionError):
            kg.set_identity("type")

    def test_set_identity_invalid_column(self, hetero_kg):
        with pytest.raises(AssertionError):
            hetero_kg.set_identity("nonexistent")

    def test_set_identity(self, hetero_kg):
        metadata = make_hetero_metadata()
        metadata["name"] = [f"name{i}" for i in range(8)]
        hetero_kg.add_metadata(metadata)
        hetero_kg.set_identity("name")
        assert hetero_kg.identity.tolist() == [f"name{i}" for i in range(8)]

    def test_add_metadata_merge(self, hetero_kg):
        extra = pd.DataFrame({
            "id": [f"n{i}" for i in range(8)],
            "color": ["red"] * 8,
        })
        hetero_kg.add_metadata(extra)
        assert "color" in hetero_kg.metadata.columns

    def test_get_dataframe(self, kg):
        dataframe = kg.get_dataframe()
        assert list(dataframe.columns) == ["head", "tail", "edge"]
        assert len(dataframe) == 16

    def test_get_dataframe_with_splits(self, kg):
        kg.generate_masks(split_proportions=(0.5, 0.25, 0.25))
        dataframe = kg.get_dataframe(include_splits=True)
        assert "split" in dataframe.columns
        assert set(dataframe["split"].unique()) == {"train", "validation", "test"}


class TestTripletModification:
    def test_delete_triplets(self, kg):
        kg.generate_masks((1, 0, 0))
        original = len(kg)
        kg.delete_triplets([0, 1])
        assert len(kg) == original - 2

    def test_remove_triplets_from_training(self, kg):
        kg.generate_masks(split_proportions=(0.5, 0.25, 0.25))
        train_before = kg.train_mask.sum().item()
        # Remove two triplets that are actually in the training split
        to_remove = kg.train_mask.nonzero(as_tuple=False)[:, 0][:2].tolist()
        kg.remove_triplets_from_training(to_remove)
        assert kg.train_mask.sum().item() == train_before - 2
        assert len(kg) == 16  # triplets still exist in the KG

    def test_add_triplets(self, kg):
        kg.generate_masks((1, 0, 0))
        new_triplets = torch.tensor([
            [0, 2, 0, 0],
            [1, 3, 1, 1],
        ]).T
        original = len(kg)
        kg.add_triplets(new_triplets, split="train")
        assert len(kg) == original + 2
        assert kg.train_mask[-2:].sum().item() == 2

    def test_add_triplets_invalid_shape(self, kg):
        with pytest.raises(AssertionError):
            kg.add_triplets(torch.randn(3, 4))

    def test_add_triplets_unknown_node(self, kg):
        with pytest.raises(ValueError):
            kg.add_triplets(torch.tensor([[0, 99, 0, 0]]).T)


class TestEncoderInput:
    def test_get_encoder_input(self, embedded_kg):
        kg = embedded_kg
        input = kg.get_encoder_input(seed_nodes=torch.tensor([0, 1]), hop_count=1)
        assert "Node" in input.x_dict
        # Each node has exactly two incoming edges (one per relation), so one
        # hop from the two seeds covers at most the seeds plus their two
        # in-neighbours each: `k_hop_subgraph` collects the in-neighborhood,
        # which here is {0, 1} U {7, 5} (into 0) U {6, 0} (into 1) = 5 nodes.
        assert input.x_dict["Node"].shape[0] == 5

    def test_get_encoder_input_requires_embeddings(self, kg):
        with pytest.raises((AssertionError, AttributeError, IndexError)):
            kg.get_encoder_input(seed_nodes=torch.tensor([0]), hop_count=1)

    def test_get_encoder_input_with_mask(self, embedded_kg):
        kg = embedded_kg
        mask = torch.zeros(16, dtype=torch.bool)
        mask[0] = True  # only triplet (n0, n1, E1)
        input = kg.get_encoder_input(seed_nodes=torch.tensor([0]), hop_count=1, mask=mask)
        assert "Node" in input.x_dict

    def test_get_encoder_input_invalid_sampling(self, embedded_kg):
        with pytest.raises(ValueError, match="sampling strategy"):
            embedded_kg.get_encoder_input(seed_nodes=torch.tensor([0]), hop_count=1, sampling="bogus")

    def test_get_encoder_input_neighbor(self, embedded_kg):
        kg = embedded_kg
        input = kg.get_encoder_input(seed_nodes=torch.tensor([0, 1]), hop_count=1, sampling="neighbor", neighbor_fanout=2)
        # Bounded: the two seeds plus at most `neighbor_fanout` new neighbors each (with overlap).
        n_nodes = input.x_dict["Node"].shape[0]
        assert 2 <= n_nodes <= 2 + 2 * 2
        # Neighbor sampling always keeps the seeds in the boundary.
        assert set(input.node_mapping["Node"].tolist()) >= {0, 1}
        # Every sampled edge endpoint stays inside the subgraph.
        for edge_list in input.edge_index.values():
            assert edge_list.max() < n_nodes

    def test_get_encoder_input_neighbor_two_hops(self, embedded_kg):
        kg = embedded_kg
        input = kg.get_encoder_input(seed_nodes=torch.tensor([0]), hop_count=2, sampling="neighbor", neighbor_fanout=2)
        n_nodes = input.x_dict["Node"].shape[0]
        assert 1 <= n_nodes <= 1 + 2 + 4
        for edge_list in input.edge_index.values():
            assert edge_list.max() < n_nodes

    def test_get_encoder_input_neighbor_mask_leakage(self, embedded_kg):
        kg = embedded_kg
        mask = torch.zeros(16, dtype=torch.bool)
        mask[0] = True  # only triplet (n0, n1, E1) is visible
        input = kg.get_encoder_input(seed_nodes=torch.tensor([0]), hop_count=2, sampling="neighbor", neighbor_fanout=8, mask=mask)
        # No node outside the visible triplet may enter the subgraph.
        assert set(input.node_mapping["Node"].tolist()) <= {0, 1}
        # And the only sampled (non-self) edge is the visible triplet itself.
        real_edges = [edge_list for key, edge_list in input.edge_index.items() if key != ("Node", "self", "Node")]
        assert len(real_edges) == 1
        assert real_edges[0].shape == (2, 1)

    def test_neighbor_sample_frontier_not_identity(self, embedded_kg):
        """Seeds with non-contiguous, non-zero node ids only yield edges of the graph."""
        kg = embedded_kg
        csr = kg._build_sample_csr(kg.graphindices)

        for _ in range(50):
            eid, boundary = kg._neighbor_sample(torch.tensor([3, 5]), [2, 2], csr)
            assert eid.unique().numel() == eid.numel()
            assert ((eid >= 0) & (eid < 16)).all()
            assert len(boundary) >= 2

    def test_neighbor_sample_bounded_and_valid(self, embedded_kg):
        kg = embedded_kg
        mask = torch.ones(16, dtype=torch.bool)
        graphindices = kg.graphindices[:, mask]
        csr = kg._build_sample_csr(graphindices)
        eid, boundary = kg._neighbor_sample(torch.tensor([0, 1]), [2, 2], csr)
        # The seeds are always kept in the boundary.
        assert set(boundary.tolist()) >= {0, 1}
        # The boundary is bounded: seeds + seeds*fanout + (seeds*fanout)*fanout (with overlap).
        assert boundary.numel() <= 2 + 2 * 2 + 2 * 2 * 2
        # Each sampled triplet appears once, and its endpoints are inside the boundary.
        assert eid.unique().numel() == eid.numel()
        src, dst = graphindices[0, eid], graphindices[1, eid]
        assert set(src.tolist()) | set(dst.tolist()) <= set(boundary.tolist())

    def test_neighbor_sample_reaches_in_neighbors(self, embedded_kg):
        kg = embedded_kg
        mask = torch.zeros(16, dtype=torch.bool)
        mask[0] = True  # only triplet (n0, n1, E1)
        csr = kg._build_sample_csr(kg.graphindices[:, mask])
        # Seeding on the tail must reach the head through the in-adjacency.
        eid, boundary = kg._neighbor_sample(torch.tensor([1]), [1], csr)
        assert set(boundary.tolist()) == {0, 1}
        assert eid.tolist() == [0]

    def test_neighbor_sample_fanout_bound_per_node(self, embedded_kg):
        # Node 0 has 4 incident triplets (2 out, 2 in): with a fanout of 2, a single hop
        # samples exactly 2 of them, without replacement.
        kg = embedded_kg
        csr = kg._build_sample_csr(kg.graphindices)
        degree = int(((kg.graphindices[0] == 0) | (kg.graphindices[1] == 0)).sum())
        assert degree > 2
        for _ in range(20):
            eid, _ = kg._neighbor_sample(torch.tensor([0]), [2], csr)
            assert eid.numel() == 2

    def test_get_encoder_input_neighbor_encoder_forward(self, embedded_kg):
        from kgate.encoders import GATEncoder

        kg = embedded_kg
        input = kg.get_encoder_input(seed_nodes=torch.tensor([0, 1, 2]), hop_count=1, sampling="neighbor", neighbor_fanout=2)

        encoder = GATEncoder(list(kg.triplet_types),
                            embedding_dimensions = 4,
                            gat_layer_count = 1,
                            device = "cpu")
        out = encoder(input.x_dict, input.edge_index)

        assert out["Node"].shape[0] == input.x_dict["Node"].shape[0]
        assert torch.isfinite(out["Node"]).all()

        # Gradients flow through the sampled subgraph.
        out["Node"].sum().backward()
        assert any(param.grad is not None and param.grad.abs().sum() > 0 for param in encoder.parameters())


class TestCleaning:
    def test_flatten_embeddings(self, embedded_kg):
        embeddings = embedded_kg.flatten_embeddings()
        assert embeddings.shape == (8, 4)

    def test_clean_removes_self_loop_edge_type(self, embedded_kg):
        kg = embedded_kg
        # Simulate an added self-loop triplet type
        kg.triplet_types.append(("Node", "self", "Node"))
        kg.clean()
        assert ("Node", "self", "Node") not in kg.triplet_types


class TestSanityCheck:
    def _checks(self, kg):
        return {issue["check"] for issue in kg.sanity_check()}

    def test_consistent_graph_has_no_issues(self, kg):
        assert kg.sanity_check() == []

    def test_consistent_hetero_graph_has_no_issues(self, hetero_kg):
        assert hetero_kg.sanity_check() == []

    def test_consistent_graph_with_masks_has_no_issues(self, embedded_kg):
        assert embedded_kg.sanity_check() == []

    def test_detects_duplicate_node_index(self, kg):
        kg.node_to_index["n0"] = 7  # n7 already uses index 7
        checks = self._checks(kg)
        assert "node_to_index.unique" in checks

    def test_detects_non_contiguous_node_index(self, kg):
        # Removing an identifier leaves a hole in the index range
        del kg.node_to_index["n3"]
        checks = self._checks(kg)
        assert "node_to_index.contiguous" in checks

    def test_detects_unknown_node_in_graphindices(self, kg):
        kg.graphindices[0, 0] = kg.node_count  # out-of-range head index
        checks = self._checks(kg)
        assert "graphindices.nodes_known" in checks

    def test_detects_unknown_tail_in_graphindices(self, kg):
        kg.graphindices[1, 0] = kg.node_count + 5
        checks = self._checks(kg)
        assert "graphindices.nodes_known" in checks

    def test_detects_unknown_edge_in_graphindices(self, kg):
        kg.graphindices[2, 0] = kg.edge_count
        checks = self._checks(kg)
        assert "graphindices.edges_known" in checks

    def test_detects_unknown_triplet_type_in_graphindices(self, kg):
        kg.graphindices[3, 0] = len(kg.triplet_types)
        checks = self._checks(kg)
        assert "graphindices.triplet_types_known" in checks

    def test_detects_inconsistent_triplet_type(self, hetero_kg):
        # Triplet 0 is (A, E1, B) but claims to be triplet type 1 = (B, E2, A)
        hetero_kg.graphindices[3, 0] = 1
        checks = self._checks(hetero_kg)
        assert "triplet_types.consistency" in checks

    def test_detects_unregistered_triplet_type(self, hetero_kg):
        # (B, E2, A) is no longer registered, so triplet 4 can no longer be resolved
        del hetero_kg.triplet_type_to_index[(1, 1, 0)]
        checks = self._checks(hetero_kg)
        assert "triplet_types.consistency" in checks

    def test_detects_metadata_mismatch(self, hetero_kg):
        hetero_kg.metadata.loc[0, "id"] = "unknown_node"
        checks = self._checks(hetero_kg)
        assert "node_to_index.metadata_consistency" in checks

    def test_detects_broken_node_type_to_global(self, kg):
        kg.node_type_to_global["Node"] = kg.node_type_to_global["Node"][:-1]
        checks = self._checks(kg)
        assert "node_types.consistency" in checks

    def test_detects_overlapping_masks(self, embedded_kg):
        embedded_kg.train_mask[0] = True
        embedded_kg.test_mask[0] = True
        checks = self._checks(embedded_kg)
        assert "masks.exclusive" in checks

    def test_reported_issues_reference_offending_triplets(self, kg):
        kg.graphindices[0, 0] = kg.node_count
        issues = [issue for issue in kg.sanity_check() if issue["check"] == "graphindices.nodes_known"]
        assert issues
        # the offending triplet is quoted in the report, with the resolvable identifiers
        assert "column 0" in issues[0]["message"]
        assert "n1" in issues[0]["message"] and "E1" in issues[0]["message"]

    def test_raise_on_error(self, kg):
        kg.node_to_index["n0"] = 7
        with pytest.raises(ValueError, match="sanity check"):
            kg.sanity_check(raise_on_error=True)

    def test_sanity_check_is_read_only(self, kg):
        # The check must not modify the knowledge graph, not even a broken one
        kg.node_to_index["n0"] = 7  # intentional corruption
        snapshot = {
            "node_to_index": kg.node_to_index.copy(),
            "edge_to_index": kg.edge_to_index.copy(),
            "graphindices": kg.graphindices.clone(),
            "triplet_types": kg.triplet_types.copy(),
            "triplet_type_to_index": kg.triplet_type_to_index.copy(),
            "node_types": kg.node_types.clone(),
        }
        kg.sanity_check()
        assert kg.node_to_index == snapshot["node_to_index"]
        assert kg.edge_to_index == snapshot["edge_to_index"]
        torch.testing.assert_close(kg.graphindices, snapshot["graphindices"])
        assert kg.triplet_types == snapshot["triplet_types"]
        assert kg.triplet_type_to_index == snapshot["triplet_type_to_index"]
        torch.testing.assert_close(kg.node_types, snapshot["node_types"])
