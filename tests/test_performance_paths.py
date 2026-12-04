"""
Tests for the fast evaluation and encoder paths:

- `KnownTripletIndex` / `filter_scores` (per-query filtering of known triplets);
- matrix-product scoring of the decoders (`decoders.scoring_utils`);
- full-graph encoder input and `KnowledgeGraph.encode_all_nodes`;
- the RGCN encoder;
- the link prediction evaluator (training-only message passing, score gap);
- the new configuration options (full graph threshold, RGCN bases, mixed precision).
"""

import pytest
import torch
import torch.nn as nn
from torch.utils.data import Subset

from kgate.config import Configuration
from kgate.decoders import DistMult, ComplEx, RESCAL, TransE
from kgate.decoders.scoring_utils import candidate_dot, candidate_distance, shared_candidates
import torch.nn.functional as F
from kgate.encoders import GCNEncoder, GATEncoder, RGCNEncoder
from kgate.evaluators import LinkPredictionEvaluator, best_other_score, resolve_subset, encoder_message_mask
from kgate.utils import filter_scores, KnownTripletIndex

from conftest import add_embeddings


def _brute_force_filter(scores, graphindices, missing, first, second, true):
    """Reference: filter, for each query separately, the answers of the matching known triplets."""
    filtered = scores.clone()
    for i in range(scores.shape[0]):
        for h, t, r in graphindices[:3].T.tolist():
            if missing == "tail" and (h, r) == (first[i], second[i]):
                answer = t
            elif missing == "head" and (t, r) == (first[i], second[i]):
                answer = h
            elif missing == "edge" and (h, t) == (first[i], second[i]):
                answer = r
            else:
                continue
            if true is None or answer != true[i]:
                filtered[i, answer] = -float("inf")
    return filtered


class TestKnownTripletIndex:
    @pytest.fixture
    def graphindices(self):
        torch.manual_seed(0)
        n_triplets = 200
        return torch.stack([torch.randint(0, 20, (n_triplets,)),
                            torch.randint(0, 20, (n_triplets,)),
                            torch.randint(0, 3, (n_triplets,)),
                            torch.zeros(n_triplets, dtype=torch.long)])

    @pytest.mark.parametrize("missing", ["head", "tail"])
    def test_matches_brute_force(self, graphindices, missing):
        batch = graphindices[:, torch.randint(0, graphindices.shape[1], (16,))]
        if missing == "tail":
            first, second, true = batch[0], batch[2], batch[1]
        else:
            first, second, true = batch[1], batch[2], batch[0]
        scores = torch.randn(16, 20)

        expected = _brute_force_filter(scores, graphindices, missing, first.tolist(), second.tolist(), true.tolist())
        filtered = filter_scores(scores, graphindices, missing, first, second, true)

        torch.testing.assert_close(filtered, expected)

    def test_edge_filtering_without_true_index(self, graphindices):
        batch = graphindices[:, :10]
        scores = torch.randn(10, 3)
        expected = _brute_force_filter(scores, graphindices, "edge", batch[0].tolist(), batch[1].tolist(), None)
        filtered = filter_scores(scores, graphindices, "edge", batch[0], batch[1], None)
        torch.testing.assert_close(filtered, expected)

    def test_queries_are_filtered_independently(self):
        # (0, r0, 1) and (2, r1, 3) are known. A batch with the queries (0, r1, ?) and (2, r0, ?)
        # shares heads and edges with the known triplets, but no (head, edge) pair: nothing
        # must be filtered (the former implementation filtered across the batch).
        graphindices = torch.tensor([[0, 2], [1, 3], [0, 1], [0, 0]])
        scores = torch.zeros(2, 4)
        filtered = filter_scores(scores, graphindices, "tail",
                                 first_index=torch.tensor([0, 2]),
                                 second_index=torch.tensor([1, 0]),
                                 true_index=torch.tensor([2, 2]))
        assert not torch.isinf(filtered).any()

    def test_prebuilt_index_and_in_place_filter(self, graphindices):
        index = KnownTripletIndex(graphindices)
        batch = graphindices[:, :8]
        scores = torch.randn(8, 20)
        expected = filter_scores(scores, graphindices, "tail", batch[0], batch[2], batch[1])
        index.filter_(scores, missing="tail", first_index=batch[0], second_index=batch[2], true_index=batch[1])
        torch.testing.assert_close(scores, expected)

    def test_unknown_indices_match_nothing(self, graphindices):
        index = KnownTripletIndex(graphindices)
        rows, answers = index.lookup("tail", torch.tensor([100, -1]), torch.tensor([0, 0]))
        assert rows.numel() == 0 and answers.numel() == 0


class TestScoringUtils:
    def test_shared_candidates_detection(self):
        table = torch.randn(5, 3)
        assert shared_candidates(table.unsqueeze(0).expand(4, -1, -1)) is not None
        assert shared_candidates(torch.randn(4, 5, 3)) is None

    @pytest.mark.parametrize("shared", [True, False])
    def test_candidate_dot(self, shared):
        query = torch.randn(4, 3)
        candidates = torch.randn(5, 3).unsqueeze(0).expand(4, -1, -1) if shared else torch.randn(4, 5, 3)
        torch.testing.assert_close(candidate_dot(query, candidates), (query.unsqueeze(1) * candidates).sum(2))

    @pytest.mark.parametrize("p", [1, 2])
    def test_candidate_distance(self, p):
        query = torch.randn(4, 3)
        candidates = torch.randn(5, 3).unsqueeze(0).expand(4, -1, -1)
        torch.testing.assert_close(candidate_distance(query, candidates, p), (query.unsqueeze(1) - candidates).norm(p=p, dim=2))


def _candidate_scores(decoder, nodes, edges, heads, tails, relations, **kwargs):
    """Tail and head scores of every candidate, computed with the training `score` method."""
    node_count = nodes.shape[0]
    tail_scores = torch.stack([decoder.score(head_embeddings=nodes[heads], tail_embeddings=nodes[torch.full_like(heads, c)],
                                             edge_embeddings=edges[relations], **kwargs) for c in range(node_count)], 1)
    head_scores = torch.stack([decoder.score(head_embeddings=nodes[torch.full_like(heads, c)], tail_embeddings=nodes[tails],
                                             edge_embeddings=edges[relations], **kwargs) for c in range(node_count)], 1)
    return tail_scores, head_scores


class TestDecoderInferenceScores:
    """`inference_score` must give, for every candidate, the same score as `score`."""

    @pytest.mark.parametrize("decoder,spaces", [(DistMult(10, 3, 6), 1), (ComplEx(6), 2), (TransE("L1"), 1), (TransE("L2"), 1)])
    def test_node_candidates_match_score(self, decoder, spaces):
        torch.manual_seed(0)
        nodes, edges = torch.randn(10, 6 * spaces), nn.Parameter(torch.randn(3, 6 * spaces))
        heads, tails, relations = torch.randint(0, 10, (4,)), torch.randint(0, 10, (4,)), torch.randint(0, 3, (4,))

        head_emb, tail_emb, edge_emb, candidates = decoder.inference_prepare_candidates(
            node_embeddings=nodes, edge_embeddings=edges, head_indices=heads, tail_indices=tails, edge_indices=relations)
        with torch.no_grad():
            tail_scores = decoder.inference_score(head_embeddings=head_emb, tail_embeddings=candidates, edge_embeddings=edge_emb)
            head_scores = decoder.inference_score(head_embeddings=candidates, tail_embeddings=tail_emb, edge_embeddings=edge_emb)
            expected_tail, expected_head = _candidate_scores(decoder, nodes, edges, heads, tails, relations)

        torch.testing.assert_close(tail_scores, expected_tail, atol=1e-5, rtol=1e-4)
        torch.testing.assert_close(head_scores, expected_head, atol=1e-5, rtol=1e-4)

    def test_rescal_node_candidates_match_score(self):
        torch.manual_seed(0)
        decoder = RESCAL(10, 3, 4, device=torch.device("cpu"))
        nodes = torch.randn(10, 4)
        heads, tails, relations = torch.randint(0, 10, (4,)), torch.randint(0, 10, (4,)), torch.randint(0, 3, (4,))
        head_emb, tail_emb, edge_emb, candidates = decoder.inference_prepare_candidates(
            node_embeddings=nodes, edge_embeddings=None, head_indices=heads, tail_indices=tails, edge_indices=relations)
        with torch.no_grad():
            tail_scores = decoder.inference_score(head_embeddings=head_emb, tail_embeddings=candidates, edge_embeddings=edge_emb)
            head_scores = decoder.inference_score(head_embeddings=candidates, tail_embeddings=tail_emb, edge_embeddings=edge_emb)
        matrices = decoder.edge_embeddings_matrix.data.view(-1, 4, 4)[relations]
        expected_tail = torch.einsum("bd,bde,ne->bn", nodes[heads], matrices, nodes)
        expected_head = torch.einsum("nd,bde,be->bn", nodes, matrices, nodes[tails])
        torch.testing.assert_close(tail_scores, expected_tail, atol=1e-5, rtol=1e-4)
        torch.testing.assert_close(head_scores, expected_head, atol=1e-5, rtol=1e-4)

    def test_translational_chunking_matches_single_pass(self, monkeypatch):
        import kgate.decoders.translational as translational
        torch.manual_seed(0)
        decoder = TransE("L1")
        head, edge = torch.randn(4, 6), torch.randn(4, 6)
        per_query = torch.randn(4, 10, 6)  # not a broadcast view: scored by the chunked path
        single_pass = decoder.inference_score(head_embeddings=head, tail_embeddings=per_query, edge_embeddings=edge)
        monkeypatch.setattr(translational, "INFERENCE_CHUNK_ELEMENTS", 4 * 6 * 3)  # chunks of 3 candidates
        chunked = decoder.inference_score(head_embeddings=head, tail_embeddings=per_query, edge_embeddings=edge)
        torch.testing.assert_close(chunked, single_pass)
        torch.testing.assert_close(single_pass, -(head + edge).unsqueeze(1).sub(per_query).norm(p=1, dim=2))


class TestBestOtherScore:
    def test_excludes_true_candidate(self):
        scores = torch.tensor([[3.0, 1.0, 2.0], [0.0, 5.0, 4.0]])
        torch.testing.assert_close(best_other_score(scores, torch.tensor([0, 2])), torch.tensor([2.0, 5.0]))

    def test_single_candidate(self):
        assert torch.isinf(best_other_score(torch.tensor([[1.0]]), torch.tensor([0]))).all()


class TestFullGraphEncoderInput:
    def test_full_graph_input_covers_every_node(self, embedded_kg):
        encoder_input = embedded_kg.get_full_graph_encoder_input(mask=embedded_kg.train_mask)
        assert encoder_input.full_graph and encoder_input.global_order
        assert sum(len(index) for index in encoder_input.node_mapping.values()) == embedded_kg.node_count
        real_edges = sum(edges.shape[1] for key, edges in encoder_input.edge_index.items() if key[1] != "self")
        assert real_edges == int(embedded_kg.train_mask.sum())
        # x_dict holds the embedding tables themselves (gradients flow directly to them)
        assert encoder_input.x_dict["Node"] is embedded_kg.node_embeddings[0]

    def test_full_sampling_option(self, embedded_kg):
        encoder_input = embedded_kg.get_encoder_input(seed_nodes=torch.tensor([0]), hop_count=2, sampling="full")
        assert encoder_input.full_graph

    def test_threshold_switches_to_full_graph(self, embedded_kg):
        mask = embedded_kg.train_mask
        below = embedded_kg.get_encoder_input(seed_nodes=torch.tensor([0]), hop_count=1, mask=mask, full_graph_threshold=1.0)
        assert not below.full_graph
        above = embedded_kg.get_encoder_input(seed_nodes=torch.tensor([0]), hop_count=1, mask=mask, full_graph_threshold=0.01)
        assert above.full_graph

    def test_encode_all_nodes_matches_khop_on_seeds(self, embedded_kg):
        torch.manual_seed(0)
        encoder = GCNEncoder([("Node", "E1", "Node"), ("Node", "E2", "Node")], 4, 2, device="cpu").eval()
        seeds = torch.tensor([0, 3, 5])
        encoder_input = embedded_kg.get_encoder_input(seed_nodes=seeds, hop_count=2)
        with torch.no_grad():
            output = encoder(encoder_input.x_dict, encoder_input.edge_index)
        all_nodes = embedded_kg.encode_all_nodes(encoder)
        positions = encoder_input.seed_mapping["Node"]
        torch.testing.assert_close(output["Node"][positions], all_nodes[encoder_input.node_mapping["Node"][positions]])

    def test_encode_all_nodes_respects_mask(self, embedded_kg):
        torch.manual_seed(0)
        encoder = GCNEncoder([("Node", "E1", "Node"), ("Node", "E2", "Node")], 4, 1, device="cpu").eval()
        with_all = embedded_kg.encode_all_nodes(encoder)
        with_train = embedded_kg.encode_all_nodes(encoder, mask=embedded_kg.train_mask)
        assert with_all.shape == with_train.shape == (embedded_kg.node_count, 4)
        assert not torch.allclose(with_all, with_train)

    def test_caches_are_not_pickled(self, embedded_kg):
        import pickle
        embedded_kg.get_full_graph_encoder_input(mask=embedded_kg.train_mask)
        assert "_encoder_graph_cache" in embedded_kg.__dict__
        restored = pickle.loads(pickle.dumps(embedded_kg))
        assert "_encoder_graph_cache" not in restored.__dict__


class TestRGCNEncoder:
    def _encoder(self, num_bases=None):
        torch.manual_seed(0)
        return RGCNEncoder([("A", "E1", "B"), ("B", "E2", "A")], 4, 2, num_bases=num_bases, device="cpu")

    def test_relations(self):
        encoder = self._encoder()
        assert encoder.relation_to_index == {"E1": 0, "E2": 1}
        assert encoder.layer_count == 2

    @pytest.mark.parametrize("num_bases", [None, 1])
    def test_forward_shapes_and_gradients(self, num_bases):
        encoder = self._encoder(num_bases)
        x_dict = {"A": torch.randn(3, 4, requires_grad=True), "B": torch.randn(2, 4, requires_grad=True)}
        edge_index_dict = {
            ("A", "E1", "B"): torch.tensor([[0, 1, 2], [0, 1, 1]]),
            ("B", "E2", "A"): torch.tensor([[0], [2]]),
            ("A", "self", "A"): torch.arange(3).repeat(2, 1),
            ("B", "self", "B"): torch.arange(2).repeat(2, 1),
        }
        output = encoder(x_dict, edge_index_dict)
        assert output["A"].shape == (3, 4) and output["B"].shape == (2, 4)
        (output["A"].sum() + output["B"].sum()).backward()
        assert x_dict["A"].grad is not None and x_dict["B"].grad is not None

    def test_messages_follow_relations(self):
        # Node B0 receives a message from A0 through E1: changing A0 changes B0, changing A1 does not.
        encoder = self._encoder().eval()
        edge_index_dict = {("A", "E1", "B"): torch.tensor([[0], [0]])}
        x_dict = {"A": torch.randn(2, 4), "B": torch.randn(1, 4)}
        reference = encoder(x_dict, edge_index_dict)["B"]
        changed_a1 = encoder({"A": torch.stack([x_dict["A"][0], torch.randn(4)]), "B": x_dict["B"]}, edge_index_dict)["B"]
        changed_a0 = encoder({"A": torch.stack([torch.randn(4), x_dict["A"][1]]), "B": x_dict["B"]}, edge_index_dict)["B"]
        torch.testing.assert_close(reference, changed_a1)
        assert not torch.allclose(reference, changed_a0)

    def test_wrong_input_dimensions(self):
        encoder = self._encoder()
        with pytest.raises(ValueError, match="expects input embeddings"):
            encoder({"A": torch.randn(3, 5), "B": torch.randn(2, 5)}, {})


def _interleaved_kg():
    """Two node types with interleaved global indices (rows are not in global order), 3 relations."""
    import pandas as pd
    from kgate.knowledgegraph import KnowledgeGraph
    generator = torch.Generator().manual_seed(0)
    heads = torch.randint(0, 12, (60,), generator=generator).tolist()
    tails = torch.randint(0, 12, (60,), generator=generator).tolist()
    edges = torch.randint(0, 3, (60,), generator=generator).tolist()
    frame = pd.DataFrame({"head": [f"n{h}" for h in heads], "tail": [f"n{t}" for t in tails],
                          "edge": [f"E{r}" for r in edges]}).drop_duplicates()
    metadata = pd.DataFrame({"id": [f"n{i}" for i in range(12)], "type": ["A" if i % 2 else "B" for i in range(12)]})
    kg = KnowledgeGraph(dataframe=frame, metadata=metadata)
    torch.manual_seed(0)
    kg.generate_masks(split_proportions=(0.6, 0.2, 0.2))
    add_embeddings(kg)
    return kg


def _present_triplet_types(kg):
    present = set(kg.graphindices[3].tolist())
    return [t for i, t in enumerate(kg.triplet_types) if i in present]


def _make_encoder(name, kg, layers=2, **kwargs):
    torch.manual_seed(0)
    cls = {"GCN": GCNEncoder, "GAT": GATEncoder, "RGCN": RGCNEncoder}[name]
    return cls(_present_triplet_types(kg), 4, layers, device="cpu", **kwargs).eval()


ENCODER_VARIANTS = [("GCN", {}), ("GCN", {"group_by": "relation"}), ("GAT", {}), ("GAT", {"group_by": "relation"}),
                    ("GCN", {"aggregation": "sum"}), ("RGCN", {})]


class TestHomogeneousEncoderInput:
    """The single edge list (built directly from `graphindices`) gives the same output as the per-type input."""

    @pytest.fixture
    def interleaved_kg(self):
        return _interleaved_kg()

    @staticmethod
    def _to_global(kg, encoder_input, encoder):
        output, global_index = encoder_input.run(encoder)
        if global_index is None:
            return output
        result = torch.full((kg.node_count, output.shape[1]), float("nan"))
        result[global_index] = output
        return result

    def test_layout_is_not_global_order(self, interleaved_kg):
        layout = interleaved_kg._homogeneous_layout(torch.device("cpu"))
        assert not layout["global_order"]
        assert torch.equal(layout["global_to_row"][layout["node_index"]], torch.arange(interleaved_kg.node_count))
        assert torch.equal(layout["node_type"], interleaved_kg.node_types[layout["node_index"]])

    @pytest.mark.parametrize("name,kwargs", ENCODER_VARIANTS)
    def test_full_graph(self, interleaved_kg, name, kwargs):
        encoder = _make_encoder(name, interleaved_kg, **kwargs)
        mask = interleaved_kg.train_mask
        hetero = interleaved_kg.get_full_graph_encoder_input(mask=mask)
        homogeneous = interleaved_kg.get_full_graph_encoder_input(mask=mask, homogeneous=True)
        assert homogeneous.homogeneous and homogeneous.x_dict is None
        assert homogeneous.homogeneous_edge_index.shape[1] == int(mask.sum())
        with torch.no_grad():
            torch.testing.assert_close(self._to_global(interleaved_kg, homogeneous, encoder),
                                       self._to_global(interleaved_kg, hetero, encoder))

    @pytest.mark.parametrize("name,kwargs", ENCODER_VARIANTS)
    def test_encode_all_nodes(self, interleaved_kg, name, kwargs):
        encoder = _make_encoder(name, interleaved_kg, **kwargs)
        with torch.no_grad():
            expected = self._to_global(interleaved_kg, interleaved_kg.get_full_graph_encoder_input(), encoder)
        torch.testing.assert_close(interleaved_kg.encode_all_nodes(encoder), expected)

    def _compare_on_seeds(self, kg, encoder, seeds, **kwargs):
        hetero = kg.get_encoder_input(seed_nodes=seeds, **kwargs)
        homogeneous = kg.get_encoder_input(seed_nodes=seeds, homogeneous=True, **kwargs)
        assert homogeneous.homogeneous
        with torch.no_grad():
            a = self._to_global(kg, homogeneous, encoder)[seeds]
            b = self._to_global(kg, hetero, encoder)[seeds]
        torch.testing.assert_close(a, b)

    @pytest.mark.parametrize("name,kwargs", ENCODER_VARIANTS)
    def test_khop(self, interleaved_kg, name, kwargs):
        encoder = _make_encoder(name, interleaved_kg, **kwargs)
        self._compare_on_seeds(interleaved_kg, encoder, torch.tensor([0, 3, 4]), hop_count=2, mask=interleaved_kg.train_mask)

    @pytest.mark.parametrize("name,kwargs", ENCODER_VARIANTS)
    def test_neighbor(self, interleaved_kg, monkeypatch, name, kwargs):
        pytest.importorskip("pyg_lib")
        encoder = _make_encoder(name, interleaved_kg, **kwargs)
        seeds = torch.tensor([1, 2, 7])
        # Fix one sample, so that both forms are built from the same subgraph
        sample = interleaved_kg._sample_neighbor_subgraph(seed_nodes=seeds, hop_count=2, mask=interleaved_kg.train_mask, neighbor_fanout=2)
        monkeypatch.setattr(interleaved_kg, "_sample_neighbor_subgraph", lambda **kwargs: sample)
        self._compare_on_seeds(interleaved_kg, encoder, seeds, hop_count=2, sampling="neighbor", neighbor_fanout=2)

    @pytest.mark.parametrize("name", ["GCN", "GAT", "RGCN"])
    def test_isolated_seed(self, interleaved_kg, name):
        encoder = _make_encoder(name, interleaved_kg)
        empty = torch.zeros(interleaved_kg.triplet_count, dtype=torch.bool)
        encoder_input = interleaved_kg.get_encoder_input(seed_nodes=torch.tensor([5]), hop_count=2, mask=empty, homogeneous=True)
        assert encoder_input.x.shape[0] == 1 and encoder_input.homogeneous_edge_index.shape[1] == 0
        with torch.no_grad():
            output, global_index = encoder_input.run(encoder)
        assert global_index.tolist() == [5] and torch.isfinite(output).all()

    @pytest.mark.parametrize("name", ["GCN", "GAT", "RGCN"])
    def test_unknown_triplet_type_raises(self, interleaved_kg, name):
        cls = {"GCN": GCNEncoder, "GAT": GATEncoder, "RGCN": RGCNEncoder}[name]
        encoder = cls([_present_triplet_types(interleaved_kg)[0]], 4, 1, device="cpu")
        with pytest.raises(KeyError, match="not known"):
            interleaved_kg.get_full_graph_encoder_input(homogeneous=True).run(encoder)

    def test_unknown_node_type_keeps_input(self):
        # A node type without any triplet type in the encoder only gets the residual connection
        encoder = GCNEncoder([("A", "E1", "B")], 4, 1, device="cpu")
        x = torch.randn(1, 4)
        output = encoder({"C": x}, {})["C"]
        torch.testing.assert_close(output, x)

    def test_gradients_reach_every_parameter(self, interleaved_kg):
        for name in ("GCN", "GAT"):
            encoder = _make_encoder(name, interleaved_kg).train()
            output, _ = interleaved_kg.get_full_graph_encoder_input(homogeneous=True).run(encoder)
            output.pow(2).sum().backward()
            for parameter_name, parameter in encoder.named_parameters():
                assert parameter.grad is not None and parameter.grad.abs().sum() > 0, (name, parameter_name)

    def test_buffers_not_in_checkpoint(self, interleaved_kg):
        state = _make_encoder("GCN", interleaved_kg).state_dict()
        assert not any(key.startswith(("group_", "self_group", "known_")) for key in state)


class TestHeteroGNN:
    def test_custom_heteroconv_encoder_gets_per_type_input(self, embedded_kg):
        from torch_geometric.nn import HeteroConv, SAGEConv
        from kgate.encoders import HeteroGNN

        class Custom(HeteroGNN):
            def __init__(self, edge_types):
                super().__init__(edge_types)
                self.layer_count = 1
                self.convolutions.append(HeteroConv({t: SAGEConv(4, 4) for t in self.edge_types}, aggr="mean"))

        encoder = Custom([("Node", "E1", "Node"), ("Node", "E2", "Node")])
        assert not encoder.homogeneous_input
        embeddings = embedded_kg.encode_all_nodes(encoder)
        assert embeddings.shape == (embedded_kg.node_count, 4) and torch.isfinite(embeddings).all()

    def test_initialize_encoder_uses_group_by(self, embedded_kg, small_config):
        from kgate.modules import initialize_encoder
        small_config.encoder.group_by = "relation"
        encoder = initialize_encoder(small_config.encoder, embedded_kg, 4, encoder_name="GCN", gnn_layers=1)
        assert encoder.group_by == "relation" and encoder.input_dimensions == 4


class TestFusedMatchesHeteroConv:
    """
    With `group_by = "triplet_type"`, the fused GCN / GAT are the model of the former encoders (a PyG
    `HeteroConv` of one `SAGEConv` / `GATv2Conv` per triplet type and self-loop type, mean of the
    convolutions, residual + LeakyReLU), and load their checkpoints.
    """

    @staticmethod
    def _reference(name, edge_types, layers):
        from torch_geometric.nn import HeteroConv, SAGEConv, GATv2Conv
        node_types = list(dict.fromkeys(n for t in edge_types for n in (t[0], t[2])))
        all_types = list(edge_types) + [(nt, "self", nt) for nt in node_types]
        make = (lambda: SAGEConv(4, 4)) if name == "GCN" else (lambda: GATv2Conv(4, 4, add_self_loops=False))
        torch.manual_seed(1)
        model = nn.Module()
        model.convolutions = nn.ModuleList(HeteroConv({t: make() for t in all_types}, aggr="mean") for _ in range(layers))
        for parameter in model.parameters():  # non-trivial biases and attention
            nn.init.uniform_(parameter, -0.5, 0.5)
        return model

    @staticmethod
    def _reference_forward(model, x_dict, edge_index_dict):
        for i, conv in enumerate(model.convolutions):
            residual = x_dict
            x_dict = conv(x_dict, edge_index_dict)
            x_dict = {k: v + residual[k] for k, v in x_dict.items()}
            if i < len(model.convolutions) - 1:
                x_dict = {k: F.leaky_relu(v) for k, v in x_dict.items()}
        return x_dict

    @pytest.mark.parametrize("name", ["GCN", "GAT"])
    def test_same_outputs_after_loading_old_checkpoint(self, name):
        kg = _interleaved_kg()
        encoder = _make_encoder(name, kg)
        reference = self._reference(name, _present_triplet_types(kg), 2)

        missing, unexpected = encoder.load_state_dict(reference.state_dict())
        assert not missing and not unexpected

        # Per-type input with every triplet type of the encoder (as in the full graph)
        encoder_input = kg.get_full_graph_encoder_input()
        with torch.no_grad():
            expected = self._reference_forward(reference, encoder_input.x_dict, encoder_input.edge_index)
            fused = encoder(encoder_input.x_dict, encoder_input.edge_index)
            homogeneous, global_index = kg.get_full_graph_encoder_input(homogeneous=True).run(encoder)
        for node_type in expected:
            torch.testing.assert_close(fused[node_type], expected[node_type])
            torch.testing.assert_close(homogeneous[global_index.argsort()][encoder_input.node_mapping[node_type]] if global_index is not None
                                       else homogeneous[encoder_input.node_mapping[node_type]], expected[node_type])

    def test_old_checkpoint_needs_triplet_type_grouping(self):
        kg = _interleaved_kg()
        reference = self._reference("GCN", _present_triplet_types(kg), 2)
        with pytest.raises(ValueError, match="group_by"):
            _make_encoder("GCN", kg, group_by="relation").load_state_dict(reference.state_dict())

    def test_relation_grouping_shares_weights(self):
        kg = _interleaved_kg()
        per_type = _make_encoder("GCN", kg)
        per_relation = _make_encoder("GCN", kg, group_by="relation")
        assert len(per_type.groups) == len(_present_triplet_types(kg))
        assert len(per_relation.groups) == len({t[1] for t in _present_triplet_types(kg)})
        assert per_relation.self_group_count == 1
        assert sum(p.numel() for p in per_relation.parameters()) < sum(p.numel() for p in per_type.parameters())


class TestLinkPredictionWithEncoder:
    def test_encoder_only_sees_training_triplets(self, embedded_kg):
        torch.manual_seed(0)
        encoder = GCNEncoder([("Node", "E1", "Node"), ("Node", "E2", "Node")], 4, 2, device="cpu").eval()
        evaluator = LinkPredictionEvaluator(embedded_kg.graphindices, embedding_dimensions=4)
        validation = Subset(embedded_kg, embedded_kg.validation_mask.nonzero(as_tuple=True)[0])
        evaluator.evaluate(batch_size=2, encoder=encoder, decoder=DistMult(8, 2, 4), evaluated_subset=validation,
                           node_embeddings=embedded_kg.node_embeddings, edge_embeddings=embedded_kg.edge_embeddings, verbose=False)
        expected = embedded_kg.encode_all_nodes(encoder, mask=embedded_kg.train_mask)
        torch.testing.assert_close(evaluator.evaluation_node_embeddings, expected)
        assert (evaluator.filtered_rank_true_tails <= evaluator.rank_true_tails).all()

    def test_link_prediction_with_complex(self, embedded_kg):
        # ComplEx (like RESCAL, RotatE, ConvKB and ConvE) has no chunking argument in its
        # `inference_score`: the evaluator must not pass one.
        node_embeddings = nn.ParameterList([nn.Parameter(torch.randn(8, 8))])
        edge_embeddings = nn.Parameter(torch.randn(2, 8))
        evaluator = LinkPredictionEvaluator(embedded_kg.graphindices, embedding_dimensions=4)
        validation = Subset(embedded_kg, embedded_kg.validation_mask.nonzero(as_tuple=True)[0])
        evaluator.evaluate(batch_size=2, encoder=None, decoder=ComplEx(4), evaluated_subset=validation,
                           node_embeddings=node_embeddings, edge_embeddings=edge_embeddings, verbose=False)
        assert evaluator.evaluated

    def test_resolve_nested_subset(self, embedded_kg):
        inner = Subset(embedded_kg, [5, 1, 7, 3])
        outer = Subset(inner, [2, 0])
        kg, indices = resolve_subset(outer)
        assert kg is embedded_kg and indices.tolist() == [7, 5]

    def test_message_mask_falls_back_without_split(self, kg):
        assert encoder_message_mask(kg) is None


class TestNewConfigurationOptions:
    def test_defaults(self, small_config):
        assert small_config.encoder.full_graph_threshold == pytest.approx(0.8)
        assert small_config.encoder.rgcn_num_bases is None
        assert small_config.training.mixed_precision is False

    def test_setters(self, small_config):
        small_config.encoder.full_graph_threshold = False
        assert small_config.encoder.full_graph_threshold is None
        small_config.encoder.full_graph_threshold = 0.5
        assert small_config.encoder.full_graph_threshold == 0.5
        small_config.encoder.subgraph_sampling = "full"
        assert small_config.encoder.subgraph_sampling == "full"
        small_config.encoder.rgcn_num_bases = 4
        assert small_config.encoder.rgcn_num_bases == 4
        assert small_config.encoder.group_by == "triplet_type"
        small_config.encoder.group_by = "relation"
        assert small_config.encoder.group_by == "relation"
        with pytest.raises(AssertionError):
            small_config.encoder.group_by = "node_type"
        small_config.training.mixed_precision = True
        assert small_config.training.mixed_precision is True
        with pytest.raises(AssertionError):
            small_config.encoder.full_graph_threshold = 1.5

    def test_rgcn_is_a_supported_encoder(self, small_config):
        small_config.encoder.name = "RGCN"
        assert small_config.encoder.name == "RGCN"
