"""
Tests for kgate.inference (Inference_KG, EdgeInference, NodeInference).
"""

import pytest
import torch
import torch.nn as nn

from kgate.decoders import TransE
from kgate.encoders import GATEncoder
from kgate.inference import EdgeInference, Inference_KG, NodeInference


def _make_encoder():
    return GATEncoder(
        edge_types=[("Node", "E1", "Node"), ("Node", "E2", "Node")],
        embedding_dimensions=4,
        gat_layer_count=2,
        device="cpu",
    )


class TestInferenceKG:
    def test_init_stores_tensors(self):
        first = torch.tensor([0, 1])
        second = torch.tensor([2, 3])
        dataset = Inference_KG(first, second)
        assert torch.equal(dataset.first_tensor_index, first)
        assert torch.equal(dataset.second_tensor_index, second)

    def test_len_and_getitem(self):
        dataset = Inference_KG(torch.tensor([0, 1, 2]), torch.tensor([3, 4, 5]))
        assert len(dataset) == 3
        assert dataset[0] == (0, 3)
        assert dataset[2] == (2, 5)

    def test_size_mismatch_raises(self):
        with pytest.raises(AssertionError, match="same size"):
            Inference_KG(torch.tensor([0, 1]), torch.tensor([0]))

    def test_is_a_torch_dataset(self):
        dataset = Inference_KG(torch.tensor([0]), torch.tensor([1]))
        assert isinstance(dataset, torch.utils.data.Dataset)


class TestEdgeInference:
    def test_init(self, kg):
        inference = EdgeInference(kg)
        assert inference.knowledge_graph is kg

    def test_evaluate_without_encoder(self, kg):
        node_embeddings = nn.ParameterList([nn.Parameter(torch.randn(8, 4))])
        edge_embeddings = nn.Parameter(torch.randn(2, 4))
        inference = EdgeInference(kg)
        predictions, scores = inference.evaluate(
            torch.tensor([0, 1]),
            torch.tensor([2, 3]),
            top_k=2,
            batch_size=2,
            encoder=None,
            decoder=TransE(),
            node_embeddings=node_embeddings,
            edge_embeddings=edge_embeddings,
            verbose=False,
        )
        assert predictions.shape == (2, 2)
        assert scores.shape == (2, 2)
        assert predictions.dtype == torch.long
        assert scores.dtype == torch.float
        # Valid edge indices, ranked from best to worst score
        assert ((predictions >= 0) & (predictions < kg.edge_count)).all()
        assert (scores[:, 0] >= scores[:, 1]).all()

    def test_evaluate_with_encoder(self, kg):
        torch.manual_seed(0)
        encoder = _make_encoder()
        node_embeddings = nn.ParameterList([nn.Parameter(torch.randn(8, 4))])
        edge_embeddings = nn.Parameter(torch.randn(2, 4))
        # The encoder path reads the embeddings from the knowledge graph itself.
        kg.embeddings = node_embeddings, edge_embeddings
        inference = EdgeInference(kg)
        predictions, scores = inference.evaluate(
            torch.tensor([0, 1]),
            torch.tensor([2, 3]),
            top_k=2,
            batch_size=2,
            encoder=encoder,
            decoder=TransE(),
            node_embeddings=node_embeddings,
            edge_embeddings=edge_embeddings,
            verbose=False,
        )
        assert predictions.shape == (2, 2)
        assert scores.shape == (2, 2)
        assert ((predictions >= 0) & (predictions < kg.edge_count)).all()
        assert (scores[:, 0] >= scores[:, 1]).all()

    def test_evaluate_hetero_kg(self, hetero_kg):
        # Two node types: the node embeddings must be flattened over all types,
        # so that global node indices and the node candidates work.
        kg = hetero_kg
        kg.generate_masks(split_proportions=(0.5, 0.25, 0.25), sizes=(4, 2, 2))
        node_embeddings = nn.ParameterList(
            nn.Parameter(torch.randn(len(ids), 4)) for ids in kg.node_type_to_global.values()
        )
        edge_embeddings = nn.Parameter(torch.randn(kg.edge_count, 4))
        inference = EdgeInference(kg)
        predictions, scores = inference.evaluate(
            torch.tensor([0, 1]),
            torch.tensor([4, 5]),
            top_k=2,
            batch_size=2,
            encoder=None,
            decoder=TransE(),
            node_embeddings=node_embeddings,
            edge_embeddings=edge_embeddings,
            verbose=False,
        )
        assert predictions.shape == (2, 2)
        assert scores.shape == (2, 2)
        assert ((predictions >= 0) & (predictions < kg.edge_count)).all()

    def test_top_k_larger_than_edge_count_raises(self, kg):
        node_embeddings = nn.ParameterList([nn.Parameter(torch.randn(8, 4))])
        edge_embeddings = nn.Parameter(torch.randn(2, 4))
        inference = EdgeInference(kg)
        with pytest.raises(AssertionError, match="top_k"):
            inference.evaluate(
                torch.tensor([0, 1]),
                torch.tensor([2, 3]),
                top_k=3,
                batch_size=2,
                encoder=None,
                decoder=TransE(),
                node_embeddings=node_embeddings,
                edge_embeddings=edge_embeddings,
                verbose=False,
            )


class TestNodeInference:
    def test_init(self, kg):
        inference = NodeInference(kg)
        assert inference.knowledge_graph is kg

    def test_evaluate_missing_tail_without_encoder(self, kg):
        node_embeddings = nn.ParameterList([nn.Parameter(torch.randn(8, 4))])
        edge_embeddings = nn.Parameter(torch.randn(2, 4))
        inference = NodeInference(kg)
        predictions, scores = inference.evaluate(
            torch.tensor([0, 1]),
            torch.tensor([0, 1]),
            top_k=2,
            missing_triplet_part="tail",
            batch_size=2,
            encoder=None,
            decoder=TransE(),
            node_embeddings=node_embeddings,
            edge_embeddings=edge_embeddings,
            verbose=False,
        )
        assert predictions.shape == (2, 2)
        assert scores.shape == (2, 2)
        assert predictions.dtype == torch.long
        assert scores.dtype == torch.float
        # Valid node indices, ranked from best to worst score
        assert ((predictions >= 0) & (predictions < kg.node_count)).all()
        assert (scores[:, 0] >= scores[:, 1]).all()

    def test_evaluate_missing_head_without_encoder(self, kg):
        node_embeddings = nn.ParameterList([nn.Parameter(torch.randn(8, 4))])
        edge_embeddings = nn.Parameter(torch.randn(2, 4))
        inference = NodeInference(kg)
        predictions, scores = inference.evaluate(
            torch.tensor([2, 3]),
            torch.tensor([0, 1]),
            top_k=2,
            missing_triplet_part="head",
            batch_size=2,
            encoder=None,
            decoder=TransE(),
            node_embeddings=node_embeddings,
            edge_embeddings=edge_embeddings,
            verbose=False,
        )
        assert predictions.shape == (2, 2)
        assert scores.shape == (2, 2)
        assert ((predictions >= 0) & (predictions < kg.node_count)).all()
        assert (scores[:, 0] >= scores[:, 1]).all()

    def test_evaluate_with_encoder(self, kg):
        torch.manual_seed(0)
        encoder = _make_encoder()
        node_embeddings = nn.ParameterList([nn.Parameter(torch.randn(8, 4))])
        edge_embeddings = nn.Parameter(torch.randn(2, 4))
        # The encoder path reads the embeddings from the knowledge graph itself.
        kg.embeddings = node_embeddings, edge_embeddings
        inference = NodeInference(kg)
        predictions, scores = inference.evaluate(
            torch.tensor([0, 1]),
            torch.tensor([0, 1]),
            top_k=2,
            missing_triplet_part="tail",
            batch_size=2,
            encoder=encoder,
            decoder=TransE(),
            node_embeddings=node_embeddings,
            edge_embeddings=edge_embeddings,
            verbose=False,
        )
        assert predictions.shape == (2, 2)
        assert scores.shape == (2, 2)
        assert ((predictions >= 0) & (predictions < kg.node_count)).all()
        assert (scores[:, 0] >= scores[:, 1]).all()

    def test_last_smaller_batch(self, kg):
        # A batch count that doesn't divide the input length: the last batch
        # is smaller and must still be written at the correct position.
        node_embeddings = nn.ParameterList([nn.Parameter(torch.randn(8, 4))])
        edge_embeddings = nn.Parameter(torch.randn(2, 4))
        inference = NodeInference(kg)
        predictions, scores = inference.evaluate(
            torch.tensor([0, 1, 2, 3, 4]),
            torch.tensor([0, 1, 0, 1, 0]),
            top_k=2,
            missing_triplet_part="tail",
            batch_size=2,
            encoder=None,
            decoder=TransE(),
            node_embeddings=node_embeddings,
            edge_embeddings=edge_embeddings,
            verbose=False,
        )
        assert predictions.shape == (5, 2)
        assert scores.shape == (5, 2)
        assert torch.isfinite(scores).all()


class TestInferenceConsistency:
    """Regression tests: the inference must agree with the decoder and the knowledge graph."""

    def test_encoder_embeds_every_candidate(self, kg):
        # Every node is a candidate, so every node must get its encoder embedding
        # (not only the nodes of the queries).
        torch.manual_seed(0)
        from kgate.inference import generate_inference_embeddings

        encoder = _make_encoder()
        node_embeddings = nn.ParameterList([nn.Parameter(torch.randn(8, 4))])
        edge_embeddings = nn.Parameter(torch.randn(2, 4))
        kg.embeddings = node_embeddings, edge_embeddings
        nodes, _ = generate_inference_embeddings(kg, encoder, node_embeddings, edge_embeddings, torch.device("cpu"))
        assert nodes.shape[0] == kg.node_count
        assert (nodes.abs().sum(dim=1) > 0).all()
        assert torch.allclose(nodes, kg.encode_all_nodes(encoder, mask=None))

    @pytest.mark.parametrize("missing", ["head", "tail"])
    def test_node_scores_match_decoder_and_filter_known(self, kg, missing):
        torch.manual_seed(0)
        node_embeddings = nn.ParameterList([nn.Parameter(torch.randn(8, 4))])
        edge_embeddings = nn.Parameter(torch.randn(2, 4))
        decoder = TransE()
        known_nodes, edges = torch.tensor([0, 3]), torch.tensor([0, 1])
        predictions, scores = NodeInference(kg).evaluate(
            known_nodes, edges, top_k=8, missing_triplet_part=missing, batch_size=1,
            encoder=None, decoder=decoder, node_embeddings=node_embeddings,
            edge_embeddings=edge_embeddings, verbose=False,
        )
        nodes, edge_table = node_embeddings[0].data, edge_embeddings.data
        graph = kg.graphindices
        for row, (known, edge) in enumerate(zip(known_nodes.tolist(), edges.tolist())):
            if missing == "tail":
                expected = decoder.inference_score(head_embeddings=nodes[[known]], tail_embeddings=nodes.unsqueeze(0),
                                                   edge_embeddings=edge_table[[edge]])[0]
                true = graph[1, (graph[0] == known) & (graph[2] == edge)]
            else:
                expected = decoder.inference_score(head_embeddings=nodes.unsqueeze(0), tail_embeddings=nodes[[known]],
                                                   edge_embeddings=edge_table[[edge]])[0]
                true = graph[0, (graph[1] == known) & (graph[2] == edge)]
            expected[true] = -float("inf")
            got = torch.full((8,), float("nan"))
            got[predictions[row]] = scores[row]
            assert torch.allclose(got, expected, equal_nan=False)

    def test_edge_inference_filters_known_edges(self, kg):
        torch.manual_seed(0)
        node_embeddings = nn.ParameterList([nn.Parameter(torch.randn(8, 4))])
        edge_embeddings = nn.Parameter(torch.randn(2, 4))
        # (n0, n1) is linked by E1 only: E1 must be filtered out and E2 kept.
        head, tail = kg.node_to_index["n0"], kg.node_to_index["n1"]
        predictions, scores = EdgeInference(kg).evaluate(
            torch.tensor([head]), torch.tensor([tail]), top_k=2, batch_size=1,
            encoder=None, decoder=TransE(), node_embeddings=node_embeddings,
            edge_embeddings=edge_embeddings, verbose=False,
        )
        assert predictions[0, 0].item() == kg.edge_to_index["E2"]
        assert torch.isinf(scores[0, 1]) and predictions[0, 1].item() == kg.edge_to_index["E1"]

    @pytest.mark.parametrize("missing", ["head", "tail"])
    def test_projection_decoder(self, kg, missing):
        # TransR indexes per-edge projections with the head, tail and edge indices of the batch.
        from kgate.decoders import TransR

        torch.manual_seed(0)
        node_embeddings = nn.ParameterList([nn.Parameter(torch.randn(8, 4))])
        edge_embeddings = nn.Parameter(torch.randn(2, 4))
        decoder = TransR(8, 2, 4, 4, torch.device("cpu"))
        predictions, scores = NodeInference(kg).evaluate(
            torch.tensor([0, 1]), torch.tensor([0, 1]), top_k=3, missing_triplet_part=missing, batch_size=2,
            encoder=None, decoder=decoder, node_embeddings=node_embeddings,
            edge_embeddings=edge_embeddings, verbose=False,
        )
        assert predictions.shape == (2, 3)
        assert torch.isfinite(scores).all()
        predictions, _ = EdgeInference(kg).evaluate(
            torch.tensor([0, 1]), torch.tensor([2, 3]), top_k=2, batch_size=2,
            encoder=None, decoder=decoder, node_embeddings=node_embeddings,
            edge_embeddings=edge_embeddings, verbose=False,
        )
        assert predictions.shape == (2, 2)

    def test_restores_training_mode(self, kg):
        encoder = _make_encoder()
        node_embeddings = nn.ParameterList([nn.Parameter(torch.randn(8, 4))])
        edge_embeddings = nn.Parameter(torch.randn(2, 4))
        kg.embeddings = node_embeddings, edge_embeddings
        encoder.train()
        EdgeInference(kg).evaluate(
            torch.tensor([0]), torch.tensor([1]), top_k=1, batch_size=1,
            encoder=encoder, decoder=TransE(), node_embeddings=node_embeddings,
            edge_embeddings=edge_embeddings, verbose=False,
        )
        assert encoder.training
