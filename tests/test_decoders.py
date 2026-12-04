"""
Tests for the KGATE decoders.

This file was rewritten to match the current decoder API (see
``src/kgate/decoders/``). The previous version tested an older API with
different constructor signatures (``node_count``/``edge_count`` for TransE,
positional ``score(head, tail, edge, h_norm=...)`` calls, ``get_embeddigs``
...).

All tests use minimal mock embeddings so they run quickly and without
out-of-memory issues.
"""

import pytest
import torch
import torch.nn as nn

from kgate.decoders import (
    TranslationalDecoder,
    BilinearDecoder,
    ConvolutionalDecoder,
    TransE,
    TransH,
    TransR,
    TransD,
    TorusE,
    RotatE,
    RESCAL,
    DistMult,
    ComplEx,
    ConvKB,
)


def make_embeddings(node_count=4, edge_count=2, dim=4):
    node_embeddings = nn.ParameterList(
        [nn.Parameter(torch.randn(node_count, dim))]
    )
    edge_embeddings = nn.Parameter(torch.randn(edge_count, dim))
    return node_embeddings, edge_embeddings


class TestInterfaces:
    def test_translational_interface_score_raises(self):
        decoder = TranslationalDecoder()
        with pytest.raises(NotImplementedError):
            decoder.score(head_embeddings=None, tail_embeddings=None,
                          edge_embeddings=None, head_indices=None,
                          tail_indices=None, edge_indices=None)

    def test_translational_get_embeddings_none(self):
        decoder = TranslationalDecoder()
        assert decoder.get_embeddings() is None

    def test_translational_inference_prepare_candidates_raises(self):
        decoder = TranslationalDecoder()
        with pytest.raises(NotImplementedError):
            decoder.inference_prepare_candidates(head_indices=None,
                                                 tail_indices=None,
                                                 edge_indices=None,
                                                 node_embeddings=None,
                                                 edge_embeddings=None)

    def test_bilinear_interface_score_raises(self):
        decoder = BilinearDecoder()
        with pytest.raises(NotImplementedError):
            decoder.score(head_embeddings=None, tail_embeddings=None,
                          edge_embeddings=None, head_indices=None,
                          tail_indices=None, edge_indices=None)

    def test_bilinear_inference_prepare_candidates_raises(self):
        decoder = BilinearDecoder()
        with pytest.raises(NotImplementedError):
            decoder.inference_prepare_candidates(head_indices=None,
                                                 tail_indices=None,
                                                 edge_indices=None,
                                                 node_embeddings=None,
                                                 edge_embeddings=None)

    def test_bilinear_inference_score_raises(self):
        decoder = BilinearDecoder()
        with pytest.raises(NotImplementedError):
            decoder.inference_score(head_embeddings=None,
                                    tail_embeddings=None,
                                    edge_embeddings=None)

    def test_convolutional_interface_score_raises(self):
        decoder = ConvolutionalDecoder()
        with pytest.raises(NotImplementedError):
            decoder.score(head_embeddings=None, tail_embeddings=None,
                          edge_embeddings=None, head_indices=None,
                          tail_indices=None, edge_indices=None)

    def test_convolutional_inference_prepare_candidates_raises(self):
        decoder = ConvolutionalDecoder()
        with pytest.raises(NotImplementedError):
            decoder.inference_prepare_candidates(head_indices=None,
                                                 tail_indices=None,
                                                 edge_indices=None,
                                                 node_embeddings=None,
                                                 edge_embeddings=None)

    def test_convolutional_inference_score_raises(self):
        decoder = ConvolutionalDecoder()
        with pytest.raises(NotImplementedError):
            decoder.inference_score(head_embeddings=None,
                                    tail_embeddings=None,
                                    edge_embeddings=None)


class TestTranslationalDecoders:
    def test_transE_L2_score_shape(self):
        decoder = TransE(dissimilarity_type="L2")
        h = torch.randn(5, 4)
        t = torch.randn(5, 4)
        e = torch.randn(5, 4)
        scores = decoder.score(head_embeddings=h, tail_embeddings=t, edge_embeddings=e)
        assert scores.shape == (5,)
        assert scores.dtype == torch.float32
        assert torch.isfinite(scores).all()

    def test_transE_L1_score_shape(self):
        decoder = TransE(dissimilarity_type="L1")
        h = torch.randn(3, 3)
        t = torch.randn(3, 3)
        e = torch.randn(3, 3)
        scores = decoder.score(head_embeddings=h, tail_embeddings=t, edge_embeddings=e)
        assert scores.shape == (3,)
        assert torch.isfinite(scores).all()

    def test_transE_zero_translation_scores_zero(self):
        decoder = TransE(dissimilarity_type="L2")
        h = torch.zeros(2, 3)
        t = torch.zeros(2, 3)
        e = torch.zeros(2, 3)
        scores = decoder.score(head_embeddings=h, tail_embeddings=t, edge_embeddings=e)
        assert scores.tolist() == [pytest.approx(0.0), pytest.approx(0.0)]

    def test_transE_unknown_dissimilarity_raises(self):
        with pytest.raises((ValueError, AssertionError)):
            TransE(dissimilarity_type="L3")

    def test_transE_get_embeddings_none(self):
        decoder = TransE(dissimilarity_type="L2")
        assert decoder.get_embeddings() is None

    def test_transE_normalize_parameters(self):
        decoder = TransE(dissimilarity_type="L2")
        node_embeddings, edge_embeddings = make_embeddings(node_count=3, edge_count=2, dim=3)
        new_nodes, new_edges = decoder.normalize_parameters(node_embeddings, edge_embeddings)
        assert len(new_nodes) == 1
        assert new_nodes[0].shape == (3, 3)
        assert new_edges.shape == (2, 3)

    def test_transH_init(self):
        decoder = TransH(embedding_dimensions=4, node_count=5, edge_count=2,
                         device=torch.device("cpu"))
        # One normal vector per edge
        assert decoder.normal_vector.shape == (2, 4)
        # Projections are allocated per (edge, node) pair
        assert decoder.projected_nodes.shape == (2, 5, 4)
        assert decoder.evaluated_projections is False

    def test_transH_score_shape(self):
        decoder = TransH(embedding_dimensions=3, node_count=4, edge_count=2,
                         device=torch.device("cpu"))
        h = torch.randn(4, 3)
        t = torch.randn(4, 3)
        e = torch.randn(4, 3)
        edge_indices = torch.tensor([0, 1, 0, 1])
        scores = decoder.score(head_embeddings=h, tail_embeddings=t,
                               edge_embeddings=e, edge_indices=edge_indices)
        assert scores.shape == (4,)
        assert torch.isfinite(scores).all()

    def test_transH_get_embeddings(self):
        decoder = TransH(embedding_dimensions=3, node_count=4, edge_count=2,
                         device=torch.device("cpu"))
        embeddings = decoder.get_embeddings()
        assert isinstance(embeddings, dict)

    def test_transR_init(self):
        decoder = TransR(node_count=5, edge_count=2,
                         node_embedding_dimensions=3, edge_embedding_dimensions=3,
                         device=torch.device("cpu"))
        assert decoder.node_count == 5
        assert decoder.edge_count == 2

    def test_transR_score_shape(self):
        decoder = TransR(node_count=4, edge_count=2,
                         node_embedding_dimensions=3, edge_embedding_dimensions=3,
                         device=torch.device("cpu"))
        h = torch.randn(4, 3)
        t = torch.randn(4, 3)
        e = torch.randn(4, 3)
        edge_indices = torch.tensor([0, 1, 0, 1])
        scores = decoder.score(head_embeddings=h, tail_embeddings=t,
                               edge_embeddings=e, edge_indices=edge_indices)
        assert scores.shape == (4,)
        assert torch.isfinite(scores).all()

    def test_transR_projection_matrix_shape(self):
        decoder = TransR(node_count=5, edge_count=2,
                         node_embedding_dimensions=3, edge_embedding_dimensions=3,
                         device=torch.device("cpu"))
        # One projection matrix per EDGE, of size dim x dim
        assert decoder.projection_matrix.shape == (2, 9)

    def test_transD_init(self):
        decoder = TransD(node_count=5, edge_count=2,
                         node_embedding_dimensions=3, edge_embedding_dimensions=3,
                         device=torch.device("cpu"))
        assert decoder.node_count == 5
        assert decoder.edge_count == 2

    def test_transD_score_shape(self):
        decoder = TransD(node_count=4, edge_count=2,
                         node_embedding_dimensions=3, edge_embedding_dimensions=3,
                         device=torch.device("cpu"))
        h = torch.randn(4, 3)
        t = torch.randn(4, 3)
        e = torch.randn(4, 3)
        head_indices = torch.tensor([0, 1, 2, 3])
        tail_indices = torch.tensor([1, 2, 3, 0])
        edge_indices = torch.tensor([0, 1, 0, 1])
        scores = decoder.score(head_embeddings=h, tail_embeddings=t,
                               edge_embeddings=e, head_indices=head_indices,
                               tail_indices=tail_indices,
                               edge_indices=edge_indices)
        assert scores.shape == (4,)
        assert torch.isfinite(scores).all()

    def test_torusE_score_shape(self):
        decoder = TorusE(dissimilarity_type="torus_L1")
        h = torch.randn(3, 4)
        t = torch.randn(3, 4)
        e = torch.randn(3, 4)
        scores = decoder.score(head_embeddings=h, tail_embeddings=t, edge_embeddings=e)
        assert scores.shape == (3,)
        assert torch.isfinite(scores).all()

    def test_torusE_L2(self):
        decoder = TorusE(dissimilarity_type="torus_L2")
        h = torch.randn(2, 3)
        t = torch.randn(2, 3)
        e = torch.randn(2, 3)
        scores = decoder.score(head_embeddings=h, tail_embeddings=t, edge_embeddings=e)
        assert scores.shape == (2,)

    def test_rotatE_init_and_score(self):
        # RotatE works on 2 * embedding_dimensions dimensions for nodes and edges.
        # With embedding_dimensions=2, node/edge embeddings have shape [batch, 4].
        decoder = RotatE(node_count=4, edge_count=2, embedding_dimensions=2,
                         device=torch.device("cpu"))
        h = torch.randn(3, 4)
        t = torch.randn(3, 4)
        e = torch.randn(3, 4)
        scores = decoder.score(head_embeddings=h, tail_embeddings=t, edge_embeddings=e)
        assert scores.shape == (3,)
        assert torch.isfinite(scores).all()

    def test_rotatE_sphere_init_and_score(self):
        decoder = RotatE(node_count=4, edge_count=2, embedding_dimensions=2,
                         device=torch.device("cpu"),
                         sphere_embeddings=True, alpha=0.0, beta=0.1)
        h = torch.randn(3, 4)
        t = torch.randn(3, 4)
        e = torch.randn(3, 4)
        head_indices = torch.randint(0, 4, (3,))
        tail_indices = torch.randint(0, 4, (3,))
        scores = decoder.score(head_embeddings=h, tail_embeddings=t,
                               edge_embeddings=e,
                               head_indices=head_indices,
                               tail_indices=tail_indices)
        assert scores.shape == (3,)
        assert torch.isfinite(scores).all()


class TestBilinearDecoders:
    def test_rescal_init_and_score(self):
        decoder = RESCAL(node_count=4, edge_count=2, embedding_dimensions=3,
                         device=torch.device("cpu"))
        h = torch.randn(4, 3)
        t = torch.randn(4, 3)
        edge_indices = torch.tensor([0, 1, 0, 1])
        scores = decoder.score(head_embeddings=h, tail_embeddings=t,
                               edge_indices=edge_indices)
        assert scores.shape == (4,)
        assert torch.isfinite(scores).all()

    def test_rescal_get_embeddings(self):
        decoder = RESCAL(node_count=4, edge_count=2, embedding_dimensions=3,
                         device=torch.device("cpu"))
        embeddings = decoder.get_embeddings()
        assert "edge_embeddings_matrix" in embeddings

    def test_distmult_init_and_score(self):
        decoder = DistMult(node_count=4, edge_count=2, embedding_dimensions=3)
        h = torch.randn(4, 3)
        t = torch.randn(4, 3)
        e = torch.randn(4, 3)
        scores = decoder.score(head_embeddings=h, tail_embeddings=t, edge_embeddings=e)
        assert scores.shape == (4,)
        assert torch.isfinite(scores).all()

    def test_distmult_score_manual_computation(self):
        torch.manual_seed(0)
        decoder = DistMult(node_count=4, edge_count=2, embedding_dimensions=3)
        h = torch.randn(2, 3)
        t = torch.randn(2, 3)
        e = torch.randn(2, 3)
        scores = decoder.score(head_embeddings=h, tail_embeddings=t, edge_embeddings=e)
        # The `score` method no longer normalizes its inputs: the row-wise L2
        # normalization used to be done here, and is now gathered in the
        # `Normalizer` module (see `kgate.normalizers`), applied by the
        # Architect between the encoder and the decoder step
        expected = (h * e * t).sum(dim=1)
        assert torch.allclose(scores, expected, atol=1e-5)

    def test_complex_init_and_score(self):
        decoder = ComplEx(embedding_dimensions=2)
        # ComplEx works on 2 * embedding_dimensions dimensions
        h = torch.randn(3, 4)
        t = torch.randn(3, 4)
        e = torch.randn(3, 4)
        scores = decoder.score(head_embeddings=h, tail_embeddings=t, edge_embeddings=e)
        assert scores.shape == (3,)
        assert torch.isfinite(scores).all()


class TestConvolutionalDecoders:
    def test_convkb_init(self):
        decoder = ConvKB(node_count=4, edge_count=2, embedding_dimensions=3,
                         filter_count=2)
        assert decoder.node_count == 4
        assert decoder.embedding_dimensions == 3

    def test_convkb_edge_count_attribute(self):
        decoder = ConvKB(node_count=4, edge_count=2, embedding_dimensions=3,
                         filter_count=2)
        assert decoder.edge_count == 2

    def test_convkb_score_shape(self):
        decoder = ConvKB(node_count=4, edge_count=2, embedding_dimensions=3,
                         filter_count=2)
        h = torch.randn(4, 3)
        t = torch.randn(4, 3)
        e = torch.randn(4, 3)
        scores = decoder.score(head_embeddings=h, tail_embeddings=t, edge_embeddings=e)
        assert scores.shape == (4,)
        assert torch.isfinite(scores).all()
        # The output is a softmax probability, hence in [0, 1]
        assert (scores >= 0).all() and (scores <= 1).all()


class TestTransHProjections:
    """TransH link prediction (cached projections) must agree with `score`."""

    def make(self):
        torch.manual_seed(0)
        decoder = TransH(embedding_dimensions=3, node_count=5, edge_count=2, device=torch.device("cpu"))
        decoder.normal_vector.data *= 3  # not unit norm: `score` normalizes it
        return decoder, torch.randn(5, 3), torch.randn(2, 3)

    def test_projections_match_score_projection(self):
        decoder, nodes, edges = self.make()
        decoder.evaluate_projections(nodes)
        assert decoder.evaluated_projections
        for edge in range(2):
            normal = nn.functional.normalize(decoder.normal_vector[edge:edge + 1], dim=1)
            expected = TransH.project(nodes, normal.expand(5, -1))
            assert torch.allclose(decoder.projected_nodes[edge], expected, atol=1e-6)

    @pytest.mark.parametrize("target", ["head", "tail", "edge"])
    def test_inference_scores_match_score(self, target):
        decoder, nodes, edges = self.make()
        heads, tails, rels = torch.tensor([0, 3]), torch.tensor([1, 4]), torch.tensor([1, 0])
        h, t, r, candidates = decoder.inference_prepare_candidates(
            node_embeddings=nodes, edge_embeddings=nn.Parameter(edges), head_indices=heads,
            tail_indices=tails, edge_indices=rels, node_inference=(target != "edge"))
        if target == "head":
            scores = decoder.inference_score(head_embeddings=candidates, tail_embeddings=t, edge_embeddings=r)
        elif target == "tail":
            scores = decoder.inference_score(head_embeddings=h, tail_embeddings=candidates, edge_embeddings=r)
        else:
            scores = decoder.inference_score(head_embeddings=h, tail_embeddings=t, edge_embeddings=candidates)

        candidate_count = 2 if target == "edge" else 5
        assert scores.shape == (2, candidate_count)
        for row in range(2):
            for c in range(candidate_count):
                hi, ti, ri = heads[row].item(), tails[row].item(), rels[row].item()
                if target == "head":
                    hi = c
                elif target == "tail":
                    ti = c
                else:
                    ri = c
                expected = decoder.score(head_embeddings=nodes[[hi]], tail_embeddings=nodes[[ti]],
                                         edge_embeddings=edges[[ri]], edge_indices=torch.tensor([ri]))
                assert torch.allclose(scores[row, c], expected[0], atol=1e-5)

    def test_normalize_parameters_keeps_parameter(self):
        decoder, nodes, edges = self.make()
        normal_vector = decoder.normal_vector
        decoder.normalize_parameters(nn.ParameterList([nn.Parameter(nodes)]), nn.Parameter(edges))
        assert decoder.normal_vector is normal_vector
        assert isinstance(decoder.normal_vector, nn.Parameter)
        assert torch.allclose(decoder.normal_vector.norm(dim=1), torch.ones(2))
