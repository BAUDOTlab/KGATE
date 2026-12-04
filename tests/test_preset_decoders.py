"""Tests for the decoder changes made to match the presets (TransR, RESCAL, ConvE)."""
import pytest
import torch

from kgate.config import Configuration
from kgate.decoders import TransR, RESCAL, ConvE, DistMult
from kgate.modules import initialize_loss
from kgate.normalizers import l2_normalize


def make_transr(**kwargs):
    return TransR(node_count = 4, edge_count = 2, node_embedding_dimensions = 3,
                  edge_embedding_dimensions = 3, device = torch.device("cpu"), **kwargs)


class TestTransR:
    def test_l1_dissimilarity(self):
        torch.manual_seed(0)
        decoder = make_transr(dissimilarity_type = "L1")
        h, t, e = torch.randn(4, 3), torch.randn(4, 3), torch.randn(4, 3)
        edge_indices = torch.tensor([0, 1, 0, 1])
        matrices = decoder.projection_matrix[edge_indices].view(4, 3, 3)

        scores = decoder.score(head_embeddings = h, tail_embeddings = t, edge_embeddings = e, edge_indices = edge_indices)

        expected = - ((matrices @ h.unsqueeze(2)).squeeze(2) + e - (matrices @ t.unsqueeze(2)).squeeze(2)).abs().sum(dim = 1)
        assert torch.allclose(scores, expected, atol = 1e-5)

    def test_invalid_dissimilarity(self):
        with pytest.raises(ValueError):
            make_transr(dissimilarity_type = "torus_L1")

    def test_projection_normalization(self):
        decoder = make_transr(projection_normalization = l2_normalize)
        projected = decoder.project(torch.randn(4, 3) * 10, decoder.projection_matrix[torch.tensor([0, 1, 0, 1])].view(4, 3, 3))
        assert torch.allclose(projected.norm(dim = 1), torch.ones(4), atol = 1e-5)

    def test_no_projection_normalization_by_default(self):
        decoder = make_transr()
        assert decoder.projection_normalization is None


class TestRESCAL:
    def make_decoder(self):
        torch.manual_seed(0)
        return RESCAL(node_count = 4, edge_count = 2, embedding_dimensions = 3, device = torch.device("cpu"))

    def test_edge_matrices_are_trained(self):
        decoder = self.make_decoder()
        scores = decoder.score(head_embeddings = torch.randn(4, 3), tail_embeddings = torch.randn(4, 3),
                               edge_indices = torch.tensor([0, 1, 0, 1]))
        scores.sum().backward()
        assert decoder.edge_embeddings_matrix.grad is not None
        assert decoder.edge_embeddings_matrix.grad.abs().sum() > 0

    def test_reconstruction_loss(self):
        decoder = self.make_decoder()
        positive, negative = torch.tensor([1.0, 0.5]), torch.tensor([0.0, 2.0])
        # Squared errors: positives (0, 0.25), negatives (0, 4)
        assert torch.isclose(decoder.reconstruction_loss(positive, negative), torch.tensor(0.5 * 4.25))
        assert torch.isclose(decoder.reconstruction_loss(positive, negative, reduction = "mean"), torch.tensor(0.5 * 4.25 / 4))
        with pytest.raises(ValueError):
            decoder.reconstruction_loss(positive, negative, reduction = "max")

    def test_reconstruction_loss_from_configuration(self):
        decoder = self.make_decoder()
        configuration = Configuration(config_dict = {"model": {"decoder": {"name": "RESCAL"}}})
        assert configuration.loss.name == "Reconstruction"

        loss = initialize_loss(configuration.loss, decoder = decoder)
        positive, negative = torch.tensor([1.0, 0.5]), torch.tensor([0.0, 2.0])
        assert torch.isclose(loss(positive, negative), decoder.reconstruction_loss(positive, negative, reduction = "sum"))

    def test_reconstruction_loss_requires_rescal(self):
        configuration = Configuration(config_dict = {"model": {"loss": {"name": "Reconstruction"}}})
        with pytest.raises(ValueError, match = "RESCAL"):
            initialize_loss(configuration.loss, decoder = DistMult(embedding_dimensions = 3, node_count = 4, edge_count = 2))
        with pytest.raises(ValueError, match = "RESCAL"):
            initialize_loss(configuration.loss)


class TestConvE:
    def test_default_reshape(self):
        decoder = ConvE(node_count = 4, edge_count = 2, embedding_dimensions = 200, filter_count = 2)
        assert decoder.first_embedding_shape * decoder.second_embedding_shape == 200
