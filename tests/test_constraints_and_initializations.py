"""
Tests for the Logistic loss, the random distributions of the initializer, the L2_max and unit_modulus
normalizer functions, and the decoder target of the normalizer and the regularizer.
"""
import math
import sys
import logging

import pytest
import torch
import torch.nn.functional as F

from kgate.config import Configuration
from kgate.decoders.translational import TransD, TransH, TransR
from kgate.initializers import RANDOM_DISTRIBUTIONS, Initializer
from kgate.loss import BinaryCrossEntropyLoss, LogisticLoss
from kgate.modules import initialize_loss, initialize_normalizer, initialize_regularizer, random_initializer
from kgate.normalizers import (Normalizer, decoder_embedding_parameters, l1_max_normalize, l2_max_normalize,
                               resolve_parameter_targets, unit_modulus_normalize)


class TestLogisticLoss:
    def test_formula(self):
        positive, negative = torch.tensor([2.0, -1.0]), torch.tensor([0.5, -3.0, 1.0])
        expected_sum = F.softplus(-positive).sum() + F.softplus(negative).sum()
        expected_mean = F.softplus(-positive).mean() + F.softplus(negative).mean()
        assert torch.isclose(LogisticLoss("sum")(positive, negative), expected_sum)
        assert torch.isclose(LogisticLoss("mean")(positive, negative), expected_mean)

    def test_same_objective_as_bce(self):
        positive, negative = torch.randn(10), torch.randn(10)
        assert torch.isclose(LogisticLoss("mean")(positive, negative), BinaryCrossEntropyLoss("mean")(positive, negative), atol = 1e-6)

    def test_stable_for_large_scores(self):
        # BCE on sigmoid(score) saturates (log clamped at -100), the logistic loss stays exact
        positive, negative = torch.tensor([-200.0]), torch.tensor([200.0])
        assert torch.isclose(LogisticLoss("sum")(positive, negative), torch.tensor(400.0))

    def test_invalid_reduction(self):
        with pytest.raises(ValueError):
            LogisticLoss("max")

    def test_from_configuration(self):
        config = Configuration(config_dict = {"model": {"loss": {"name": "Logistic", "reduction": "sum"}}})
        loss = initialize_loss(config.loss)
        assert isinstance(loss.terms[0], LogisticLoss)
        assert loss.terms[0].reduction == "sum"


class TestRandomDistributions:
    def test_registered(self):
        assert set(RANDOM_DISTRIBUTIONS) == {"xavier_uniform", "xavier_normal", "truncated_xavier_normal",
                                             "uniform", "normal", "unit_modulus_phases"}

    @pytest.mark.parametrize("scale, divisor", [("none", 1.0), ("dim", 100.0), ("sqrt_dim", 10.0)])
    def test_uniform_bounds(self, scale, divisor):
        tensor = RANDOM_DISTRIBUTIONS["uniform"](torch.empty(500, 100), low = -6.0, high = 6.0, scale = scale)
        assert tensor.abs().max() <= 6.0 / divisor
        assert tensor.abs().max() > 0.9 * 6.0 / divisor

    def test_uniform_asymmetric(self):
        tensor = RANDOM_DISTRIBUTIONS["uniform"](torch.empty(500, 10), low = 0.0, high = 1.0)
        assert tensor.min() >= 0.0 and tensor.max() <= 1.0

    def test_normal_scale(self):
        torch.manual_seed(0)
        tensor = RANDOM_DISTRIBUTIONS["normal"](torch.empty(2000, 100), std = math.sqrt(2), scale = "sqrt_dim")
        assert abs(tensor.std().item() - math.sqrt(2 / 100)) < 0.005

    def test_xavier_normal_variance(self):
        torch.manual_seed(0)
        tensor = RANDOM_DISTRIBUTIONS["xavier_normal"](torch.empty(1000, 200))
        assert abs(tensor.std().item() - math.sqrt(2 / 1200)) < 0.002

    def test_truncated_xavier_normal(self):
        torch.manual_seed(0)
        tensor = RANDOM_DISTRIBUTIONS["truncated_xavier_normal"](torch.empty(1000, 200))
        target_std = math.sqrt(2 / 1200)
        # The truncation is rescaled to keep the Xavier variance
        assert abs(tensor.std().item() - target_std) < 0.002
        assert tensor.abs().max() <= 2 * target_std / 0.87962566103423978 + 1e-6

    def test_unit_modulus_phases(self):
        tensor = RANDOM_DISTRIBUTIONS["unit_modulus_phases"](torch.empty(50, 8))
        real, imaginary = tensor[:, :4], tensor[:, 4:]
        assert torch.allclose(real ** 2 + imaginary ** 2, torch.ones(50, 4), atol = 1e-6)
        with pytest.raises(ValueError):
            RANDOM_DISTRIBUTIONS["unit_modulus_phases"](torch.empty(5, 3))

    def test_initializer_targets(self):
        initializer = Initializer("uniform", {"low": 0.0, "high": 1.0},
                                  edge_distribution = "unit_modulus_phases",
                                  decoder_distribution = "normal", decoder_parameters = {"std": 0.001})
        nodes = initializer.initialize_embedding(100, 6)
        edges = initializer.initialize_embedding(100, 6, target = "edge")
        decoder = initializer.initialize_embedding(100, 6, target = "decoder")
        assert nodes.min() >= 0.0
        assert torch.allclose(edges[:, :3] ** 2 + edges[:, 3:] ** 2, torch.ones(100, 3), atol = 1e-6)
        assert decoder.abs().max() < 0.01

    def test_edge_and_decoder_default_to_node(self):
        initializer = Initializer("uniform", {"low": 2.0, "high": 3.0})
        assert initializer.initialize_embedding(10, 4, target = "edge").min() >= 2.0
        assert initializer.initialize_embedding(10, 4, target = "decoder").min() >= 2.0

    def test_unknown_distribution(self):
        with pytest.raises(ValueError, match = "Unknown"):
            Initializer("gaussian")

    def test_from_configuration(self):
        config = Configuration(config_dict = {"model": {"initializer": {
            "random_distribution": "uniform", "distribution_parameters": {"low": 0.0, "high": 1.0},
            "edge_random_distribution": "unit_modulus_phases",
            "decoder_random_distribution": "xavier_normal"}}})
        initializer = random_initializer(config.initializer)
        assert initializer.distributions == {"node": ("uniform", {"low": 0.0, "high": 1.0}),
                                             "edge": ("unit_modulus_phases", {}),
                                             "decoder": ("xavier_normal", {})}

    def test_decoder_uses_decoder_distribution(self):
        initializer = Initializer("xavier_uniform", decoder_distribution = "uniform",
                                  decoder_parameters = {"low": 5.0, "high": 6.0})
        decoder = TransR(node_count = 4, edge_count = 2, node_embedding_dimensions = 3, edge_embedding_dimensions = 3,
                         device = "cpu", initializer = initializer)
        assert decoder.projection_matrix.min() >= 5.0
        # The SpherE radii keep their own initialization
        assert decoder.node_radii.max() < 5.0


class TestNewNormalizations:
    def test_l2_max(self):
        x = torch.tensor([[3.0, 4.0], [0.3, 0.4]])
        assert torch.allclose(l2_max_normalize(x), torch.tensor([[0.6, 0.8], [0.3, 0.4]]))

    def test_l1_max(self):
        x = torch.tensor([[3.0, 1.0], [0.25, 0.25]])
        assert torch.allclose(l1_max_normalize(x), torch.tensor([[0.75, 0.25], [0.25, 0.25]]))

    def test_unit_modulus(self):
        x = torch.tensor([[3.0, 0.0, 4.0, 2.0]])  # complex numbers 3+4i and 0+2i
        assert torch.allclose(unit_modulus_normalize(x), torch.tensor([[0.6, 0.0, 0.8, 1.0]]))
        with pytest.raises(ValueError):
            unit_modulus_normalize(torch.ones(1, 3))


class TestDecoderTargets:
    @pytest.mark.parametrize("selection, targets", [("node", {"node"}), ("all", {"node", "edge", "decoder"}),
                                                    ("decoder", {"decoder"}), ("node+decoder", {"node", "decoder"}),
                                                    ("node+edge", {"node", "edge"}),
                                                    ("all+decoder", {"node", "edge", "decoder"})])
    def test_resolve(self, selection, targets):
        assert resolve_parameter_targets(selection) == targets

    def test_resolve_unknown(self):
        with pytest.raises(ValueError):
            resolve_parameter_targets("node+weights")

    def test_configuration_validation(self):
        config = Configuration(config_dict = {"model": {"regularizer": {"name": "L2", "params": "node+decoder"},
                                                        "normalizer": {"training_parameters": "all+decoder"}}})
        assert config.regularizer.params == "node+decoder"
        with pytest.raises(AssertionError):
            config.regularizer.params = "weights"

    def test_decoder_embedding_parameters(self):
        transh = TransH(embedding_dimensions = 3, node_count = 4, edge_count = 2, device = "cpu")
        transd = TransD(node_count = 4, edge_count = 2, node_embedding_dimensions = 3, edge_embedding_dimensions = 3, device = "cpu")
        assert decoder_embedding_parameters(transh) == [transh.normal_vector]
        assert decoder_embedding_parameters(transd) == [transd.node_projection_vector, transd.edge_projection_vector]
        assert decoder_embedding_parameters(None) == []

    def test_normalizer_decoder_target(self):
        transh = TransH(embedding_dimensions = 3, node_count = 4, edge_count = 2, device = "cpu")
        transh.normal_vector.data *= 10
        nodes, edges = torch.nn.Parameter(torch.randn(4, 3) * 10), torch.nn.Parameter(torch.randn(2, 3) * 10)
        normalizer = Normalizer(training_normalization = F.normalize, training_targets = "decoder",
                                decoder_parameters = decoder_embedding_parameters(transh))
        normalizer.normalize(nodes, edges, mode = "training")
        assert torch.allclose(transh.normal_vector.norm(dim = 1), torch.ones(2))
        assert nodes.norm(dim = 1).min() > 1.5  # untouched

    def test_graph_false_only_normalizes_decoder(self):
        transh = TransH(embedding_dimensions = 3, node_count = 4, edge_count = 2, device = "cpu")
        transh.normal_vector.data *= 10
        nodes, edges = torch.nn.Parameter(torch.randn(4, 3) * 10), torch.nn.Parameter(torch.randn(2, 3) * 10)
        normalizer = Normalizer(training_normalization = F.normalize, training_targets = "all+decoder",
                                decoder_parameters = decoder_embedding_parameters(transh))
        normalizer.normalize(nodes, edges, mode = "training", graph = False)
        assert torch.allclose(transh.normal_vector.norm(dim = 1), torch.ones(2))
        assert nodes.norm(dim = 1).min() > 1.5


class TestArchitectIntegration:
    def make_architect(self, tmp_path, **kwargs):
        sys.path.insert(0, "tests")
        from conftest import make_hetero_dataframe, make_hetero_metadata
        from kgate import Architect
        from kgate.knowledgegraph import KnowledgeGraph
        logging.disable(logging.WARNING)
        kg = KnowledgeGraph(dataframe = make_hetero_dataframe(), metadata = make_hetero_metadata())
        architect = Architect(knowledge_graph = kg, output_directory = str(tmp_path), preprocessing = {"run_preprocessing": False}, **kwargs)
        architect.initialize_model()
        logging.disable(logging.NOTSET)
        return architect

    def test_regularizer_reaches_transh_normal_vectors(self, tmp_path):
        architect = self.make_architect(tmp_path,
                                        model = {"decoder": {"name": "TransH"}, "node_embedding_dimensions": 4,
                                                 "regularizer": {"name": "L2", "params": "node+decoder"}},
                                        auto_preset = False)
        architect.decoder.normal_vector.data *= 10
        architect.apply_regularizer()
        assert torch.allclose(architect.decoder.normal_vector.norm(dim = 1), torch.ones(architect.decoder.normal_vector.shape[0]))

    def test_rotate_unit_modulus_edges(self, tmp_path):
        architect = self.make_architect(tmp_path,
                                        model = {"decoder": {"name": "RotatE"}, "node_embedding_dimensions": 4,
                                                 "initializer": {"edge_random_distribution": "unit_modulus_phases"},
                                                 "normalizer": {"initial_normalization": "None", "training_normalization": "None"}},
                                        auto_preset = False)
        edges = architect.knowledge_graph.edge_embeddings.detach()
        assert torch.allclose(edges[:, :4] ** 2 + edges[:, 4:] ** 2, torch.ones(edges.shape[0], 4), atol = 1e-6)

    def test_node_distribution_applied(self, tmp_path):
        architect = self.make_architect(tmp_path,
                                        model = {"node_embedding_dimensions": 4,
                                                 "initializer": {"random_distribution": "uniform",
                                                                 "distribution_parameters": {"low": 3.0, "high": 4.0}},
                                                 "normalizer": {"initial_normalization": "None"}},
                                        auto_preset = False)
        assert min(embedding.min().item() for embedding in architect.knowledge_graph.node_embeddings) >= 3.0


class TestSquaredL2:
    def test_transe_scores(self):
        from kgate.decoders.translational import TransE
        h, r, t = torch.randn(5, 4), torch.randn(5, 4), torch.randn(5, 4)
        distance = (h + r - t).norm(dim = 1)
        squared = TransE("L2", squared_l2 = True).score(head_embeddings = h, edge_embeddings = r, tail_embeddings = t)
        plain = TransE("L2", squared_l2 = False).score(head_embeddings = h, edge_embeddings = r, tail_embeddings = t)
        assert torch.allclose(squared, - distance ** 2, atol = 1e-5)
        assert torch.allclose(plain, - distance, atol = 1e-5)

    def test_transe_inference_matches_score(self):
        # The shared-candidate inference path (torch.cdist) must follow the same setting
        from kgate.decoders.translational import TransE
        decoder = TransE("L2", squared_l2 = False)
        h, r, nodes = torch.randn(3, 4), torch.randn(3, 4), torch.randn(6, 4)
        candidates = nodes.unsqueeze(0).expand(3, 6, 4)
        scores = decoder.inference_score(head_embeddings = h, edge_embeddings = r, tail_embeddings = candidates)
        expected = - (h.unsqueeze(1) + r.unsqueeze(1) - nodes.unsqueeze(0)).norm(dim = 2)
        assert torch.allclose(scores, expected, atol = 1e-5)

    @pytest.mark.parametrize("decoder_name", ["TransH", "TransR", "TransD"])
    def test_projection_decoders(self, decoder_name):
        from kgate.decoders.translational import l2_distance, l2_dissimilarity_function
        from torchkge.utils.dissimilarities import l2_dissimilarity
        kwargs = {"TransH": dict(embedding_dimensions = 3, node_count = 4, edge_count = 2, device = "cpu"),
                  "TransR": dict(node_count = 4, edge_count = 2, node_embedding_dimensions = 3, edge_embedding_dimensions = 3, device = "cpu"),
                  "TransD": dict(node_count = 4, edge_count = 2, node_embedding_dimensions = 3, edge_embedding_dimensions = 3, device = "cpu")}[decoder_name]
        decoder_class = {"TransH": TransH, "TransR": TransR, "TransD": TransD}[decoder_name]
        assert decoder_class(**kwargs).dissimilarity is l2_dissimilarity
        assert decoder_class(**kwargs, squared_l2 = False).dissimilarity is l2_distance
        assert l2_dissimilarity_function(False) is l2_distance

    def test_configuration_default_and_presets(self):
        assert Configuration(config_dict = {"auto_preset": False}).decoder.squared_l2 is True
        assert Configuration().decoder.squared_l2 is False  # TransE paper preset
        assert Configuration(config_dict = {"model": {"decoder": {"name": "TransD"}}, "presets": ["PyKEEN"]}).decoder.squared_l2 is True
        assert Configuration(config_dict = {"model": {"decoder": {"name": "TransH"}}, "presets": ["PyKEEN"]}).decoder.squared_l2 is False
        assert Configuration(config_dict = {"presets": ["TorchKGE"]}).decoder.squared_l2 is True


class TestAllTargets:
    def test_all_includes_decoder_parameters(self, tmp_path):
        architect = TestArchitectIntegration().make_architect(
            tmp_path, model = {"decoder": {"name": "TransH"}, "node_embedding_dimensions": 4,
                               "normalizer": {"initial_normalization": "L2", "initial_parameters": "all"}},
            auto_preset = False)
        assert torch.allclose(architect.decoder.normal_vector.norm(dim = 1), torch.ones(architect.decoder.normal_vector.shape[0]))

    def test_all_without_decoder_parameters(self, tmp_path):
        architect = TestArchitectIntegration().make_architect(
            tmp_path, model = {"decoder": {"name": "TransE"}, "node_embedding_dimensions": 4,
                               "regularizer": {"name": "L2", "params": "all"}},
            auto_preset = False)
        # Only the node and edge embeddings: TransE has no embedding-like parameters
        assert len(architect.regularizer.params) == len(architect.knowledge_graph.node_embeddings) + 1


class TestRegularizerFrequency:
    def test_invalid_frequency(self):
        from kgate.regularizers import Constraint
        with pytest.raises(ValueError):
            Constraint(params = [], func = F.normalize, frequency = "batch")
        config = Configuration()
        with pytest.raises(AssertionError):
            config.regularizer.frequency = "batch"

    def test_default_is_step(self):
        assert Configuration(config_dict = {"auto_preset": False}).regularizer.frequency == "step"
        assert Configuration(config_dict = {"presets": ["TorchKGE"]}).regularizer.frequency == "epoch"
        assert Configuration(config_dict = {"presets": ["PyKEEN"]}).regularizer.frequency == "step"

    @pytest.mark.parametrize("frequency", ["step", "epoch"])
    def test_applied_after_step_or_epoch(self, tmp_path, frequency):
        architect = TestArchitectIntegration().make_architect(
            tmp_path, model = {"decoder": {"name": "TransE"}, "node_embedding_dimensions": 4,
                               "regularizer": {"name": "L2", "params": "node", "frequency": frequency},
                               "normalizer": {"initial_normalization": "None", "training_normalization": "None"}},
            optimizer = {"params": {"learning_rate": 0.5}}, auto_preset = False)
        architect.process_batch(None, architect.knowledge_graph.graphindices.T)
        norms = torch.cat([embedding.detach().norm(dim = 1) for embedding in architect.knowledge_graph.node_embeddings])
        if frequency == "step":
            assert torch.allclose(norms, torch.ones_like(norms))
        else:
            assert not torch.allclose(norms, torch.ones_like(norms))
            architect.apply_epoch_regularizer()
            norms = torch.cat([embedding.detach().norm(dim = 1) for embedding in architect.knowledge_graph.node_embeddings])
            assert torch.allclose(norms, torch.ones_like(norms))
