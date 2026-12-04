"""
Tests for the regularizer penalties ([model.regularizer.penalty]), the Regularizer gathering a constraint
and a penalty, and the migration of the former flat [model.regularizer] keys.
"""
import logging
import sys

import pytest
import torch
import torch.nn.functional as F

from kgate.cli import build_config_dict, build_parser
from kgate.config import Configuration
from kgate.modules import initialize_penalty, initialize_regularizer
from kgate.regularizers import Constraint, Penalty, Regularizer, complex_modulus


def batch_embeddings():
    torch.manual_seed(0)
    return torch.randn(5, 4), torch.randn(5, 4), torch.randn(5, 4)


class TestPenalty:
    def test_l2(self):
        h, t, r = batch_embeddings()
        penalty = Penalty("L2", weight = 0.1)
        expected = 0.1 * (h.pow(2).sum(1) + t.pow(2).sum(1) + r.pow(2).sum(1)).mean()
        assert torch.isclose(penalty(head_embeddings = h, tail_embeddings = t, edge_embeddings = r), expected)

    def test_n3_real(self):
        h, t, r = batch_embeddings()
        penalty = Penalty("N3", weight = 1.0)
        expected = (h.abs().pow(3).sum(1) + t.abs().pow(3).sum(1) + r.abs().pow(3).sum(1)).mean()
        assert torch.isclose(penalty(head_embeddings = h, tail_embeddings = t, edge_embeddings = r), expected)

    def test_n3_complex_uses_moduli(self):
        # Lacroix et al. 2018: N3 of ComplEx is the sum of the cubed moduli of the complex coordinates
        h = torch.tensor([[3.0, 0.0, 4.0, 1.0]])  # 3+4i and 0+1i
        zeros = torch.zeros(1, 4)
        penalty = Penalty("N3", weight = 1.0, targets = ("node",), complex_embeddings = True)
        assert torch.isclose(penalty(head_embeddings = h, tail_embeddings = zeros, edge_embeddings = zeros),
                             torch.tensor(5.0 ** 3 + 1.0))
        assert torch.allclose(complex_modulus(h), torch.tensor([[5.0, 1.0]]))
        # The real N3 (and the other penalties) ignore the complex layout
        real = Penalty("N3", weight = 1.0, targets = ("node",))
        assert torch.isclose(real(head_embeddings = h, tail_embeddings = zeros, edge_embeddings = zeros),
                             torch.tensor(27.0 + 64.0 + 1.0))

    def test_lp_order_and_sum(self):
        h, t, r = batch_embeddings()
        penalty = Penalty("Lp", weight = 2e-6, p = 3.0, reduction = "sum")
        expected = 2e-6 * (h.abs().pow(3).sum() + t.abs().pow(3).sum() + r.abs().pow(3).sum())
        assert torch.isclose(penalty(head_embeddings = h, tail_embeddings = t, edge_embeddings = r), expected)

    @pytest.mark.parametrize("targets, terms", [(("node",), ("h", "t")), (("edge",), ("r",))])
    def test_targets(self, targets, terms):
        h, t, r = batch_embeddings()
        embeddings = {"h": h, "t": t, "r": r}
        penalty = Penalty("L2", weight = 1.0, targets = targets)
        expected = sum(embeddings[term].pow(2).sum(1) for term in terms).mean()
        assert torch.isclose(penalty(head_embeddings = h, tail_embeddings = t, edge_embeddings = r), expected)

    def test_differentiable(self):
        h = torch.randn(3, 4, requires_grad = True)
        Penalty("L2", weight = 0.5, targets = ("node",))(head_embeddings = h, tail_embeddings = torch.zeros(3, 4),
                                                          edge_embeddings = torch.zeros(3, 4)).backward()
        # d/dh of 0.5 * mean(||h||^2) = 0.5 * 2h / 3
        assert torch.allclose(h.grad, h.detach() / 3)

    def test_invalid(self):
        with pytest.raises(ValueError):
            Penalty("L4", weight = 1.0)
        with pytest.raises(ValueError):
            Penalty("L2", weight = -1.0)
        with pytest.raises(ValueError):
            Penalty("L2", weight = 1.0, targets = ("decoder",))
        with pytest.raises(ValueError):
            Penalty("Lp", weight = 1.0, p = 0.5)
        with pytest.raises(ValueError):
            Penalty("L2", weight = 1.0, reduction = "max")

    def test_zero_weight_warns(self, caplog):
        with caplog.at_level(logging.WARNING):
            Penalty("N3", weight = 0.0)
        assert "no effect" in caplog.text


class TestRegularizer:
    def test_constraint_and_penalty(self):
        param = torch.nn.Parameter(torch.randn(3, 4) * 5)
        regularizer = Regularizer(constraint = Constraint([param], F.normalize, "epoch"),
                                  penalty = Penalty("L2", weight = 1.0))
        assert regularizer.frequency == "epoch"
        assert regularizer.params == [param]
        h, t, r = batch_embeddings()
        assert regularizer.penalty_term(head_embeddings = h, tail_embeddings = t, edge_embeddings = r) is not None
        regularizer.constrain()
        assert torch.allclose(param.norm(dim = 1), torch.ones(3))

    def test_penalty_only(self):
        regularizer = Regularizer(penalty = Penalty("L2", weight = 1.0))
        assert regularizer.frequency is None
        assert regularizer.params == []
        regularizer.constrain()  # no constraint, no error

    def test_constraint_only(self):
        regularizer = Regularizer(constraint = Constraint([], F.normalize))
        h, t, r = batch_embeddings()
        assert regularizer.penalty_term(head_embeddings = h, tail_embeddings = t, edge_embeddings = r) is None

    def test_repr(self):
        assert "Penalty" in repr(Regularizer(penalty = Penalty("N3", weight = 0.1)))


class TestPenaltyConfiguration:
    def test_defaults(self):
        config = Configuration(config_dict = {"auto_preset": False})
        assert config.regularizer.penalty.name == "None"
        assert config.regularizer.penalty.weight == 0.0
        assert config.regularizer.penalty.targets == {"node", "edge"}
        assert config.regularizer.penalty.reduction == "mean"
        assert config.regularizer.constraint.name == "None"

    def test_validation(self):
        config = Configuration(config_dict = {"auto_preset": False})
        with pytest.raises(AssertionError):
            config.regularizer.penalty.name = "L4"
        with pytest.raises(AssertionError):
            config.regularizer.penalty.weight = -1
        with pytest.raises(AssertionError):
            config.regularizer.penalty.params = "node+decoder"
        with pytest.raises(AssertionError):
            config.regularizer.penalty.p = 0.5
        config.regularizer.penalty.params = "node"
        assert config.regularizer.penalty.targets == {"node"}

    def test_initialize(self):
        config = Configuration(config_dict = {"model": {"regularizer": {"penalty": {"name": "N3", "weight": 0.01}}}})
        assert initialize_penalty(config.regularizer.penalty) is not None
        from kgate.decoders.bilinear import ComplEx
        assert initialize_penalty(config.regularizer.penalty, ComplEx(embedding_dimensions = 4)).use_modulus

    def test_no_regularizer_by_default(self):
        config = Configuration(config_dict = {"auto_preset": False})
        assert initialize_regularizer(config.regularizer, knowledge_graph = None) is None


class TestLegacyKeys:
    def test_flat_keys_move_to_constraint(self, caplog):
        with caplog.at_level(logging.WARNING):
            config = Configuration(config_dict = {"model": {"regularizer": {"name": "L2", "params": "all", "frequency": "epoch"}}})
        assert "deprecated" in caplog.text
        section = config._configuration["model"]["regularizer"]
        assert section["constraint"] == {"name": "L2", "params": "all", "frequency": "epoch"}
        assert "name" not in section
        # Aliases of the constraint
        assert config.regularizer.name == "L2"

    def test_constraint_section_takes_priority(self):
        config = Configuration(config_dict = {"model": {"regularizer": {"name": "L1", "constraint": {"name": "L2"}}}})
        assert config.regularizer.constraint.name == "L2"

    def test_inline_dict_not_modified(self):
        inline = {"model": {"regularizer": {"name": "L2"}}}
        Configuration(config_dict = inline)
        assert inline == {"model": {"regularizer": {"name": "L2"}}}

    def test_legacy_file_and_preset(self, tmp_path):
        config_file = tmp_path / "config.toml"
        config_file.write_text('[model.regularizer]\nname = "L2_max"\n')
        assert Configuration(config_path = str(config_file)).regularizer.constraint.name == "L2_max"
        preset_file = tmp_path / "legacy_preset.toml"
        preset_file.write_text('[model.regularizer]\nname = "L1"\nparams = "edge"\n'
                               '[decoder_specific.TransE.model.regularizer]\nfrequency = "epoch"\n')
        config = Configuration(config_dict = {"presets": [str(preset_file)]})
        assert (config.regularizer.constraint.name, config.regularizer.constraint.params,
                config.regularizer.constraint.frequency) == ("L1", "edge", "epoch")


class TestArchitectPenalty:
    def make_architect(self, tmp_path, penalty):
        sys.path.insert(0, "tests")
        from conftest import make_hetero_dataframe, make_hetero_metadata
        from kgate import Architect
        from kgate.knowledgegraph import KnowledgeGraph
        logging.disable(logging.WARNING)
        torch.manual_seed(0)
        kg = KnowledgeGraph(dataframe = make_hetero_dataframe(), metadata = make_hetero_metadata())
        architect = Architect(knowledge_graph = kg, output_directory = str(tmp_path), auto_preset = False,
                              preprocessing = {"run_preprocessing": False},
                              model = {"decoder": {"name": "DistMult"}, "node_embedding_dimensions": 4,
                                       "normalizer": {"initial_normalization": "None", "training_normalization": "None"},
                                       "loss": {"name": "BCE"},
                                       "regularizer": {"penalty": penalty}},
                              negative_sampler = {"name": "Positional"},
                              optimizer = {"name": "SGD", "params": {"learning_rate": 0.0, "weight_decay": 0.0}})
        architect.initialize_model()
        logging.disable(logging.NOTSET)
        return architect

    def test_penalty_added_to_loss(self, tmp_path):
        architect = self.make_architect(tmp_path, {"name": "L2", "weight": 0.5})
        assert architect.regularizer.penalty is not None and architect.regularizer.constraint is None
        kg = architect.knowledge_graph
        batch = kg.graphindices.T
        torch.manual_seed(1)
        loss_with_penalty = float(architect.process_batch(None, batch))

        node_embeddings = architect.get_batch_embeddings(kg, batch.T, kg.train_mask).detach()
        indices = batch.T.to(architect.device)
        expected_penalty = 0.5 * (node_embeddings[indices[0]].pow(2).sum(1)
                                  + node_embeddings[indices[1]].pow(2).sum(1)
                                  + kg.edge_embeddings.detach()[indices[2]].pow(2).sum(1)).mean()

        architect.regularizer = None
        torch.manual_seed(1)
        loss_without_penalty = float(architect.process_batch(None, batch))
        assert loss_with_penalty == pytest.approx(loss_without_penalty + expected_penalty.item(), rel = 1e-5)

    def test_penalty_shrinks_embeddings(self, tmp_path):
        architect = self.make_architect(tmp_path, {"name": "N3", "weight": 10.0})
        architect.optimizer.param_groups[0]["lr"] = 0.05
        kg = architect.knowledge_graph
        before = torch.cat([embedding.detach().norm(dim = 1) for embedding in kg.node_embeddings]).mean()
        for _ in range(20):
            architect.process_batch(None, kg.graphindices.T)
        after = torch.cat([embedding.detach().norm(dim = 1) for embedding in kg.node_embeddings]).mean()
        assert after < before


class TestCLI:
    def test_penalty_options(self):
        args = build_parser().parse_args(["kg.csv", "--penalty", "n3", "--penalty-weight", "0.01", "--penalize", "node",
                                          "--constraint", "L2", "--constrain-every", "epoch"])
        regularizer = build_config_dict(args)["model"]["regularizer"]
        assert regularizer["penalty"] == {"name": "N3", "weight": 0.01, "params": "node"}
        assert regularizer["constraint"] == {"name": "L2", "frequency": "epoch"}

    def test_former_options(self):
        args = build_parser().parse_args(["kg.csv", "--regularizer", "L2", "--regularize", "all", "--regularize-every", "step"])
        assert build_config_dict(args)["model"]["regularizer"]["constraint"] == {"name": "L2", "params": "all", "frequency": "step"}
