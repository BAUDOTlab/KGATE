"""
Tests for kgate.loss.
"""

import pytest
import torch
import torch.nn.functional as F

from kgate.config import Configuration
from kgate.loss import KGE_Loss, MarginLoss, BinaryCrossEntropyLoss, SelfAdversarialLoss
from kgate.modules import initialize_loss, negative_triplets_per_triplet


class TestKGE_Loss:
    def test_forward_with_terms(self):
        margin = MarginLoss(margin=1.0, reduction="mean")
        bce = BinaryCrossEntropyLoss(reduction="mean")
        loss = KGE_Loss(margin, bce)

        pos = torch.tensor([2.0, 3.0])
        neg = torch.tensor([0.0, 1.0])

        result = loss(pos, neg)
        expected = margin(pos, neg) + bce(pos, neg)
        assert torch.allclose(result, expected)

    def test_forward_single_term(self):
        margin = MarginLoss(margin=1.0, reduction="mean")
        loss = KGE_Loss(margin)
        pos = torch.tensor([2.0])
        neg = torch.tensor([0.0])
        assert torch.allclose(loss(pos, neg), margin(pos, neg))

    def test_add_term(self):
        loss = KGE_Loss()
        margin = MarginLoss(margin=1.0, reduction="mean")
        loss.add_term(margin)
        assert loss.terms == [margin]

        pos = torch.tensor([2.0])
        neg = torch.tensor([0.0])
        assert torch.allclose(loss(pos, neg), margin(pos, neg))

    def test_add_callable_term(self):
        loss = KGE_Loss()
        loss.add_term(lambda pos, neg: (pos - neg).sum())
        pos = torch.tensor([1.0, 2.0])
        neg = torch.tensor([0.5, 0.5])
        assert loss(pos, neg) == pytest.approx(2.0)

    def test_empty_loss_returns_zero(self):
        loss = KGE_Loss()
        result = loss(torch.tensor([1.0]), torch.tensor([0.0]))
        assert result == 0


class TestMarginLoss:
    def test_sum_reduction(self):
        loss = MarginLoss(margin=1.0, reduction="sum")
        pos = torch.tensor([2.0, 3.0])
        neg = torch.tensor([0.0, 1.0])
        # max(0, 1 - (2-0)) + max(0, 1 - (3-1)) = 0 + 0
        assert loss(pos, neg).item() == pytest.approx(0.0)

    def test_mean_reduction(self):
        loss = MarginLoss(margin=1.0, reduction="mean")
        pos = torch.tensor([0.5, 3.0])
        neg = torch.tensor([0.0, 1.0])
        # (max(0, 1 - 0.5) + max(0, 1 - 2)) / 2 = 0.25
        assert loss(pos, neg).item() == pytest.approx(0.25)

    def test_matches_torch_margin_ranking_loss(self):
        torch.manual_seed(0)
        pos = torch.randn(8)
        neg = torch.randn(8)
        loss = MarginLoss(margin=2.0, reduction="mean")
        expected = F.margin_ranking_loss(pos, neg, torch.ones_like(pos),
                                         margin=2.0, reduction="mean")
        assert torch.allclose(loss(pos, neg), expected)


class TestBinaryCrossEntropyLoss:
    def test_matches_manual_computation(self):
        pos = torch.tensor([1.0, 2.0])
        neg = torch.tensor([-1.0, -2.0])
        loss = BinaryCrossEntropyLoss(reduction="mean")
        expected = (F.binary_cross_entropy(F.sigmoid(pos), torch.ones_like(pos),
                                           reduction="mean")
                    + F.binary_cross_entropy(F.sigmoid(neg), torch.zeros_like(neg),
                                             reduction="mean"))
        assert torch.allclose(loss(pos, neg), expected)

    def test_sum_reduction(self):
        loss = BinaryCrossEntropyLoss(reduction="sum")
        pos = torch.tensor([1.0, 2.0])
        neg = torch.tensor([-1.0, -2.0])
        expected = (F.binary_cross_entropy(F.sigmoid(pos), torch.ones_like(pos),
                                           reduction="sum")
                    + F.binary_cross_entropy(F.sigmoid(neg), torch.zeros_like(neg),
                                             reduction="sum"))
        assert torch.allclose(loss(pos, neg), expected)

    def test_high_scores_give_low_loss(self):
        loss = BinaryCrossEntropyLoss(reduction="mean")
        good = loss(torch.tensor([3.0, 3.0]), torch.tensor([-3.0, -3.0]))
        bad = loss(torch.tensor([-3.0, -3.0]), torch.tensor([3.0, 3.0]))
        assert good < bad


def reference_self_adversarial_loss(positive_distance, negative_distance, gamma, temperature):
    """Transcription of the RotatE authors' `KGEModel.train_step`, with the score gamma - distance."""
    positive_score = gamma - positive_distance
    negative_score = gamma - negative_distance
    negative_score = (F.softmax(negative_score * temperature, dim = 1).detach()
                      * F.logsigmoid(-negative_score)).sum(dim = 1)
    return (- F.logsigmoid(positive_score).mean() - negative_score.mean()) / 2


class TestSelfAdversarialLoss:
    batch_size, negative_triplet_count, gamma, temperature = 8, 16, 9.0, 1.0

    def make_scores(self):
        torch.manual_seed(0)
        positive_distance = torch.rand(self.batch_size) * 10
        negative_distance = (torch.rand(self.batch_size, self.negative_triplet_count) * 20).requires_grad_()
        # KGATE layout: negated distances, positives repeated, negatives tiled by copy of the batch
        positive_scores = (- positive_distance).repeat(self.negative_triplet_count)
        negative_scores = (- negative_distance).T.reshape(-1)
        return positive_distance, negative_distance, positive_scores, negative_scores

    def test_matches_authors_implementation(self):
        positive_distance, negative_distance, positive_scores, negative_scores = self.make_scores()
        loss = SelfAdversarialLoss(self.gamma, self.temperature, self.negative_triplet_count)
        expected = reference_self_adversarial_loss(positive_distance, negative_distance, self.gamma, self.temperature)
        assert torch.allclose(loss(positive_scores, negative_scores), expected)

    def test_weights_carry_no_gradient(self):
        _, negative_distance, positive_scores, negative_scores = self.make_scores()
        SelfAdversarialLoss(self.gamma, self.temperature, self.negative_triplet_count)(positive_scores, negative_scores).backward()

        negative_logits = self.gamma - negative_distance.detach()
        weights = F.softmax(self.temperature * negative_logits, dim = 1)
        expected_gradient = - weights * torch.sigmoid(negative_logits) / (2 * self.batch_size)
        assert torch.allclose(negative_distance.grad, expected_gradient, atol = 1e-6)

    def test_zero_temperature_is_uniform(self):
        positive_distance, negative_distance, positive_scores, negative_scores = self.make_scores()
        loss = SelfAdversarialLoss(self.gamma, 0.0, self.negative_triplet_count)(positive_scores, negative_scores)
        expected = (- F.logsigmoid(self.gamma - positive_distance).mean()
                    - F.logsigmoid(negative_distance - self.gamma).mean(dim = 1).mean()) / 2
        assert torch.allclose(loss, expected)

    def test_sum_reduction(self):
        _, _, positive_scores, negative_scores = self.make_scores()
        mean = SelfAdversarialLoss(self.gamma, self.temperature, self.negative_triplet_count, "mean")
        total = SelfAdversarialLoss(self.gamma, self.temperature, self.negative_triplet_count, "sum")
        assert torch.allclose(total(positive_scores, negative_scores), mean(positive_scores, negative_scores) * self.batch_size)

    def test_invalid_arguments(self):
        with pytest.raises(ValueError):
            SelfAdversarialLoss(1.0, 1.0, 0)
        with pytest.raises(ValueError):
            SelfAdversarialLoss(1.0, 1.0, 2, reduction = "max")
        with pytest.raises(ValueError, match = "multiple"):
            SelfAdversarialLoss(1.0, 1.0, 3)(torch.zeros(4), torch.zeros(4))

    def test_initialized_from_configuration(self):
        configuration = Configuration(config_dict = {"presets": ["RotatE_WN18"]})
        assert configuration.loss.name == "SelfAdversarial"
        assert configuration.loss.margin == 12.0
        assert configuration.loss.adversarial_temperature == 0.5

        count = negative_triplets_per_triplet(configuration.negative_sampler)
        assert count == 1024
        loss = initialize_loss(configuration.loss, negative_triplet_count = count)
        term = loss.terms[0]
        assert isinstance(term, SelfAdversarialLoss)
        assert (term.margin, term.adversarial_temperature, term.negative_triplet_count, term.reduction) == (12.0, 0.5, 1024, "mean")

    @pytest.mark.parametrize("sampler, expected", [("Positional", 1), ("Uniform", 4), ("Bernoulli", 4), ("Mixed", 9)])
    def test_negative_triplets_per_triplet(self, sampler, expected):
        configuration = Configuration(config_dict = {"negative_sampler": {"name": sampler, "negative_triplet_count": 4}})
        assert negative_triplets_per_triplet(configuration.negative_sampler) == expected
