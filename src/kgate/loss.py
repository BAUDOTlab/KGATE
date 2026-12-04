from typing import Literal
from torch import ones_like, zeros_like, tensor
from torch.nn import Module
import torch.nn.functional as F
from typing import Callable


class KGE_Loss(Module):
    """
    Composite loss that aggregates multiple loss terms into a single loss.

    Combines an arbitrary number of losses, each of which take as input
    positive and negative triplets scores, and sums their outputs to
    produce a single loss value.

    If you want to use a single loss, you can instanciate their module directly.

    Arguments
    ---------
    ***terms** *(list[torch.nn.Module])*
    : Loss modules to be combined. Each term must 
    : implement a ``forward`` (or be a function) accepting
    : ``positive_scores`` and ``negative_scores`` and returning a value.
    """

    def __init__(self, *terms: Module):
        super().__init__()
        self.terms = list(terms)

    def forward(self, positive_scores: tensor, negative_scores: tensor) -> tensor:
        """
        Compute the composite loss across all registered terms.

        Arguments
        ---------
        **positive_scores** *(torch.Tensor)*
        : Scores assigned by the model to positive triplets.

        **negative_scores** *(torch.Tensor)*
        : Scores assigned by the model to negative triplets.

        Returns
        -------
        **loss** *(torch.Tensor)*
        : Final loss as the sum of all loss terms.
        """
        return sum([term(positive_scores, negative_scores) for term in self.terms])

    def add_term(self, new_term: Module | Callable) -> None:
        """
        Register a loss term.

        Arguments
        ---------
        **new_term** *(torch.nn.Module | Callable)*
        : A new loss module or function to append to ``self.terms``. It
        must accept ``positive_scores`` and ``negative_scores``.
        """
        self.terms.append(new_term)


class MarginLoss(Module):
    """
    Pairwise margin ranking loss for knowledge graph embedding.

    Encourages the score of positive triplets to exceed the score of
    negative triplets by at least ``margin``.

    For each element, the function applied is 
    ``max(0, -(positive_score - negative_score) + margin)``

    Arguments
    ---------
    **margin** *(int)*
    : The minimum margin by which positive scores should exceed
    negative scores.

    **reduction** *(Literal["sum", "mean"])*
    : Specifies the reduction to apply to the output of the margin
    ranking loss. `sum` will sum the output and `mean` will sum the 
    output before dividing it by the number of elements.
    """

    def __init__(self, margin: int, reduction: Literal["sum", "mean"]):
        super().__init__()
        self.margin = margin
        self.reduction = reduction

    def forward(self, positive_scores: tensor, negative_scores: tensor) -> tensor:
        """
        Compute the margin ranking loss between positive and negative scores.

        Arguments
        ---------
        **positive_scores** *(torch.Tensor)*
        : Scores assigned by the model to positive triplets.

        **negative_scores** *(torch.Tensor)*
        : Scores assigned by the model to negative triplets.

        Returns
        -------
        **loss** *(torch.Tensor)*
        : The margin ranking loss computed between
        ``positive_scores`` and ``negative_scores``
        """
        return F.margin_ranking_loss(positive_scores,
                                      negative_scores,
                                      ones_like(positive_scores),
                                      margin=self.margin,
                                      reduction=self.reduction)


class BinaryCrossEntropyLoss(Module):
    """
    Binary cross-entropy loss for knowledge graph embeddings.

    Treats link prediction as a binary classification problem: positive
    triples are pushed toward a target label of 1 and negative triples
    toward a target label of 0, after passing raw scores through a
    sigmoid.

    Arguments
    ---------
    **reduction** *(Literal["sum", "mean"])*
    : Specifies the reduction to apply to the output of each binary
    cross-entropy term.`sum` will sum the output and `mean` will sum 
    the output before dividing it by the number of elements.
    """

    def __init__(self, reduction: Literal["sum", "mean"]):
        super().__init__()
        self.reduction = reduction

    def forward(self, positive_scores: tensor, negative_scores: tensor) -> tensor:
        """
        Compute the combined binary cross-entropy loss for positive and negative scores.

        Arguments
        ---------
        **positive_scores** *(torch.Tensor)*
        : Raw scores assigned by the model to positive triplets,
        to be compared against a target label of 1 after applying a
        sigmoid.

        **negative_scores** *(torch.Tensor)*
        : Raw scores assigned by the model to negative
        triples, to be compared against a target label of 0 after
        applying a sigmoid.

        Returns
        -------
        **loss** *(torch.Tensor)*
        : Sum of the binary cross-entropy loss on positive scores
         and negative scores
        """
        return F.binary_cross_entropy(
            F.sigmoid(positive_scores),
            ones_like(positive_scores),
            reduction=self.reduction
        ) + F.binary_cross_entropy(
            F.sigmoid(negative_scores),
            zeros_like(negative_scores),
            reduction=self.reduction
        )


class LogisticLoss(Module):
    """
    Logistic loss (soft margin loss) for knowledge graph embedding, as TorchKGE's `LogisticLoss`.

    Each triplet score is treated as a logit, with a label of +1 for positive triplets and -1 for
    negative triplets: the loss of each element is ``log(1 + exp(-label * score))``, i.e.
    ``softplus(-score)`` for positives and ``softplus(score)`` for negatives.

    This is mathematically the same as a binary cross-entropy on ``sigmoid(score)``
    (`BinaryCrossEntropyLoss`), but computed directly from the logits, which is numerically stable for
    large scores (the binary cross-entropy of PyTorch clamps its logarithms at -100).

    Arguments
    ---------
    **reduction** *(Literal["sum", "mean"])*
    : Specifies the reduction to apply to the loss of the positive triplets and to the loss of the
    : negative triplets, which are then added. `sum` will sum the output and `mean` will sum the
    : output before dividing it by the number of elements.
    """

    def __init__(self, reduction: Literal["sum", "mean"]):
        super().__init__()
        if reduction not in ("sum", "mean"):
            raise ValueError(f"The reduction must be either \"sum\" or \"mean\", but got \"{reduction}\"")
        self.reduction = reduction

    def forward(self, positive_scores: tensor, negative_scores: tensor) -> tensor:
        """
        Compute the logistic loss of the positive and negative scores.

        Arguments
        ---------
        **positive_scores** *(torch.Tensor)*
        : Scores assigned by the model to positive triplets, with a label of +1.

        **negative_scores** *(torch.Tensor)*
        : Scores assigned by the model to negative triplets, with a label of -1.

        Returns
        -------
        **loss** *(torch.Tensor)*
        : Sum of the logistic loss on positive scores and negative scores.
        """
        # softplus(x) = log(1 + exp(x)), computed without overflow (F.soft_margin_loss overflows for large scores)
        positive_loss = F.softplus(- positive_scores)
        negative_loss = F.softplus(negative_scores)
        if self.reduction == "mean":
            return positive_loss.mean() + negative_loss.mean()
        return positive_loss.sum() + negative_loss.sum()

class SelfAdversarialLoss(Module):
    """
    Self-adversarial negative sampling loss, proposed by Sun et al. 2019 with RotatE
    (https://arxiv.org/abs/1902.10197, equations 4 and 5).

    With d(h, t) the distance of a triplet, gamma the margin and n negative triplets
    (h'_i, r, t'_i) for each positive triplet (h, r, t):

    ``L = - log sigmoid(gamma - d(h, t)) - sum_i p_i log sigmoid(d(h'_i, t'_i) - gamma)``

    where ``p_i = softmax(alpha * (gamma - d(h'_i, t'_i)))`` over the n negative triplets,
    with alpha the adversarial temperature. Negative triplets the model finds plausible
    get a larger weight. The weights are constants: no gradient flows through them.
    As in the authors' code, the positive and negative terms are each reduced over the
    batch, then averaged.

    Decoders return the score s = -d, so gamma - d = gamma + s. The loss works with
    any decoder whose score is a negated distance (RotatE, TransE, TorusE...).

    Arguments
    ---------
    **margin** *(float)*
    : The fixed margin gamma.

    **adversarial_temperature** *(float)*
    : Sampling temperature alpha of the negative triplets. 0 gives the same weight to every
    : negative triplet, i.e. the plain negative sampling loss of Mikolov et al. 2013.

    **negative_triplet_count** *(int)*
    : Number of negative triplets generated by the negative sampler for each positive triplet.

    **reduction** *(Literal["sum", "mean"], default to "mean")*
    : How the per-triplet losses are aggregated. `mean` is the authors' choice.
    """

    def __init__(self,
                 margin: float,
                 adversarial_temperature: float,
                 negative_triplet_count: int,
                 reduction: Literal["sum", "mean"] = "mean"):
        super().__init__()
        if negative_triplet_count < 1:
            raise ValueError(f"negative_triplet_count must be at least 1, but got {negative_triplet_count}")
        if reduction not in ("sum", "mean"):
            raise ValueError(f"The reduction must be either \"sum\" or \"mean\", but got \"{reduction}\"")

        self.margin = margin
        self.adversarial_temperature = adversarial_temperature
        self.negative_triplet_count = negative_triplet_count
        self.reduction = reduction

    def forward(self, positive_scores: tensor, negative_scores: tensor) -> tensor:
        """
        Compute the self-adversarial loss.

        Arguments
        ---------
        **positive_scores** *(torch.Tensor, shape: [negative_triplet_count * batch_size])*
        : Scores (negated distances) of the positive triplets, repeated `negative_triplet_count` times.

        **negative_scores** *(torch.Tensor, shape: [negative_triplet_count * batch_size])*
        : Scores (negated distances) of the negative triplets.

        Returns
        -------
        **loss** *(torch.Tensor, shape: [])*
        : (positive loss + negative loss) / 2.
        """
        if negative_scores.numel() % self.negative_triplet_count != 0:
            raise ValueError(f"Got {negative_scores.numel()} negative scores, which is not a multiple of "
                             f"negative_triplet_count ({self.negative_triplet_count}).")
        batch_size = negative_scores.numel() // self.negative_triplet_count

        # gamma - d = gamma + s, shaped [batch_size] and [batch_size, negative_triplet_count]
        positive_logits = self.margin + positive_scores.view(self.negative_triplet_count, batch_size)[0]
        negative_logits = self.margin + negative_scores.view(self.negative_triplet_count, batch_size).T

        # Self-adversarial weights, used as constants
        negative_weights = F.softmax(self.adversarial_temperature * negative_logits, dim = 1).detach()

        positive_loss = - F.logsigmoid(positive_logits)
        negative_loss = - (negative_weights * F.logsigmoid(- negative_logits)).sum(dim = 1)

        if self.reduction == "mean":
            return (positive_loss.mean() + negative_loss.mean()) / 2
        return (positive_loss.sum() + negative_loss.sum()) / 2
