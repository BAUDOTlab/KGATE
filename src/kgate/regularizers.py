import logging

import torch
from torch import Tensor
from torch.nn import Parameter
from torch.nn.functional import normalize
from typing import Callable, Iterable, Literal

from .normalizers import l1_max_normalize, l2_max_normalize, unit_modulus_normalize


# ------------------------------------------------------------------------------------
# Constraints
# ------------------------------------------------------------------------------------


class Constraint:
    """
    Constraint on a set of parameters, applied in place by projecting them.

    A constraint is given a set of parameters and a function to apply to them
    (e.g. a row-wise L2 normalization). Applying it is done in place, on the
    `.data` of each parameter, so the parameter objects themselves (and
    therefore the optimizer's references to them) are preserved.

    Arguments
    ---------

    **params** *(Iterable[torch.nn.Parameter])*
    : The set of parameters to constrain.

    **func** *(Callable[[torch.Tensor], torch.Tensor])*
    : The function to apply to each parameter. It must accept a tensor and
      return a tensor of the same shape.

    **frequency** *("step" or "epoch", default to "step")*
    : When the constraint is applied: after each optimizer step 
    or at the end of each epoch. See `Architect.apply_constraint`.

    Raises
    ------

    **TypeError**
    : If `func` is not callable, or `params` is not an iterable of
      `torch.nn.Parameter`.

    **ValueError**
    : If `frequency` is neither "step" nor "epoch".

    """
    def __init__(self,
                params: Iterable[Parameter],
                func: Callable[[Tensor], Tensor],
                frequency: Literal["step", "epoch"] = "step"):
        if not callable(func):
            raise TypeError(f"The constraint function must be callable, but got {type(func)}.")

        try:
            params = list(params)
        except TypeError as e:
            raise TypeError(f"The parameters to constrain must be an iterable of torch.nn.Parameter, but got {type(params)}.") from e

        for param in params:
            if not isinstance(param, Parameter):
                raise TypeError(f"Every element of `params` must be a torch.nn.Parameter, but found {type(param)}.")

        if frequency not in ("step", "epoch"):
            raise ValueError(f"The constraint frequency must be \"step\" or \"epoch\", but got \"{frequency}\".")

        self._params: list[Parameter] = params
        self._func: Callable[[Tensor], Tensor] = func
        self._frequency: Literal["step", "epoch"] = frequency

    @property
    def params(self) -> list[Parameter]:
        """
        The set of parameters this constraint is applied to.
        """
        return self._params

    @property
    def frequency(self) -> Literal["step", "epoch"]:
        """
        When the constraint is applied: after each optimizer step ("step") or at the end of each epoch ("epoch").
        """
        return self._frequency

    @property
    def func(self) -> Callable[[Tensor], Tensor]:
        """
        The function applied to each parameter of this constraint.
        """
        return self._func

    def __call__(self):
        """
        Apply the constraint function to every parameter it was given, in place.

        The function is applied to `param.data`, so the parameter objects are
        preserved (the optimizer keeps its references to the same parameters).
        """
        for param in self._params:
            param.data = self._func(param.data)

    def __repr__(self):
        return (f"{self.__class__.__name__}(params: {len(self._params)} parameter(s), "
                f"func: {getattr(self._func, '__name__', repr(self._func))}, frequency: {self._frequency})")


def l1_normalize(x: Tensor) -> Tensor:
    """
    Row-wise L1 normalization of the input tensor.

    Arguments
    ---------

    **x** *(torch.Tensor, shape: [count, dimensions])*
    : The tensor to normalize.

    Returns
    -------

    **x** *(torch.Tensor, shape: [count, dimensions])*
    : The tensor with each row of unit L1 norm.

    """
    return normalize(x, p = 1, dim = 1)


def l2_normalize(x: Tensor) -> Tensor:
    """
    Row-wise L2 normalization of the input tensor.

    This is the operation the TransE, RESCAL and DistMult decoders used to
    apply to their node embeddings in their `normalize_parameters` method.

    Arguments
    ---------

    **x** *(torch.Tensor, shape: [count, dimensions])*
    : The tensor to normalize.

    Returns
    -------

    **x** *(torch.Tensor, shape: [count, dimensions])*
    : The tensor with each row of unit L2 norm.

    """
    return normalize(x, p = 2, dim = 1)


# The constraint functions, indexed by the name used in the configuration
# (`[model.regularizer.constraint] name`).
CONSTRAINT_FUNCTIONS: dict[str, Callable[[Tensor], Tensor]] = {
    "L1": l1_normalize,
    "L2": l2_normalize,
    # Projections onto the L1 and L2 unit balls (||x|| <= 1), see `kgate.normalizers.l2_max_normalize`
    "L1_max": l1_max_normalize,
    "L2_max": l2_max_normalize,
    # Complex coordinates of modulus 1, see `kgate.normalizers.unit_modulus_normalize`
    "unit_modulus": unit_modulus_normalize,
}

# Former name of CONSTRAINT_FUNCTIONS, kept for compatibility
REGULARIZER_FUNCTIONS = CONSTRAINT_FUNCTIONS


# ------------------------------------------------------------------------------------
# Penalties
# ------------------------------------------------------------------------------------


def complex_modulus(x: Tensor) -> Tensor:
    """
    Modulus of each complex coordinate of a [real part | imaginary part] tensor.

    Arguments
    ---------
    **x** *(torch.Tensor, shape: [count, 2 * dimensions])*
    : The tensor, with the real parts in the first half of each row and the imaginary parts in the second half.

    Returns
    -------
    **modulus** *(torch.Tensor, shape: [count, dimensions])*
    """
    real, imaginary = torch.tensor_split(x, 2, dim = -1)
    return torch.sqrt(real ** 2 + imaginary ** 2)


# Order p of each penalty: the penalty of an embedding row x is sum_i |x_i|^p.
# "Lp" takes its order from the configuration.
PENALTY_ORDERS: dict[str, float | None] = {
    # Squared L2 norm ||x||_2^2: the L2 regularization of the ComplEx and DistMult papers, on the batch
    # embeddings (unlike the optimizer weight_decay, which decays all parameters at every step)
    "L2": 2.0,
    # Weighted nuclear 3-norm of Lacroix et al. 2018 (https://arxiv.org/abs/1806.07297), the standard
    # regularization of ComplEx, DistMult and CP: sum of the cubed moduli of the coordinates
    "N3": 3.0,
    # Any order p (e.g. DGL-KE's default regularization_norm = 3 on real embeddings)
    "Lp": None,
}


class Penalty:
    """
    Additive regularization penalty, computed on the embeddings of the positive triplets of a batch.

    For each triplet, the penalty is the sum over its selected embeddings (head and tail nodes, edge)
    of ``sum_i |x_i|^p``, and the penalty of the batch is

        ``weight * reduction over the triplets of (penalty(head) + penalty(tail) + penalty(edge))``

    With the "mean" reduction and p = 3 on the complex moduli, this is the N3 regularization of
    Lacroix et al. 2018. The penalty is differentiable: it is added to the loss before the backward pass.

    Arguments
    ---------
    **name** *("L2", "N3" or "Lp")*
    : The penalty: squared L2 norm (p = 2), N3 (p = 3, on the complex moduli for complex decoders),
    : or any order given by `p`.

    **weight** *(float)*
    : The weight (lambda) of the penalty in the loss.

    **targets** *(Iterable[str])*
    : The penalized embeddings: "node" (heads and tails) and/or "edge".

    **p** *(float, default to 2.0)*
    : The order of the "Lp" penalty. Ignored by "L2" and "N3".

    **reduction** *("mean" or "sum", default to "mean")*
    : How the penalties of the triplets of the batch are aggregated.

    **complex_embeddings** *(bool, default to False)*
    : Whether the embeddings are complex, stored as [real part | imaginary part] (ComplEx, RotatE). The
    : N3 penalty then uses the modulus of each complex coordinate, as in Lacroix et al. 2018.

    Raises
    ------
    **ValueError**
    : An unknown name, target or reduction, a negative weight or an order p < 1.
    """
    def __init__(self,
                 name: Literal["L2", "N3", "Lp"],
                 weight: float,
                 targets: Iterable[str] = ("node", "edge"),
                 p: float = 2.0,
                 reduction: Literal["mean", "sum"] = "mean",
                 complex_embeddings: bool = False):
        if name not in PENALTY_ORDERS:
            raise ValueError(f"Unknown penalty \"{name}\". KGATE supports {', '.join(PENALTY_ORDERS)}.")
        targets = set(targets)
        if not targets or not targets <= {"node", "edge"}:
            raise ValueError(f"A penalty applies to the \"node\" and/or \"edge\" embeddings, but got {sorted(targets)}.")
        if reduction not in ("mean", "sum"):
            raise ValueError(f"The penalty reduction must be \"mean\" or \"sum\", but got \"{reduction}\".")
        if weight < 0:
            raise ValueError(f"The penalty weight must be non-negative, but got {weight}.")
        order = PENALTY_ORDERS[name] or p
        if order < 1:
            raise ValueError(f"The penalty order p must be at least 1, but got {order}.")
        if weight == 0:
            logging.warning(f"The {name} penalty has a weight of 0 and no effect. Set [model.regularizer.penalty] weight.")

        self.name = name
        self.weight = weight
        self.targets = targets
        self.p = order
        self.reduction = reduction
        # Only N3 is defined on the complex moduli (Lacroix et al. 2018)
        self.use_modulus = complex_embeddings and name == "N3"

    def row_penalty(self, x: Tensor) -> Tensor:
        """
        Penalty of each embedding row: sum_i |x_i|^p (on the complex moduli for the N3 penalty of complex embeddings).

        Arguments
        ---------
        **x** *(torch.Tensor, shape: [count, dimensions])*

        Returns
        -------
        **penalty** *(torch.Tensor, shape: [count])*
        """
        if self.use_modulus:
            x = complex_modulus(x)
        return x.abs().pow(self.p).sum(dim = -1)

    def __call__(self,
                 *,
                 head_embeddings: Tensor,
                 tail_embeddings: Tensor,
                 edge_embeddings: Tensor) -> Tensor:
        """
        Compute the weighted penalty of a batch of positive triplets.

        Arguments
        ---------
        **head_embeddings**, **tail_embeddings** *(torch.Tensor, shape: [batch_size, node_dimensions], keyword-only)*
        : The head and tail embeddings of the positive triplets, as given to the decoder.

        **edge_embeddings** *(torch.Tensor, shape: [batch_size, edge_dimensions], keyword-only)*
        : The edge embeddings of the positive triplets.

        Returns
        -------
        **penalty** *(torch.Tensor, shape: [])*
        """
        per_triplet = torch.zeros(head_embeddings.shape[0], device = head_embeddings.device)
        if "node" in self.targets:
            per_triplet = per_triplet + self.row_penalty(head_embeddings) + self.row_penalty(tail_embeddings)
        if "edge" in self.targets:
            per_triplet = per_triplet + self.row_penalty(edge_embeddings)

        reduced = per_triplet.mean() if self.reduction == "mean" else per_triplet.sum()
        return self.weight * reduced

    def __repr__(self):
        return (f"{self.__class__.__name__}(name: {self.name}, weight: {self.weight}, p: {self.p}, "
                f"targets: {'+'.join(sorted(self.targets))}, reduction: {self.reduction})")


# ------------------------------------------------------------------------------------
# Regularizer
# ------------------------------------------------------------------------------------


class Regularizer:
    """
    Regularizer of the model parameters, gathering an optional constraint and an optional penalty.

    The Architect owns a single Regularizer, and calls it at two points of each training step:
    `penalty_term` when computing the loss (before the backward pass), and `constrain` after the
    optimizer step or at the end of the epoch (see `frequency`).

    Arguments
    ---------
    **constraint** *(Constraint, optional)*
    : The constraint, applied in place.

    **penalty** *(Penalty, optional)*
    : The penalty, added to the loss.
    """
    def __init__(self,
                 constraint: Constraint | None = None,
                 penalty: Penalty | None = None):
        self.constraint = constraint
        self.penalty = penalty

    @property
    def frequency(self) -> Literal["step", "epoch"] | None:
        """
        When the constraint is applied ("step" or "epoch"), or None without a constraint.
        """
        return self.constraint.frequency if self.constraint is not None else None

    @property
    def params(self) -> list[Parameter]:
        """
        The constrained parameters (empty without a constraint).
        """
        return self.constraint.params if self.constraint is not None else []

    def constrain(self):
        """
        Apply the constraint, in place. Does nothing without a constraint.
        """
        if self.constraint is not None:
            self.constraint()

    # Calling the regularizer applies its constraint, as before the penalties were introduced
    __call__ = constrain

    def penalty_term(self,
                     *,
                     head_embeddings: Tensor,
                     tail_embeddings: Tensor,
                     edge_embeddings: Tensor) -> Tensor | None:
        """
        The penalty to add to the loss for a batch of positive triplets, or None without a penalty.

        See `Penalty.__call__` for the arguments.
        """
        if self.penalty is None:
            return None
        return self.penalty(head_embeddings = head_embeddings,
                            tail_embeddings = tail_embeddings,
                            edge_embeddings = edge_embeddings)

    def __repr__(self):
        return f"{self.__class__.__name__}(constraint: {self.constraint!r}, penalty: {self.penalty!r})"
