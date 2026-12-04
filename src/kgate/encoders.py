"""
Collections of encoder classes to embed the graph structure into a latent space.

The GCN, GAT and RGCN encoders share the `GNN` base class, which runs every relation-specific
convolution of a layer at once on a single edge list ("fused" message passing), instead of one
PyTorch Geometric convolution per triplet type. The edges are grouped either per triplet type
(head type, edge, tail type) or per relation (edge name), see `GNN`.

"""

import math
import logging
from typing import List, Dict, Tuple, Literal

import torch
from torch import Tensor
import torch.nn as nn
import torch.nn.functional as F

from torch_geometric.nn import HGTConv, RGCNConv
from torch_geometric.utils import softmax

try:
    import pyg_lib
    _segment_matmul = pyg_lib.ops.segment_matmul
except ImportError:  # pragma: no cover - pyg-lib is optional
    _segment_matmul = None

logging_level = logging.INFO
logging.basicConfig(
    level = logging_level,
    format = "%(asctime)s - %(levelname)s - %(message)s"
)

TripletType = Tuple[str, str, str]

SUPPORTED_AGGREGATIONS = ("sum", "mean", "min", "max", "cat", None)
FUSED_AGGREGATIONS = ("sum", "mean")
GROUPINGS = ("triplet_type", "relation")



def grouped_matmul(x: Tensor, ptr: Tensor, weight: Tensor) -> Tensor:
    """
    Multiply each segment of rows of `x` by its own matrix: rows `ptr[g]:ptr[g + 1]` by `weight[g]`.

    Uses `pyg_lib.ops.segment_matmul` (one grouped kernel) when pyg-lib is installed, and a loop
    over the segments otherwise. The grouped kernel only supports float32: it always runs in float32,
    also under autocast. The loop runs in the autocast dtype if autocast is enabled.

    Arguments
    ---------

    **x** *(torch.Tensor, shape: [n, in_dimensions])*
    : Rows sorted by segment.

    **ptr** *(torch.Tensor, dtype: torch.long, shape: [group_count + 1], on CPU)*
    : Segment boundaries.

    **weight** *(torch.Tensor, shape: [group_count, in_dimensions, out_dimensions])*

    Returns
    -------

    **out** *(torch.Tensor, shape: [n, out_dimensions])*
    """
    if x.shape[0] == 0:
        return x.new_zeros((0, weight.shape[2]))

    if _segment_matmul is not None:
        with torch.autocast(device_type = x.device.type, enabled = False):
            return _segment_matmul(x.float().contiguous(), ptr, weight.float().contiguous())

    dtype = x.dtype
    if torch.is_autocast_enabled(x.device.type):
        dtype = torch.get_autocast_dtype(x.device.type)
    x = x.to(dtype)
    weight = weight.to(dtype)

    bounds = ptr.tolist()
    parts = [x[bounds[g]:bounds[g + 1]] @ weight[g] for g in range(weight.shape[0]) if bounds[g + 1] > bounds[g]]
    return torch.cat(parts, dim = 0)



def grouped_affine(x: Tensor, ptr: Tensor, weight: Tensor, bias: Tensor) -> Tensor:
    """
    `x[rows of segment g] @ weight[g] + bias[g]`, with the bias folded into the grouped product (a column
    of ones appended to `x`), which avoids gathering a per-row bias from a few rows (slow backward).
    """
    ones = x.new_ones((x.shape[0], 1))
    return grouped_matmul(torch.cat([x, ones], dim = 1), ptr, torch.cat([weight, bias.unsqueeze(1)], dim = 1))



class GroupedGraph:
    """
    Edge structure shared by the layers of a fused encoder during one forward pass.

    Built once per input (and cached by the encoder while the same edge tensors are given), it
    sorts the edges by (group, destination) and the nodes by node type, so that each layer only
    runs scatter operations and grouped matrix products.

    Attributes
    ----------

    **node_count** *(int)*
    : Number of rows of the node features.

    **edge_index** *(torch.Tensor, shape: [2, e])*, **group** *(torch.Tensor, shape: [e])*
    : Edges (rows of the node features) and their group.

    **node_type** *(torch.Tensor, shape: [node_count])*
    : Encoder node type index of each row (`len(encoder.node_types)` for node types unknown to the encoder).

    **destination_inverse** *(shape: [e])*, **destination_node**, **destination_group**, **destination_count**, **destination_ptr**
    : The distinct (group, destination node) pairs, sorted by group: position of each edge's pair, then the
    node, group and number of edges of each pair, and the segment boundaries per group (on CPU).

    **type_order** *(shape: [node_count])*, **type_ptr**
    : Rows sorted by node type, and the segment boundaries per node type (on CPU).
    """

    def __init__(self, edge_index: Tensor, group: Tensor, node_type: Tensor, node_count: int,
                 group_count: int, type_count: int):
        self.node_count = node_count
        self.edge_index = edge_index
        self.group = group
        self.node_type = node_type
        self.group_count = group_count

        self.destination_inverse, self.destination_node, self.destination_group, self.destination_count, \
            self.destination_ptr = self._pairs(edge_index[1])

        self.type_order = torch.argsort(node_type, stable = True)
        self.type_ptr = torch.zeros(type_count + 1, dtype = torch.long)
        self.type_ptr[1:] = torch.cumsum(torch.bincount(node_type.cpu(), minlength = type_count), 0)

        self._source = None
        self._sorted_edges = None


    def _pairs(self, node: Tensor) -> Tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
        key = self.group * self.node_count + node
        unique_keys, inverse, counts = torch.unique(key, return_inverse = True, return_counts = True)
        pair_group = unique_keys // self.node_count
        ptr = torch.zeros(self.group_count + 1, dtype = torch.long)
        ptr[1:] = torch.cumsum(torch.bincount(pair_group.cpu(), minlength = self.group_count), 0)
        return inverse, unique_keys % self.node_count, pair_group, counts, ptr


    @property
    def source(self) -> Tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
        """The distinct (group, source node) pairs, as for the destinations (computed on first use)."""
        if self._source is None:
            self._source = self._pairs(self.edge_index[0])
        return self._source


    @property
    def sorted_edges(self) -> Tuple[Tensor, Tensor, Tensor]:
        """
        The edges sorted by (group, destination) (computed on first use): the position of each sorted
        edge's (group, source) pair and (group, destination) pair, and the segment boundaries per group (on CPU).
        """
        if self._sorted_edges is None:
            order = torch.argsort(self.destination_inverse, stable = True)
            edge_ptr = torch.zeros(self.group_count + 1, dtype = torch.long)
            edge_ptr[1:] = torch.cumsum(torch.bincount(self.group.cpu(), minlength = self.group_count), 0)
            self._sorted_edges = (self.source[0][order], self.destination_inverse[order], edge_ptr)
        return self._sorted_edges


    def per_type_matmul(self, x: Tensor, weight: Tensor) -> Tensor:
        """`x[v] @ weight[node_type[v]]` for every row `v` (`weight`: [type_count, in, out])."""
        product = grouped_matmul(x.index_select(0, self.type_order), self.type_ptr, weight)
        out = torch.empty_like(product)
        out[self.type_order] = product
        return out



class GNN(nn.Module):
    # Input format of the encoder. True: the encoder runs on a single edge list
    # (`forward_homogeneous`), which the `KnowledgeGraph` builds directly from `graphindices`
    # (see `KnowledgeGraph.get_encoder_input`). False: `forward(x_dict, edge_index_dict)` on
    # per-node-type features and per-triplet-type edge lists (PyG `HeteroConv` style).
    homogeneous_input: bool = True

    def __init__(self,
                edge_types: List[TripletType] | None,
                aggregation: Literal["sum", "mean", "min", "max", "cat", None] = "mean",
                group_by: Literal["triplet_type", "relation"] = "triplet_type",
                device: torch.device | str | None = None
                ):
        """
        Interface for graph neural networks encoders of KGATE.

        This interface inherits from the PyTorch `nn.module` class:
        <https://docs.pytorch.org/docs/stable/generated/torch.nn.Module.html>

        The edges are split into groups, each with its own weights:

        - `group_by = "triplet_type"`: one group per triplet type (head type, edge, tail type), plus one
          self-loop group per node type. This is the model of a PyTorch Geometric `HeteroConv` with one
          convolution per triplet type.
        - `group_by = "relation"`: one group per relation (edge name), shared by every triplet type of
          that relation (e.g. both directions of a relation between two node types, whose neighbors
          are then averaged together), plus a single self-loop group.

        For a node `v` of type `T`, a layer computes the convolution of every group `g` that has
        triplets towards `T` in `edge_types` (even if `v` itself has no such neighbor), plus the
        self-loop convolution, and aggregates them (`mean` or `sum` of the groups). Each layer is
        followed by a residual addition of the layer input and a LeakyReLU activation (except after
        the last layer).

        All groups of a layer are computed at once on a single edge list, with scatter operations and
        grouped matrix products (`pyg_lib.ops.segment_matmul` if installed), whatever the number of
        triplet types. The encoder takes either this single edge list (`forward_homogeneous`, built
        by `KnowledgeGraph.get_encoder_input`), or per-node-type inputs (`forward`).

        Arguments
        ---------

        **edge_types** *(List[Tuple[str, str, str]])*
        : List of triplet types in the form (head node type, edge, tail node type).
        : If None, self.edge_types is left as None and no self-loop triplet types are added.

        **aggregation** *(Literal["sum", "mean", "min", "max", "cat", None], default to "mean")*
        : The aggregation scheme to use for grouping node embeddings generated by different edges.
        : The GCN and GAT encoders support `mean` and `sum`.

        **group_by** *(Literal["triplet_type", "relation"], default to "triplet_type")*
        : How the edges are grouped into convolutions (see above).

        **device** *(torch.device or str, optional)*
        : Device of the encoder's buffers (CPU by default).

        Attributes
        ----------

        **aggregation** *(Literal["sum", "mean", "min", "max", "cat", None], default to "mean")*
        : The aggregation scheme to use for grouping node embeddings generated by different edges.

        **group_by** *(Literal["triplet_type", "relation"])*
        : How the edges are grouped into convolutions.

        **convolutions** *(nn.ModuleList())*
        : One module per layer.
        : ModuleList documentation: <https://docs.pytorch.org/docs/stable/generated/torch.nn.ModuleList.html>

        **edge_types** *(List[Tuple[str, str, str]] or None)*
        : List of triplet types in the form (head node type, edge, tail node type).
        : For each node type present in the input edge types, a self-loop triplet type
        : (node type, "self", node type) is appended before storage.

        **node_types** *(List[str])*
        : The node types of the edge types, in order of appearance.

        **groups** *(List)*
        : The groups: triplet types, or relation names.

        **group_of** *(Dict[Tuple[str, str, str], int])*
        : Group index of each (non self-loop) triplet type.

        **self_group_of_type** *(Dict[str, int])*
        : Self-loop group index of each node type.

        """
        super().__init__()

        self.convolutions = nn.ModuleList()
        self.layer_count = 0

        if aggregation in SUPPORTED_AGGREGATIONS:
            self.aggregation = aggregation
        else:
            raise ValueError(f"Aggregation must be within [`sum`, `mean`, `min`, `max`, `cat`, `None`] as it is used as an argument by HeteroConv.")

        if group_by not in GROUPINGS:
            raise ValueError(f"group_by must be 'triplet_type' or 'relation', but got {group_by!r}.")
        self.group_by = group_by

        if edge_types is not None:
            edge_types = list(edge_types)
            node_types = []
            for triplet in edge_types:
                node_types += [triplet[0], triplet[2]]
            for node_type in dict.fromkeys(node_types):
                if (node_type, "self", node_type) not in edge_types:
                    edge_types.append((node_type, "self", node_type))
        self.edge_types = edge_types

        triplet_types = list(dict.fromkeys(t for t in (edge_types or []) if t[1] != "self"))
        self.node_types: List[str] = list(dict.fromkeys(n for t in (edge_types or []) for n in (t[0], t[2])))
        self._node_type_index = {node_type: index for index, node_type in enumerate(self.node_types)}

        if group_by == "triplet_type":
            self.groups: List = triplet_types
            self.group_of: Dict[TripletType, int] = {t: i for i, t in enumerate(triplet_types)}
            self.self_group_of_type: Dict[str, int] = {nt: i for i, nt in enumerate(self.node_types)}
        else:
            self.groups = list(dict.fromkeys(t[1] for t in triplet_types))
            relation_index = {r: i for i, r in enumerate(self.groups)}
            self.group_of = {t: relation_index[t[1]] for t in triplet_types}
            self.self_group_of_type = {nt: 0 for nt in self.node_types}
        self.self_group_count = len(set(self.self_group_of_type.values()))

        # present[T, g] = 1 if group g has triplets towards node type T. The last row stands for the
        # node types unknown to the encoder (no group, no self-loop: only the residual connection).
        type_count = len(self.node_types)
        present = torch.zeros(type_count + 1, len(self.groups))
        for triplet_type, group in self.group_of.items():
            present[self._node_type_index[triplet_type[2]], group] = 1.0
        self_index = torch.tensor([self.self_group_of_type[nt] for nt in self.node_types] + [0], dtype = torch.long)
        known = torch.ones(type_count + 1)
        known[-1] = 0.0
        if self.aggregation == "mean":
            divisor = (present.sum(1) + known).clamp(min = 1.0)
        else:
            divisor = torch.ones(type_count + 1)

        # Derived from edge_types: not part of the checkpoints
        self.register_buffer("group_presence", present.to(device), persistent = False)
        self.register_buffer("self_group_index", self_index.to(device), persistent = False)
        self.register_buffer("known_node_type", known.to(device), persistent = False)
        self.register_buffer("group_divisor", divisor.to(device), persistent = False)

        self._structure_cache: Tuple[Tuple, GroupedGraph] | None = None
        self._lookup_cache: Tuple[Tuple, Tensor, Tensor] | None = None

        self._register_load_state_dict_pre_hook(self._upgrade_state_dict_hook)


    # ------------------------------------------------------------------ inputs
    def _lookup(self, triplet_types: List[TripletType], node_types: List[str], device: torch.device) -> Tuple[Tensor, Tensor]:
        """
        Map the knowledge graph's triplet type indices to group indices (-1 if unknown), and its node
        type indices to encoder node type indices (`len(self.node_types)` if unknown).
        """
        key = (tuple(triplet_types), tuple(node_types), str(device))
        if self._lookup_cache is not None and self._lookup_cache[0] == key:
            return self._lookup_cache[1], self._lookup_cache[2]

        triplet_to_group = torch.tensor([self.group_of.get(tuple(t), -1) for t in triplet_types] or [-1],
                                        dtype = torch.long, device = device)
        unknown = len(self.node_types)
        type_map = torch.tensor([self._node_type_index.get(nt, unknown) for nt in node_types] or [unknown],
                                dtype = torch.long, device = device)
        self._lookup_cache = (key, triplet_to_group, type_map)
        return triplet_to_group, type_map


    def _grouped_graph(self, edge_index: Tensor, group: Tensor, node_type: Tensor, node_count: int, sources: Tuple) -> GroupedGraph:
        """Build the `GroupedGraph`, or reuse the cached one if the same input tensors are given."""
        signature = (node_count, len(self.groups))
        cache = self._structure_cache
        if cache is not None and cache[0] == signature and len(cache[1]) == len(sources) \
                and all(a is b for a, b in zip(cache[1], sources)):
            return cache[2]

        structure = GroupedGraph(edge_index, group, node_type, node_count, len(self.groups), len(self.node_types) + 1)
        self._structure_cache = (signature, sources, structure)
        return structure


    def forward_homogeneous(self,
                            x: Tensor,
                            edge_index: Tensor,
                            edge_triplet_type: Tensor,
                            node_type: Tensor,
                            *,
                            triplet_types: List[TripletType],
                            node_types: List[str]
                            ) -> Tensor:
        """
        Forward pass on a single edge list, as built by `KnowledgeGraph.get_encoder_input(homogeneous = True)`.

        Arguments
        ---------

        **x** *(torch.Tensor, shape: [n, input_dimensions])*
        : Input embeddings of the nodes of the (sub)graph.

        **edge_index** *(torch.Tensor, dtype: torch.long, shape: [2, e])*
        : Head and tail of each triplet, as row indices of `x`. Messages flow from head to tail.

        **edge_triplet_type** *(torch.Tensor, dtype: torch.long, shape: [e])*
        : The knowledge graph triplet type index of each triplet (`graphindices[3]`).

        **node_type** *(torch.Tensor, dtype: torch.long, shape: [n])*
        : The knowledge graph node type index of each row of `x`.

        **triplet_types** *(List[Tuple[str, str, str]])*
        : The knowledge graph's triplet types (`KnowledgeGraph.triplet_types`), indexed by `edge_triplet_type`.

        **node_types** *(List[str])*
        : The knowledge graph's node type names, indexed by `node_type`.

        Returns
        -------

        **x** *(torch.Tensor, shape: [n, embedding_dimensions])*
        : Output embeddings, in the row order of the input.

        Raises
        ------

        **KeyError**
        : If a triplet type of the input has no group in the encoder.
        """
        triplet_to_group, type_map = self._lookup(triplet_types, node_types, x.device)

        if edge_triplet_type.numel() > 0:
            if int(edge_triplet_type.max()) >= triplet_to_group.numel():
                raise KeyError("Some triplet types of the input are not in the given `triplet_types`.")
            group = triplet_to_group[edge_triplet_type]
            if bool((group < 0).any()):
                unknown = sorted({tuple(triplet_types[i]) for i in edge_triplet_type[group < 0].unique().tolist()})
                raise KeyError(f"Triplet types not known when the encoder was created: {unknown}")
        else:
            group = edge_triplet_type

        structure = self._grouped_graph(edge_index, group, type_map[node_type], x.shape[0],
                                        (edge_index, edge_triplet_type, node_type))
        return self._propagate(x, structure)


    def forward(self,
                x_dict: Dict[str, Tensor],
                edge_index_dict: Dict[Tuple[str, str, str,], Tensor]
                ) -> Dict[str, Tensor]:
        """
        Forward pass of the GNN encoder on per-node-type inputs.

        The input is gathered into a single edge list (node rows offset by node type, in the order
        of `x_dict`); `forward_homogeneous` takes that form directly. The `self` triplet types are
        not used as edges: the self-loop convolution is applied to every node.

        Arguments
        ---------

        **x_dict** *(Dict[str, Tensor])*
        : Key (str): node type
        : Value (Tensor): [node_count for the node_type, embedding_dimension]
        : PyTorch Geometric equivalent to node_embeddings.

        **edge_index_dict: Dict[Tuple[str, str, str,], Tensor])*
        : Key (Tuple[str, str, str,]): Tuple[head_type, edge_type, tail_type]
        : Value (Tensor): [head_index, tail_index] for the corresponding head_type and tail_type
        : PyTorch Geometric equivalent to triplet_type.

        Returns
        -------

        **x_dict** *(Dict[str, Tensor])*
        : Key (str): node type
        : Value (Tensor): [node_count for the node_type, embedding_dimension]
        : PyTorch Geometric equivalent to node_embeddings.

        Raises
        ------

        **KeyError**
        : If a triplet type of the input has no group in the encoder.
        """
        node_types = list(x_dict.keys())
        if not node_types:
            return {}
        offsets: Dict[str, int] = {}
        total = 0
        for node_type in node_types:
            offsets[node_type] = total
            total += x_dict[node_type].shape[0]

        x = torch.cat([x_dict[node_type] for node_type in node_types], dim = 0)
        device = x.device

        keys = [key for key in edge_index_dict if key[1] != "self"]
        tensors = [edge_index_dict[key] for key in keys]
        unknown = [key for key in keys if tuple(key) not in self.group_of]
        if unknown:
            raise KeyError(f"Triplet types not known when the encoder was created: {unknown}")

        if keys:
            edge_index = torch.cat([torch.stack([e[0] + offsets[k[0]], e[1] + offsets[k[2]]]) for k, e in zip(keys, tensors)], dim = 1)
            group = torch.cat([torch.full((e.shape[1],), self.group_of[tuple(k)], dtype = torch.long, device = device)
                               for k, e in zip(keys, tensors)])
        else:
            edge_index = torch.empty((2, 0), dtype = torch.long, device = device)
            group = torch.empty(0, dtype = torch.long, device = device)

        unknown_type = len(self.node_types)
        node_type = torch.cat([torch.full((x_dict[nt].shape[0],), self._node_type_index.get(nt, unknown_type),
                                          dtype = torch.long, device = device) for nt in node_types])

        structure = self._grouped_graph(edge_index, group, node_type, total,
                                        tuple(tensors) + tuple((nt, x_dict[nt].shape[0]) for nt in node_types))
        x = self._propagate(x, structure)

        return {node_type: x[offsets[node_type]:offsets[node_type] + x_dict[node_type].shape[0]] for node_type in node_types}


    # ------------------------------------------------------------------ layers
    def _apply_layer(self, layer: nn.Module, x: Tensor, structure: GroupedGraph) -> Tensor:
        return layer(x, structure, self)


    def _propagate(self, x: Tensor, structure: GroupedGraph) -> Tensor:
        """
        Apply the layers. Each layer is followed by a residual addition of the layer input (when the
        shapes match), and by a LeakyReLU activation except after the last layer.

        Without the residual connection, the layers (near-affine maps shared by all nodes of a type)
        collapse every node's output onto one shared direction, so after the decoder's
        L2-normalization all node embeddings become indistinguishable and link prediction is at
        chance (see fixes/gnn_encoder_degradation.txt, BUG 2).
        """
        input_dimensions = getattr(self, "input_dimensions", None)
        if input_dimensions is not None and x.shape[1] != input_dimensions:
            raise ValueError(f"The {self.__class__.__name__} expects input embeddings of {input_dimensions} dimensions, but got {x.shape[1]}.")

        for i, layer in enumerate(self.convolutions):
            residual = x
            x = self._apply_layer(layer, x, structure)
            if x.shape == residual.shape:
                x = x + residual
            if i < len(self.convolutions) - 1:
                x = F.leaky_relu(x)

        return x


    def node_type_terms(self, structure: GroupedGraph, root: Tensor, bias: Tensor, x: Tensor) -> Tensor:
        """
        `x[v] @ root[type(v)] + bias[type(v)]` for every row `v`, where `root` and `bias` are given for
        the known node types (the unknown node types get 0).
        """
        root = torch.cat([root, root.new_zeros((1,) + root.shape[1:])])
        bias = torch.cat([bias, bias.new_zeros((1,) + bias.shape[1:])])
        return structure.per_type_matmul(x, root) + bias.index_select(0, structure.node_type)


    # ------------------------------------------------------------------ checkpoints
    def upgrade_state_dict(self, state_dict: Dict[str, Tensor], prefix: str = "") -> Dict[str, Tensor]:
        """
        Convert, in place, a checkpoint of an earlier (per-triplet-type `HeteroConv`) version of the
        encoder to the current parameters. Returns `state_dict`. Encoders without an earlier version
        return it unchanged.
        """
        return state_dict


    def _upgrade_state_dict_hook(self, state_dict, prefix, *args, **kwargs):
        self.upgrade_state_dict(state_dict, prefix)


    def _convert_heteroconv_state_dict(self, state_dict: Dict[str, Tensor], prefix: str, convert) -> Dict[str, Tensor]:
        """
        Shared part of `upgrade_state_dict`: find the `HeteroConv` keys
        (`convolutions.<layer>.convs.<head___edge___tail>.<parameter>`), and call
        `convert(new_parameters, layer, triplet_type, parameter_name, value)` for each of them, starting
        from the current parameters (kept for the triplet types absent from the checkpoint).
        """
        marker = prefix + "convolutions."
        old_keys = [key for key in state_dict if key.startswith(marker) and ".convs.<" in key]
        if not old_keys:
            return state_dict
        if self.group_by != "triplet_type":
            raise ValueError("This checkpoint was saved by the per-triplet-type encoder of an earlier KGATE version: "
                             "load it with `group_by = \"triplet_type\"`.")

        current = {key: value.detach().clone() for key, value in self.state_dict(prefix = prefix).items() if key.startswith(marker)}
        ignored = set()
        for key in old_keys:
            value = state_dict.pop(key)
            if isinstance(value, nn.parameter.UninitializedParameter):
                continue
            layer, rest = key[len(marker):].split(".convs.<", 1)
            triplet_name, parameter = rest.split(">.", 1)
            triplet_type = tuple(triplet_name.split("___"))
            if triplet_type[1] != "self" and triplet_type not in self.group_of or \
                    triplet_type[1] == "self" and triplet_type[0] not in self.self_group_of_type:
                ignored.add(triplet_type)
                continue
            convert(current, f"{marker}{layer}.", triplet_type, parameter, value.to(next(iter(current.values())).device))

        if ignored:
            logging.warning(f"Checkpoint parameters of triplet types unknown to the encoder were ignored: {sorted(ignored)}")
        state_dict.update(current)
        return state_dict



def _uniform(shape: Tuple[int, ...], bound: float, device) -> nn.Parameter:
    return nn.Parameter(torch.empty(shape, device = device).uniform_(-bound, bound))



class _GroupedSAGELayer(nn.Module):
    """
    One GraphSAGE layer per group (PyG `SAGEConv` with mean aggregation, for every group at once).

    For a group `g` and a node `v`: `W_l^g mean_{u in N_g(v)} x_u + b^g + W_r^g x_v`; the self-loop
    group computes `W_l^s x_v + b^s + W_r^s x_v`. Weights are stored as [group, in, out].
    """

    def __init__(self, group_count: int, self_count: int, in_dimensions: int, out_dimensions: int, device):
        super().__init__()
        # Same initialization as PyG Linear (kaiming uniform, a = sqrt(5)): U(-1/sqrt(in), 1/sqrt(in))
        bound = 1 / math.sqrt(in_dimensions)
        self.lin_l = _uniform((group_count, in_dimensions, out_dimensions), bound, device)
        self.bias = _uniform((group_count, out_dimensions), bound, device)
        self.lin_r = _uniform((group_count, in_dimensions, out_dimensions), bound, device)
        self.self_lin_l = _uniform((self_count, in_dimensions, out_dimensions), bound, device)
        self.self_bias = _uniform((self_count, out_dimensions), bound, device)
        self.self_lin_r = _uniform((self_count, in_dimensions, out_dimensions), bound, device)


    def forward(self, x: Tensor, s: GroupedGraph, encoder: GNN) -> Tensor:
        out_dimensions = self.lin_l.shape[2]
        if s.edge_index.shape[1] > 0:
            # Mean of the neighbors of each (group, destination) pair, then one grouped product
            neighbors = x.new_zeros((s.destination_node.numel(), x.shape[1])).index_add_(0, s.destination_inverse, x.index_select(0, s.edge_index[0]))
            neighbors = neighbors / s.destination_count.unsqueeze(1).to(x.dtype)
            messages = grouped_matmul(neighbors, s.destination_ptr, self.lin_l)
            aggregated = messages.new_zeros((s.node_count, out_dimensions)).index_add_(0, s.destination_node, messages)
        else:
            aggregated = None

        # Root and bias terms of every group towards the node's type, plus the self-loop group
        presence = encoder.group_presence[:-1].to(self.lin_r.dtype)
        self_index = encoder.self_group_index[:-1]
        root = torch.einsum("tg,gio->tio", presence, self.lin_r) + self.self_lin_l[self_index] + self.self_lin_r[self_index]
        bias = presence @ self.bias + self.self_bias[self_index]
        out = encoder.node_type_terms(s, root, bias, x)
        if aggregated is not None:
            out = out + aggregated.to(out.dtype)

        return out / encoder.group_divisor.index_select(0, s.node_type).unsqueeze(1).to(out.dtype)



class _GroupedGATv2Layer(nn.Module):
    """
    One GATv2 layer (single head) per group (PyG `GATv2Conv` without self-loops, for every group at once).

    For a group `g`, an edge `u -> v` has the attention logit `a^g . LeakyReLU(W_l^g x_u + b_l^g + W_r^g x_v + b_r^g)`,
    normalized by a softmax over the incoming edges of `v` in group `g`, and `v` receives
    `sum_u alpha_uv (W_l^g x_u + b_l^g) + b^g`. The self-loop group (a single edge, of weight 1)
    computes `W_s x_v + b_s`.
    """

    def __init__(self, group_count: int, self_count: int, in_dimensions: int, out_dimensions: int, device,
                 negative_slope: float = 0.2):
        super().__init__()
        self.negative_slope = negative_slope
        # Same initialization as GATv2Conv: glorot weights and attention, PyG Linear biases, zero output bias
        glorot = math.sqrt(6.0 / (in_dimensions + out_dimensions))
        bound = 1 / math.sqrt(in_dimensions)
        self.lin_l = _uniform((group_count, in_dimensions, out_dimensions), glorot, device)
        self.lin_l_bias = _uniform((group_count, out_dimensions), bound, device)
        self.lin_r = _uniform((group_count, in_dimensions, out_dimensions), glorot, device)
        self.lin_r_bias = _uniform((group_count, out_dimensions), bound, device)
        self.att = _uniform((group_count, out_dimensions), math.sqrt(6.0 / (1 + out_dimensions)), device)
        self.bias = nn.Parameter(torch.zeros(group_count, out_dimensions, device = device))
        self.self_lin = _uniform((self_count, in_dimensions, out_dimensions), glorot, device)
        self.self_bias = _uniform((self_count, out_dimensions), bound, device)


    def forward(self, x: Tensor, s: GroupedGraph, encoder: GNN) -> Tensor:
        out_dimensions = self.lin_l.shape[2]
        if s.edge_index.shape[1] > 0:
            _, source_node, _, _, source_ptr = s.source
            source_inverse, destination_inverse, edge_ptr = s.sorted_edges
            pair_count = s.destination_node.numel()
            # Transformed features of each (group, source) and (group, destination) pair
            x_l = grouped_affine(x.index_select(0, source_node), source_ptr, self.lin_l, self.lin_l_bias)
            x_r = grouped_affine(x.index_select(0, s.destination_node), s.destination_ptr, self.lin_r, self.lin_r_bias)

            # Per edge (sorted by group): attention logit a^g . LeakyReLU(x_l + x_r), one grouped product
            x_j = x_l.index_select(0, source_inverse)
            hidden = F.leaky_relu(x_j + x_r.index_select(0, destination_inverse), self.negative_slope)
            logits = grouped_matmul(hidden, edge_ptr, self.att.unsqueeze(-1)).squeeze(-1)
            alpha = softmax(logits, destination_inverse, num_nodes = pair_count)
            pairs = x_j.new_zeros((pair_count, out_dimensions)).index_add_(0, destination_inverse, x_j * alpha.unsqueeze(1))
            aggregated = pairs.new_zeros((s.node_count, out_dimensions)).index_add_(0, s.destination_node, pairs)
        else:
            aggregated = None

        presence = encoder.group_presence[:-1].to(self.bias.dtype)
        self_index = encoder.self_group_index[:-1]
        bias = presence @ self.bias + self.self_bias[self_index]
        out = encoder.node_type_terms(s, self.self_lin[self_index], bias, x)
        if aggregated is not None:
            out = out + aggregated.to(out.dtype)

        return out / encoder.group_divisor.index_select(0, s.node_type).unsqueeze(1).to(out.dtype)



class GATEncoder(GNN):
    def __init__(self,
                edge_types: List[Tuple[str, str, str]],
                embedding_dimensions: int,
                gat_layer_count: int = 2,
                aggregation: Literal["sum", "mean"] = "mean",
                group_by: Literal["triplet_type", "relation"] = "triplet_type",
                input_dimensions: int | None = None,
                device: torch.device | Literal["cuda", "cpu"] = "cuda"):
        """
        Implementation of Graph Attention Network model detailed in the paper referenced below.

        This class inherits from the GNN class. It inherits its attributes as well.

        Each layer applies one single-head GATv2 convolution per group of edges (see `GNN` for the
        grouping), without self-loops in the attention, plus a self-loop linear transformation, and
        aggregates them. All groups are computed at once (fused), which gives the same model as a
        PyTorch Geometric `HeteroConv` of `GATv2Conv(add_self_loops = False)` with `group_by =
        "triplet_type"`, but much faster when there are many triplet types.

        References
        ----------

        * Shaked Brody, Uri Alon, Eran Yahav

            `How attentive are graph attention networks?`

            <https://arxiv.org/abs/2105.14491>

            International Conference on Learning Representations (2022).

        Arguments
        ---------

        **edge_types** *(List[Tuple[str, str, str]])*
        : List of triplet types in the form (head node type, edge, tail node type).

        **embedding_dimensions** *(int)*
        : Dimensions of the output node embeddings (and of the hidden layers).

        **gat_layer_count** *(int, default to 2)*
        : Number of layers the convolution will be made in.

        **aggregation** *(Literal["sum", "mean"], default to "mean")*
        : The aggregation scheme to use for grouping node embeddings generated by different edges.

        **group_by** *(Literal["triplet_type", "relation"], default to "triplet_type")*
        : One convolution per triplet type, or per relation (shared by its triplet types).

        **input_dimensions** *(int, optional)*
        : Dimensions of the input node embeddings. Defaults to `embedding_dimensions`.

        **device** *(torch.device or Literal["cuda", "cpu"], default to "cuda")*
        : Device on which the parameters are initialized.

        Attributes
        ----------

        **layer_count** *(int)*
        : Number of layers the convolution will be made in.

        **input_dimensions** *(int)*
        : Dimensions of the input node embeddings.

        **convolutions** *(nn.ModuleList)*
        : One module per layer, holding the weights of every group as [group, in, out] tensors.

        """
        super().__init__(edge_types, aggregation, group_by, device)
        if self.aggregation not in FUSED_AGGREGATIONS:
            raise ValueError(f"Aggregation must be within [`sum`, `mean`] for the GAT encoder, but got {aggregation!r}.")
        self.layer_count = gat_layer_count
        self.input_dimensions = input_dimensions or embedding_dimensions

        for layer in range(gat_layer_count):
            self.convolutions.append(_GroupedGATv2Layer(len(self.groups), self.self_group_count,
                                                        self.input_dimensions if layer == 0 else embedding_dimensions,
                                                        embedding_dimensions, device))


    def upgrade_state_dict(self, state_dict, prefix = ""):
        def convert(current, layer_prefix, triplet_type, parameter, value):
            if triplet_type[1] == "self":
                g = self.self_group_of_type[triplet_type[0]]
                if parameter == "lin_l.weight":
                    current[layer_prefix + "self_lin"][g] = value.T
                elif parameter in ("lin_l.bias", "bias"):
                    # The self-loop output is W_l x + b_l + b: both biases are summed
                    key = layer_prefix + "self_bias"
                    if (key, g) not in seen:
                        current[key][g] = 0.0
                        seen.add((key, g))
                    current[key][g] += value
                return  # lin_r and att do not matter for a single self-loop edge
            g = self.group_of[triplet_type]
            target = {"lin_l.weight": "lin_l", "lin_r.weight": "lin_r", "lin_l.bias": "lin_l_bias",
                      "lin_r.bias": "lin_r_bias", "att": "att", "bias": "bias"}.get(parameter)
            if target is None:
                return
            current[layer_prefix + target][g] = value.T if target in ("lin_l", "lin_r") else value.reshape(-1)

        seen = set()
        return self._convert_heteroconv_state_dict(state_dict, prefix, convert)



class GCNEncoder(GNN):
    def __init__(self,
                edge_types: List[Tuple[str, str, str]],
                embedding_dimensions: int,
                gcn_layer_count: int = 2,
                aggregation: Literal["sum", "mean"] = "mean",
                group_by: Literal["triplet_type", "relation"] = "triplet_type",
                input_dimensions: int | None = None,
                device: torch.device | Literal["cuda", "cpu"] = "cuda"):
        """
        Implementation of GraphSAGE model detailed in the paper referenced below.

        This class inherits from the GNN class. It inherits its attributes as well.

        Each layer applies one GraphSAGE convolution (mean of the neighbors) per group of edges (see
        `GNN` for the grouping), plus a self-loop convolution, and aggregates them. All groups are
        computed at once (fused), which gives the same model as a PyTorch Geometric `HeteroConv` of
        `SAGEConv` with `group_by = "triplet_type"`, but much faster when there are many triplet types.

        References
        ----------
        * William L. Hamilton, Zhitao Ying and Jure Leskovec

            `Inductive Representation Learning on Large Graphs`

            <https://arxiv.org/pdf/1706.02216>

            In Neural Information Processing Systems, 2017.

        Arguments
        ---------

        **edge_types** *(List[Tuple[str, str, str]])*
        : List of triplet types in the form (head node type, edge, tail node type).

        **embedding_dimensions** *(int)*
        : Dimensions of the output node embeddings (and of the hidden layers).

        **gcn_layer_count** *(int, default to 2)*
        : Number of layers the convolution will be made in.

        **aggregation** *(Literal["sum", "mean"], default to "mean")*
        : The aggregation scheme to use for grouping node embeddings generated by different edges.

        **group_by** *(Literal["triplet_type", "relation"], default to "triplet_type")*
        : One convolution per triplet type, or per relation (shared by its triplet types).

        **input_dimensions** *(int, optional)*
        : Dimensions of the input node embeddings. Defaults to `embedding_dimensions`.

        **device** *(torch.device or Literal["cuda", "cpu"], default to "cuda")*
        : Device on which the parameters are initialized.

        Attributes
        ----------

        **layer_count** *(int)*
        : Number of layers the convolution will be made in.

        **input_dimensions** *(int)*
        : Dimensions of the input node embeddings.

        **convolutions** *(nn.ModuleList)*
        : One module per layer, holding the weights of every group as [group, in, out] tensors.

        """
        super().__init__(edge_types, aggregation, group_by, device)
        if self.aggregation not in FUSED_AGGREGATIONS:
            raise ValueError(f"Aggregation must be within [`sum`, `mean`] for the GCN encoder, but got {aggregation!r}.")
        self.layer_count = gcn_layer_count
        self.input_dimensions = input_dimensions or embedding_dimensions

        for layer in range(gcn_layer_count):
            self.convolutions.append(_GroupedSAGELayer(len(self.groups), self.self_group_count,
                                                       self.input_dimensions if layer == 0 else embedding_dimensions,
                                                       embedding_dimensions, device))


    def upgrade_state_dict(self, state_dict, prefix = ""):
        def convert(current, layer_prefix, triplet_type, parameter, value):
            if triplet_type[1] == "self":
                g, names = self.self_group_of_type[triplet_type[0]], {"lin_l.weight": "self_lin_l", "lin_l.bias": "self_bias", "lin_r.weight": "self_lin_r"}
            else:
                g, names = self.group_of[triplet_type], {"lin_l.weight": "lin_l", "lin_l.bias": "bias", "lin_r.weight": "lin_r"}
            target = names.get(parameter)
            if target is not None:
                current[layer_prefix + target][g] = value.T if parameter.endswith("weight") else value

        return self._convert_heteroconv_state_dict(state_dict, prefix, convert)



class RGCNEncoder(GNN):
    def __init__(self,
                edge_types: List[Tuple[str, str, str]],
                embedding_dimensions: int,
                rgcn_layer_count: int = 2,
                num_bases: int | None = None,
                input_dimensions: int | None = None,
                device: torch.device | Literal["cuda", "cpu"] = "cuda"):
        """
        Implementation of the Relational Graph Convolutional Network detailed in the paper referenced below.

        This class inherits from the GNN class. It inherits its attributes as well. Its edges are
        always grouped per relation (`group_by = "relation"`).

        Each layer is one `RGCNConv`: for every relation, the neighbors' embeddings are averaged and
        transformed by a relation-specific weight matrix, and a root (self-loop) weight is applied to
        the node itself. The `self` triplet types added by the GNN interface are therefore not used
        as edges, the root weight playing this role.

        Messages flow from the head to the tail of each triplet, as in the other KGATE encoders.
        To also propagate information from tails to heads, add reverse edges to the knowledge graph.

        References
        ----------
        * Michael Schlichtkrull, Thomas N. Kipf, Peter Bloem, Rianne van den Berg, Ivan Titov and Max Welling

            `Modeling Relational Data with Graph Convolutional Networks`

            <https://arxiv.org/abs/1703.06103>

            In The Semantic Web (ESWC), 2018.

        Arguments
        ---------

        **edge_types** *(List[Tuple[str, str, str]])*
        : List of triplet types in the form (head node type, edge, tail node type).
        : One relation weight is created per distinct edge name.

        **embedding_dimensions** *(int)*
        : Dimensions of the output node embeddings (and of the hidden layers).

        **rgcn_layer_count** *(int, default to 2)*
        : Number of RGCN layers.

        **num_bases** *(int, optional)*
        : If set, the relation weights are a combination of `num_bases` shared basis matrices
        : (basis decomposition), which reduces the number of parameters when there are many relations.

        **input_dimensions** *(int, optional)*
        : Dimensions of the input node embeddings. Defaults to `embedding_dimensions`.

        **device** *(torch.device or Literal["cuda", "cpu"], default to "cuda")*
        : Device on which the convolutions are initialized.

        Attributes
        ----------

        **layer_count** *(int)*
        : Number of layers.

        **relation_to_index** *(Dict[str, int])*
        : Index of each edge name in the relation weights.

        **relation_count** *(int)*
        : Number of relations (distinct edge names, excluding the `self` loops).

        **convolutions** *(nn.ModuleList of torch_geometric.nn.RGCNConv)*
        : List of all convolutions.
        : RGCNConv documentation: <https://pytorch-geometric.readthedocs.io/en/2.7.0/generated/torch_geometric.nn.conv.RGCNConv.html>

        """
        super().__init__(edge_types, aggregation = "mean", group_by = "relation", device = device)
        self.layer_count = rgcn_layer_count

        self.relation_to_index: Dict[str, int] = {name: index for index, name in enumerate(self.groups)}
        self.relation_count = max(1, len(self.groups))

        self.input_dimensions = input_dimensions or embedding_dimensions

        for layer in range(rgcn_layer_count):
            convolution = RGCNConv( in_channels = self.input_dimensions if layer == 0 else embedding_dimensions,
                                    out_channels = embedding_dimensions,
                                    num_relations = self.relation_count,
                                    num_bases = num_bases,
                                    aggr = "mean"
                                    ).to(device)
            self.convolutions.append(convolution)


    def _apply_layer(self, layer: nn.Module, x: Tensor, structure: GroupedGraph) -> Tensor:
        return layer(x, structure.edge_index, structure.group)



class HeteroGNN(GNN):
    """
    Base class for encoders made of PyTorch Geometric heterogeneous layers (e.g. `HeteroConv` or
    `HGTConv`), which take per-node-type features and per-triplet-type edge lists.

    `forward(x_dict, edge_index_dict)` applies the modules of `convolutions` in turn, each followed by
    a residual addition of its input (when the shapes match) and a LeakyReLU activation (except after
    the last one). The `KnowledgeGraph` gives these encoders the per-type input, including the
    (node type, "self", node type) self-loop triplet types listed in `edge_types`.
    """
    homogeneous_input = False

    def forward(self,
                x_dict: Dict[str, Tensor],
                edge_index_dict: Dict[Tuple[str, str, str,], Tensor]
                ) -> Dict[str, Tensor]:
        for i, conv in enumerate(self.convolutions):
            residual = x_dict
            x_dict = conv(x_dict, edge_index_dict)
            x_dict = {
                key: (x_dict[key] + residual[key] if key in residual and x_dict[key].shape == residual[key].shape else x_dict[key])
                for key in x_dict
            }
            if i < len(self.convolutions) - 1:
                x_dict = {key: F.leaky_relu(x) for key, x in x_dict.items()}

        return x_dict



class HGTEncoder(HeteroGNN):
    def __init__(self,
                metadata: Tuple[List[str], List[Tuple[str, str, str]]],
                embedding_dimensions: int,
                hgt_layer_count: int,
                device: str
                ):
        super().__init__(metadata[1])
        self.layer_count = hgt_layer_count

        for _ in range(hgt_layer_count):
            self.convolutions.append(
                HGTConv(in_channels = -1,
                        out_channels = embedding_dimensions).to(device)
            )
