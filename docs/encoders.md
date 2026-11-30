# Encoders

KGATE implements several encoders and allows you to use any model using [PyTorch Geometric](https://github.com/pyg-team/pytorch_geometric)'s models. In KGATE, an **encoder** is a module that takes any kind of numeric features as input and transform it into embeddings of the desired size that the **decoder** uses to reconstruct the graph. If you are looking for models to learn an initial representation of the graph before launching the autoencoder training, head over to the **[preprocessors](./preprocessors.md)** page.

Currently implemented encoders:
* [GNN](./reference/api_encoders.md#gnn)
* [GATEncoder](./reference/api_encoders.md#gatencoder)
* [GCNEncoder](./reference/api_encoders.md#gcnencoder)
* [RGCNEncoder](./reference/api_encoders.md#rgcnencoder)
<!--[NewEncoderName](./reference/api_encoders.md#newencodername)-->


The **GCN** and **GAT** encoders apply one GraphSAGE (`SAGEConv`) or single-head GATv2 (`GATv2Conv`) convolution per group of edges, plus a self-loop convolution, and average them for each node (as a PyTorch Geometric `HeteroConv` would). The edges are grouped according to `group_by` in `[model.encoder]`:

* `triplet_type` (default): one convolution per triplet type (head type, edge, tail type), and one self-loop convolution per node type.
* `relation`: one convolution per relation (edge name), shared by all its triplet types (e.g. both directions of a relation between two node types, whose neighbors are then averaged together), and a single self-loop convolution. This divides the number of encoder parameters by the average number of triplet types per relation, and lets the rare triplet types share the weights of their relation.

All the convolutions of a layer are computed at once ("fused") on a single edge list built directly from the knowledge graph's triplets, with scatter operations and grouped matrix products, so the cost of a layer barely depends on the number of triplet types. The grouped products use the `pyg-lib` extension (`pyg_lib.ops.segment_matmul`, built for the installed PyTorch and CUDA versions) when it is installed, and a loop over the groups otherwise. Checkpoints saved by the former per-triplet-type `HeteroConv` encoders are converted when loaded (with `group_by = "triplet_type"`).

The **RGCN** encoder (`name = "RGCN"` in `[model.encoder]`) uses a single PyTorch Geometric `RGCNConv` per layer on the same single edge list (one weight matrix per relation, optionally decomposed on `rgcn_num_bases` basis matrices). With `pyg-lib`, `RGCNConv` transforms all relations with a single segmented matrix product; without it, it processes the relations one after the other.

Messages flow from head to tail in every encoder. To also propagate information from tails to heads, add reverse edges to the knowledge graph.

## Encoder input on dense graphs

With `subgraph_sampling = "k_hop"`, the encoder runs on the k-hop neighborhood of the nodes of each batch. On dense graphs (e.g. PrimeKG), this neighborhood is (nearly) the whole graph, and extracting it at each batch dominates the training time. When the k-hop subgraph of the first batch covers at least `full_graph_threshold` (default 0.8) of the training graph's nodes, KGATE uses the whole training graph as encoder input for every batch instead: its structure is computed once and kept on the device. `subgraph_sampling = "full"` always uses the whole training graph.

During evaluation, the encoder runs once on the whole graph restricted to the **training** triplets, so that the evaluated triplets are never used for message passing.

Setting `mixed_precision = true` in `[training]` runs the forward passes in bfloat16 on CUDA GPUs that support it.

## Build your own encoder

The built-in encoders inherit from the [GNN](./reference/api_encoders.md#gnn) class, which groups the edges, runs the layers stored in its `convolutions` property on a single edge list (`forward_homogeneous`), and adds the residual connections and activations. To build an encoder from PyTorch Geometric heterogeneous layers instead (e.g. `HeteroConv`), inherit from [HeteroGNN](./reference/api_encoders.md#heterognn): it receives per-node-type features and per-triplet-type edge lists, including a (node type, "self", node type) self-loop triplet type for every node type in `edge_types`.

Register your custom encoder like so:

```python
import torch
from typing import List, Literal, Tuple
from kgate import Architect
from kgate.encoders import HeteroGNN
from torch_geometric.nn import HeteroConv, GATConv

# We want to test the original GATConv layer and not the GATv2Conv used by KGATE
class MyCustomEncoder(HeteroGNN):
   def __init__(self,
               edge_types: List[Tuple[str, str, str]],
               embedding_dimensions: int,
               gnn_layer_count: int = 2,
               aggregation: Literal["sum", "mean", "min", "max", "cat", None] = "sum",
               device: torch.device | Literal["cuda", "cpu"] = "cuda"):
      super().__init__(edge_types, aggregation)
      self.layer_count = gnn_layer_count

      for layer in range(gnn_layer_count):
         conv = HeteroConv(
         {edge_type: GATConv(   in_channels = -1,
                                out_channels = embedding_dimensions,
                                add_self_loops = False)
                             for edge_type in self.edge_types},
                             aggr = self.aggregation
         ).to(device)
         self.convolutions.append(conv)

architect = Architect(config_path = "my/super/config.toml")

edge_types = architect.kg_train.triplet_types
gnn_layers = architect.config["model"]["encoder"]["gnn_layer_number"]

architect.encoder = MyCustomEncoder(edge_types = edge_types,
                                    embedding_dimensions = architect.encoder_node_embedding_dimensions,
                                    gnn_layer_count = gnn_layers)

# The custom encoder is registered and will be used regardless of the model set in the configuration
architect.train_model()
```
