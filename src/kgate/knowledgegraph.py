"""
Class to represent a Knowledge Graph in KGATE.
Heavily inspired from TorchKGE's Knowledge Graph class,
though expanded to take into account triplets and node types.

"""

import logging
from collections import defaultdict
from itertools import combinations
from math import ceil
from typing import Dict, Tuple, List, Literal

import numpy as np
import pandas as pd
from tqdm import tqdm

import torch
from torch import tensor, Tensor, cat
import torch.nn as nn
from torch.utils.data import Dataset

from torch_geometric.data import HeteroData
from torch_geometric.utils import k_hop_subgraph

import torchkge

from .utils import get_dictionary_mapping

logging.basicConfig(
    level = logging.INFO,  
    format = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)


class EncoderInput:
    def __init__(self,
                x_dict: Dict[str, Tensor] | None,
                edge_list: Dict[Tuple[str, str, str], Tensor] | None,
                node_mapping: Dict[str, Tensor] | None,
                seed_mapping: Dict[str, Tensor] | None,
                full_graph: bool = False,
                global_order: bool = False,
                *,
                x: Tensor | None = None,
                homogeneous_edge_index: Tensor | None = None,
                edge_triplet_type: Tensor | None = None,
                node_index: Tensor | None = None,
                node_type: Tensor | None = None,
                triplet_types: List[Tuple[str, str, str]] | None = None,
                node_type_names: List[str] | None = None):
        """
        Object simulating the needed part of HeteroData to be fed to a Pytorch Geometric encoder from a subsampling according to a given batch.

        It comes in one of two forms, depending on the encoder's `homogeneous_input` attribute:

        - homogeneous (`x`, `homogeneous_edge_index`, `edge_triplet_type`, `node_index`, `node_type`), for the
          encoders that process a single feature matrix and edge list (GCN, GAT, RGCN). It is built directly
          from `graphindices`, without splitting the triplets per triplet type. The per-node-type fields are
          then None.
        - per node type (`x_dict`, `edge_list`, `node_mapping`, `seed_mapping`), for the encoders working on
          PyTorch Geometric heterogeneous inputs (`homogeneous_input = False`, e.g. HGT).

        Use `run` to apply an encoder to either form.
    
        Arguments
        ---------
        
        **x_dict** *(Dict[str, Tensor])*
        : Key (str): node type
        : Value (Tensor): [node_count for the node_type, embedding_dimension]
        : PyTorch Geometric equivalent to node_embeddings.
        
        **edge_list** *(Dict[Tuple[str, str, str], Tensor])*
        : Pytorch Geometric equivalent to `graphindices`.
        : Each key is the tuple representing the triplet type, and the tensors are of shape [2,n] where n is the number of triplets of this type.
        
        **node_mapping**: *(Dict[str, Tensor])*
        : Dictionary allowing the mapping of all nodes within the `x_dict` to their global index in the knowledge graph.

        **seed_mapping**: *(Dict[str, Tensor])*
        : Dictionary containing the same mapping as above, but only for nodes used to generate the input.

        **full_graph** *(bool, default to False)*
        : Whether the input is the whole (masked) graph.

        **global_order** *(bool, default to False)*
        : Whether the rows of the encoder output, concatenated in node type order, are in global node index order.

        **x** *(Tensor, shape: [n, embedding_dimension], optional)*
        : Homogeneous form: input embeddings of the nodes of the (sub)graph.

        **homogeneous_edge_index** *(Tensor, dtype: torch.long, shape: [2, e], optional)*
        : Homogeneous form: head and tail of each triplet, as row indices of `x`.

        **edge_triplet_type** *(Tensor, dtype: torch.long, shape: [e], optional)*
        : Homogeneous form: knowledge graph triplet type index of each triplet (`graphindices[3]`).

        **node_index** *(Tensor, dtype: torch.long, shape: [n], optional)*
        : Homogeneous form: global node index of each row of `x`.

        **node_type** *(Tensor, dtype: torch.long, shape: [n], optional)*
        : Homogeneous form: node type index of each row of `x`.

        **triplet_types** *(List[Tuple[str, str, str]], optional)*
        : Homogeneous form: the knowledge graph's triplet types, indexed by `edge_triplet_type`.

        **node_type_names** *(List[str], optional)*
        : Homogeneous form: the knowledge graph's node type names, indexed by `node_type`.

        Attributes
        ----------
        
        **x_dict** *(Dict[str, Tensor])*
        : Key (str): node type
        : Value (Tensor): [node_count for the node_type, embedding_dimension]
        : PyTorch Geometric equivalent to node_embeddings.
        
        **edge_list** *(Dict[Tuple[str, str, str], Tensor])*
        : Pytorch Geometric equivalent to `graphindices`.
        : Each key is the tuple representing the triplet type, and the tensors are of shape [2,n] where n is the number of triplets of this type.
        
        **node_mapping**: *(Dict[str, Tensor])*
        : Dictionary allowing the mapping of all nodes within the `x_dict` to their global index in the knowledge graph.

        **seed_mapping**: *(Dict[str, Tensor])*
        : Dictionary containing the same mapping as above, but only for nodes used to generate the input.
        
        """
        
        self.x_dict = x_dict
        self.edge_index = edge_list
        self.node_mapping = node_mapping
        self.seed_mapping = seed_mapping
        # True when the input is the whole graph (see `KnowledgeGraph.get_full_graph_encoder_input`):
        # `node_mapping` then lists every node of each type, in local index order.
        self.full_graph = full_graph
        # True when concatenating `node_mapping` in key order gives every global node index in
        # order (`arange(node_count)`): the concatenated encoder output is then directly indexed
        # by global node index.
        self.global_order = global_order

        self.x = x
        self.homogeneous_edge_index = homogeneous_edge_index
        self.edge_triplet_type = edge_triplet_type
        self.node_index = node_index
        self.node_type = node_type
        self.triplet_types = triplet_types
        self.node_type_names = node_type_names


    @property
    def homogeneous(self) -> bool:
        """Whether the input is in the homogeneous form."""
        return self.x is not None


    def run(self, encoder: nn.Module) -> Tuple[Tensor, Tensor | None]:
        """
        Apply `encoder` to this input.

        Returns
        -------

        **embeddings** *(Tensor, shape: [n, encoder_output_dimension])*
        : The encoder output, one row per input node.

        **global_index** *(Tensor, dtype: torch.long, shape: [n], or None)*
        : The global node index of each row, or None if the rows are already in global node order
        (row `i` is node `i`, for every node of the knowledge graph).
        """
        if self.homogeneous:
            output = encoder.forward_homogeneous(self.x, self.homogeneous_edge_index, self.edge_triplet_type, self.node_type,
                                                 triplet_types = self.triplet_types, node_types = self.node_type_names)
            return output, (None if self.global_order else self.node_index)

        encoder_output: Dict[str, Tensor] = encoder(self.x_dict, self.edge_index)
        node_types = [node_type for node_type in self.node_mapping if node_type in encoder_output]
        output = torch.cat([encoder_output[node_type] for node_type in node_types])
        if self.global_order and len(node_types) == len(self.node_mapping):
            return output, None

        return output, torch.cat([self.node_mapping[node_type] for node_type in node_types]).to(output.device)


    def __repr__(self):
        if self.homogeneous:
            return (f"{self.__class__.__name__}(x: [{self.x.size(0)},{self.x.size(1)}], "
                    f"edges: {self.homogeneous_edge_index.size(1)}, full_graph: {self.full_graph})")
        x_repr = "\n\t".join([
            f"{node}: {{ [{embedding.size(0)},{embedding.size(1)}] }}" 
            for node, embedding in self.x_dict.items()
            ])
        edge_repr = "\n\t".join([
            f"{edge}: {edge_index}"
            for edge, edge_index in self.edge_index.items()
        ])
        mapping_repr = "\n\t".join([
            f"{node_type}: {index}"
            for node_type, index in self.node_mapping.items()
        ])

        message = f"""{self.__class__.__name__} (
                    x_dict: {{
                        {x_repr}
                    }}

                    edge_index: {{
                        {edge_repr}
                    }}

                    mapping: {{
                        {mapping_repr}
                    }})"""

        return message

class KnowledgeGraphEmbeddings(nn.Module):
    node_embeddings: nn.ParameterList
    edge_embeddings: nn.Parameter
    

class KnowledgeGraph(Dataset):
    def __init__(self,
                dataframe: pd.DataFrame
                        | None = None,
                graphindices: Tensor
                        | None = None,
                metadata: pd.DataFrame
                        | None = None,
                triplet_types: List[Tuple[str, str, str]]
                        | None = None,
                node_to_index: Dict[str, int]
                        | None = None, 
                edge_to_index: Dict[str, int]
                        | None = None,
                node_type_to_index: Dict[str, int]
                        | None = None
                        ):
        """
        KGATE representation of a Knowledge Graph.

        Arguments
        ---------

        **dataframe** *(pd.DataFrame, default to None)*
        : Dataframe representing the KG as a set of triplets, with at least three columns: head, tail and edge.
        : The values are the identifiers of the nodes and edges

        **graphindices** *(torch.Tensor, shape: [4, triplet_count], default to None)*
        : Tensor of containing every true triplet in the knowledge graph.
        : The four rows correspond to:
            : 0. `head_indices`: the index of the head node of the triplet
            : 1. `tail_indices`: the index of the tail node of the triplet
            : 2. `edge_indices`: the index of the edge type of the triplet
            : 3. `triplet_types`: the index of the triplet type

        **metadata** *(pd.DataFrame, default to None)*
        : The metadata dataframe to associate to the knowledge graph.
        : It must have at least two columns: "id" mapping to the node identifiers of the dataframe, and "type" representing the node type.
        : Additional metadata can be added.

        **triplet_types** *(List[Tuple[str, str, str]], default to None)*
        : List of all the triplet types in the graph represented as tuples (head_node_type, edge_type, tail_node_type).

        **node_to_index** *(Dict[str, int], default to None)*
        : Dictionary mapping the node identifier to their index in the knowledge graph.

        **edge_to_index** *(Dict[str, int], default to None)*
        : Dictionary mapping the edge identifier to their index in the knowledge graph.

        **node_type_to_index** *(Dict[str, int], default to None)*
        : Dictionary mapping the node type to their index in the knowledge graph.

        Attributes
        ----------

        **graphindices** *(torch.Tensor, shape: [4, triplet_count])*
        : Tensor of containing every true triplet in the knowledge graph.
        : The four rows correspond to:
            : 0. `head_indices`: the index of the head node of the triplet
            : 1. `tail_indices`: the index of the tail node of the triplet
            : 2. `edge_indices`: the index of the edge type of the triplet
            : 3. `triplet_types`: the index of the triplet type

        **metadata** *(pd.DataFrame)*
        : The metadata dataframe to associate to the knowledge graph.
        : It must have at least two columns: "id" mapping to the node identifiers of the dataframe, and "type" representing the node type.
        : Additional metadata can be added.

        **triplet_types** *(List[Tuple[str, str, str]])*
        : List of all the triplet types in the graph represented as tuples (head_node_type, edge_type, tail_node_type).

        **node_to_index** *(Dict[str, int], default to None)*
        : Dictionary mapping the node identifier to their index in the knowledge graph.

        **edge_to_index** *(Dict[str, int], default to None)*
        : Dictionary mapping the edge identifier to their index in the knowledge graph.

        **node_type_to_index** *(Dict[str, int], default to None)*
        : Dictionary mapping the node type to their index in the knowledge graph.

        **triplet_count** *(int)*
        : Total number of triplets in the knowledge graph.

        **node_count** *(int)*
        : Total number of nodes in the knowledge graph.

        **edge_count** *(int)*
        : Total number of edges in the knowledge graph.

        **node_types** *(torch.Tensor, shape: [node_count], dtype: torch.long)*
        : The type index (see `node_type_to_index`) of each node in the knowledge graph.

        **node_type_to_global** *(Dict[str, Tensor])*
        : Mapping of each node type to the tensor of global indices of the nodes of that type.

        **global_to_local_indices** *(torch.Tensor, shape: [node_count], dtype: torch.long)*
        : For each node (global index), its local index within the nodes of its node type.
        : Nodes without a type are mapped to -1.

        **train_mask** *(torch.Tensor, shape: [triplet_count], dtype: torch.bool)*
        : Boolean mask with the indices of triplets belonging to the training set.
        
        **validation_mask** *(torch.Tensor, shape: [triplet_count], dtype: torch.bool)*
        : Boolean mask with the indices of triplets belonging to the validation set.
        
        **test_mask** *(torch.Tensor, shape: [triplet_count], dtype: torch.bool)*
        : Boolean mask with the indices of triplets belonging to the test set.
        

        Raises
        ------

        **AssertionError #1**
        : If `dataframe` is not given, `graphindices`, `triplet_types`, `node_to_index`, `edge_to_index` and `node_type_to_index` must be provided.

        **AssertionError #2**
        : The `graphindices` parameter must be a 2D tensor of shape [4, triplet_count].

        """
        
        if dataframe is None:
            assert  graphindices is not None and \
                    node_to_index is not None and \
                    edge_to_index is not None and \
                    triplet_types is not None and \
                    node_type_to_index is not None, "If `dataframe` is not given, `graphindices`, `triplet_types`, `node_to_index`, `edge_to_index` and `node_type_to_index` must be provided."

        if graphindices is not None:
            assert graphindices.size(0) == 4, "The `graphindices` parameter must be a 2D tensor of size [4, triplet_count]."
            self.graphindices = graphindices.long()
        else:
            self.graphindices = tensor([], dtype = torch.long)


        self.triplet_types: List[Tuple[str, str, str]] = triplet_types or []
        self.triplet_type_to_index: Dict[Tuple[int, int, int], int] = {}
        self.node_to_index = node_to_index or get_dictionary_mapping(dataframe, nodes = True)
        self.node_type_to_index: Dict[str, int] = node_type_to_index or {"Node": 0}
        self.edge_to_index = edge_to_index or get_dictionary_mapping(dataframe, nodes = False)

        self.metadata = None
        if metadata is not None:
            self.add_metadata(metadata)
            self._identity = "id" # private attribute, for more info refer to identity property

        if dataframe is None:
            # The mapping is done on the absolute index of nodes. However, subgraphs don't have all the nodes
            # Thus, we must initialize the tensor at -1 to avoid downstream issue with the node_type 0 being 
            # broadcasted to missing nodes in subgraphs.
            self.node_types = torch.ones(self.node_count, dtype = torch.long).neg()

            # Build triplet_type_to_index from the supplied triplet_types list,
            for position, (head_type, edge_name, tail_type) in enumerate(self.triplet_types):
                key = (
                    self.node_type_to_index[head_type],
                    self.edge_to_index[edge_name],
                    self.node_type_to_index[tail_type],
                )
                self.triplet_type_to_index[key] = position

            for triplet_type in self.triplets.unique():
                head_node_type, tail_node_type = self.triplet_types[triplet_type][0], self.triplet_types[triplet_type][2]
                triplet_graphindices = self.graphindices[:, self.triplets == triplet_type]
                self.node_types[triplet_graphindices[0]] = self.node_type_to_index[head_node_type]
                self.node_types[triplet_graphindices[1]] = self.node_type_to_index[tail_node_type]

        else:
            if metadata is not None:
                mapping_dataframe = pd.merge(dataframe,
                                            metadata.add_prefix("head_"),
                                            how = "left",
                                            left_on = "head",
                                            right_on = "head_id")
                mapping_dataframe = pd.merge(mapping_dataframe,
                                            metadata.add_prefix("tail_"),
                                            how = "left",
                                            left_on = "tail",
                                            right_on = "tail_id",
                                            suffixes = (None, "_tail"))
                mapping_dataframe.drop([i for i in mapping_dataframe.columns if "id" in i], axis = 1, inplace=True)

                dataframe_node_types = list(set(mapping_dataframe['head_type'].unique()).union(set(mapping_dataframe['tail_type'].unique())))
                self.node_type_to_index = {node_type: i for i, node_type in enumerate(sorted(dataframe_node_types))}
            else:
                mapping_dataframe = dataframe

            triplet_type_counter = 0
            self.node_types = torch.ones(self.node_count, dtype = torch.long).neg()

            for edge_name, group in mapping_dataframe.groupby("edge"):
                edge_index = self.edge_to_index[edge_name]
                if metadata is not None:
                    source_types = group["head_type"].unique()
                    target_types = group["tail_type"].unique()
                else:
                    source_types = target_types = ["Node"]

                for source_type in source_types:
                    for target_type in target_types:
                        if metadata is not None:
                            subset = group[
                                (group["head_type"] == source_type) &
                                (group["tail_type"] == target_type)
                            ]
                        else:
                            subset = group

                        # Skip if there are no edges in this group
                        if subset.empty: 
                            continue 

                        source = subset["head"].map(self.node_to_index).values
                        source = tensor(source).unsqueeze(0).long()
                        target = subset["tail"].map(self.node_to_index).values
                        target = tensor(target).unsqueeze(0).long()

                        triplets = torch.cat([
                            source,
                            target,
                            tensor(edge_index).repeat(len(subset)).unsqueeze(0),
                            tensor(triplet_type_counter).repeat(len(subset)).unsqueeze(0)
                        ], dim = 0)

                        self.graphindices = torch.cat([
                            self.graphindices,
                            triplets
                        ], dim = 1)

                        source_type_index = self.node_type_to_index[source_type]
                        tail_type_index = self.node_type_to_index[target_type]
                        self.node_types[source] = source_type_index
                        self.node_types[target] = tail_type_index

                        edge_type = (source_type, edge_name, target_type)
                        self.triplet_types.append(edge_type)
                        self.triplet_type_to_index[(source_type_index, edge_index, tail_type_index)] = triplet_type_counter
                        triplet_type_counter += 1
        
        self.node_type_to_global: Dict[str, Tensor] = {}
        self.global_to_local_indices = torch.ones(self.node_count, dtype = torch.long).neg()

        for triplet_type_counter, node_type in enumerate(self.node_type_to_index):
            global_index = (self.node_types == triplet_type_counter).nonzero(as_tuple = True)[0]
            self.node_type_to_global[node_type] = global_index
            self.global_to_local_indices[global_index] = torch.arange(global_index.size(0))

        self.train_mask = self.validation_mask = self.test_mask = torch.zeros(self.triplet_count, dtype = torch.bool)

        self._embeddings = KnowledgeGraphEmbeddings()

        self.sanity_check(raise_on_error=True)

    def __len__(self):
        return self.triplet_count
    
    
    def __getitem__(self, index) -> Tensor:
        return self.graphindices[:, index]
    
    @property
    def embeddings(self) -> KnowledgeGraphEmbeddings:
        return self._embeddings

    @embeddings.setter
    def embeddings(self, new_embeddings: Tuple[nn.ParameterList, nn.Parameter]) -> None:
        node_embeddings, edge_embeddings = new_embeddings
        self.node_embeddings = node_embeddings
        self.edge_embeddings = edge_embeddings

    @property
    def node_embeddings(self) -> nn.ParameterList:
        """
        The latent representation of the knowledge graph, learned during training. 
        Each node is associated with a vector.
        """
        return self.embeddings.node_embeddings

    @node_embeddings.setter
    def node_embeddings(self, new_embeddings: nn.ParameterList) -> None:
        assert isinstance(new_embeddings, nn.ParameterList), f"Node embeddings must be torch.nn.ParameterList, but got {type(new_embeddings)}"
        assert len(new_embeddings) == len(self.node_type_to_index.keys()), f"The node embedding list must have as many entries as there are node types, but found {len(new_embeddings)} entries for {len(self.node_type_to_index.keys())} node types."
        # also validate that there are the same number of vectors in each type
        self.embeddings.node_embeddings = new_embeddings

    @property
    def edge_embeddings(self) -> nn.Parameter:
        """
        The latent representation of the knowledge graph, learned during training. 
        Each edge type is associated with a vector.
        """
        return self.embeddings.edge_embeddings

    @edge_embeddings.setter
    def edge_embeddings(self, new_embeddings: nn.Parameter) -> None:
        assert isinstance(new_embeddings, nn.Parameter), f"Edge embeddings must be torch.nn.Parameter, but got {type(new_embeddings)}"
        assert len(new_embeddings) == len(self.edge_to_index.keys()), f"The edge embeddings must have as many entries as there are edge types."

        self.embeddings.edge_embeddings = new_embeddings


    @property
    def tail_idx(self) -> Tensor:
        """
        TorchKGE alias for tail_indices
        
        """
        return self.tail_indices
    
    
    @property
    def relations(self) -> Tensor:
        """
        TorchKGE alias for edge_indices
        
        """
        return self.edge_indices


    @property
    def head_indices(self) -> Tensor:
        """
        Tensor of the head indices for all triplets contained in this knowledge graph.
        
        """
        return self.graphindices[0]
    
    
    @property
    def tail_indices(self) -> Tensor:
        """
        Tensor of the tail indices for all triplets contained in this knowledge graph.
        
        """
        return self.graphindices[1]
    
    
    @property
    def edge_indices(self) -> Tensor:
        """
        Tensor of the edge indices for all triplets contained in this knowledge graph.
        
        """
        return self.graphindices[2]


    @property
    def triplets(self) -> Tensor:
        """
        Tensor of the triplet types indices for all triplets contained in this knowledge graph.
        
        """
        return self.graphindices[3]


    @property
    def edge_list(self) -> Tensor:
        """
        Represents the knowledge graph as an edge list, without using the semantic meaning of the edges.
        
        Tensor of shape [2, triplet_count] where the first row is equivalent to `head_indices` and the second to `tail_indices`.
        
        """
        return self.graphindices[:2]

    @property
    def train_set(self) -> Tensor:
        """
        Slice of `self.graphindices` containing only the triplets present in the training set.
        
        It is a tensor of shape [4, train_set_size]
        """
        return self.graphindices[:, self.train_mask]

    @property
    def validation_set(self) -> Tensor:
        """
        Slice of `self.graphindices` containing only the triplets present in the validation set.
        
        It is a tensor of shape [4, validation_set_size]
        """
        return self.graphindices[:, self.validation_mask]

    @property
    def test_set(self) -> Tensor:
        """
        Slice of `self.graphindices` containing only the triplets present in the test set.
        
        It is a tensor of shape [4, test_set_size]
        """
        return self.graphindices[:, self.test_mask]
    
    @property
    def triplet_count(self) -> int:
        """
        The number of triplets in the knowledge graph
        """
        return self.graphindices.size(1)

    @property
    def node_count(self) -> int:
        """
        The number of nodes in the knowledge graph
        """
        return max(self.node_to_index.values()) + 1

    @property
    def edge_count(self) -> int:
        """
        The number of edges in the knowledge graph
        """
        return max(self.edge_to_index.values()) + 1

    @property
    def identity(self) -> pd.Series:
        """
        Get the Series containing all the identity of the knowledge graph nodes.
        
        The default identity is the node ID, but different values can be set using the `set_identity` method.
        
        """
        if self.metadata is not None:
            return self.metadata[self._identity]
        else:
            return pd.Series([])


    def set_identity(self, new_identity: str) -> None:
        """
        Set the identity of the knowledge graph nodes.
        
        To set an identity, there must be a metadata dataframe given to the knowledge graph, and the identity must correspond to a 
        column name of this metadata dataframe. Identities are useful to explore the knowledge graph without relying solely on meaningless 
        identifiers but on node names instead, for example.
        
        It is best if all values of an identity are unique in order to identify an individual node, though that is not strictly enforced. 
        If that is not the case, functions using identities might have unexpected behavior. To get the dataframe corresponding to the current 
        identity, call the `identity` property.
        
        Arguments
        ---------
        
        **new_identity** *(str)*
        : The name of the new identity, which must exist in the metadata.
        
        Raises
        ------
        
        AssertionError #1**
        : Metadata is required to set an identity.
        
        AssertionError #2**
        : The given identity is not a valid data name.
        
        Warns
        -----
        
        If all values are not unique in the new identity, a warning will be issued.
        
        """
        assert self.metadata is not None, "You need to add metadata in order to set an identity."
        assert new_identity in self.metadata, f"The given identity is not a valid metadata name. Valid names are: {self.metadata.columns}."

        if not self.metadata[new_identity].is_unique:
            logging.warning(f"All values are not unique across identity {new_identity}, which may introduce ambiguities. Unexpected output may come from inference.")
        
        self._identity = new_identity


    def add_metadata(self, metadata: pd.DataFrame) -> None:
        """
        Add a new metadata dataframe to the existing one or create it.
        
        If there is already a metadata dataframe associated with the knowledge graph, the new one must have an identical "id" column to be valid. 
        If there is no metadata, then the given dataframe must contain at least the columns "id" and "type".

        If the node types of the knowledge graph have already been computed (i.e. the graph is fully
        built) and the metadata contains a "type" column, the node types (and the triplet types that
        depend on them) are recomputed from the updated metadata.

        Arguments
        ---------
        
        **metadata** *(pd.DataFrame)*
        : The metadata dataframe to associate to the knowledge graph.

        Raises
        ------
        
        **AssertionError #1**
        : The metadata dataframe must have at least the columns `type` and `id`.
        
        **AssertionError #2**
        : The number of rows in the metadata dataframe must match the number of nodes in the graph.
        
        **AssertionError #3**
        : The metadata dataframe must have an `id` column identical to the existing metadata.
        
        """
        if self.metadata is None:
            assert not set(["type", "id"]).isdisjoint(list(metadata.columns)), f"The metadata dataframe must have at least the columns `type` and `id`, but found only {",".join(list(metadata.columns))}"
            assert metadata.shape[0] == self.node_count, f"The number of rows in the metadata dataframe must match the number of nodes in the graph, but found {metadata.shape[0]} rows for {self.node_count} nodes."
            self.metadata = metadata
        else:
            assert "id" in metadata.columns and (metadata["id"] == self.metadata["id"]).all(), "The metadata dataframe must have an `id` column identical to the existing metadata."
            self.metadata = pd.merge(self.metadata, metadata, on = "id")

        # The graph is only considered built once `node_types` exists (it is
        # created in the constructor, after this method is called for the
        # initial metadata). In that case, the node types derived from the
        # metadata must be recomputed.
        if "type" in self.metadata.columns and getattr(self, "node_types", None) is not None:
            self._recompute_node_types()


    def _recompute_node_types(self) -> None:
        """
        Recompute the node types from the metadata dataframe, along with the
        triplet types that depend on them.

        This is meant to be called on a fully built knowledge graph (see
        `add_metadata`) after its metadata has been updated.
        """
        node_type_by_index = {
            self.node_to_index[node_id]: node_type
            for node_id, node_type in zip(self.metadata["id"], self.metadata["type"])
        }

        self.node_type_to_index = {
            node_type: index for index, node_type in enumerate(sorted(node_type_by_index.values()))
        }
        self.node_types = torch.empty(self.node_count, dtype = torch.long, device = self.graphindices.device)
        for node_index, node_type in node_type_by_index.items():
            self.node_types[node_index] = self.node_type_to_index[node_type]

        self.node_type_to_global = {}
        self.global_to_local_indices = torch.ones(self.node_count, dtype = torch.long).neg()
        for node_type, type_index in self.node_type_to_index.items():
            global_index = (self.node_types == type_index).nonzero(as_tuple = True)[0]
            self.node_type_to_global[node_type] = global_index
            self.global_to_local_indices[global_index] = torch.arange(global_index.size(0))

        index_to_edge_name = {value: key for key, value in self.edge_to_index.items()}
        new_triplet_types: List[Tuple[str, str, str]] = []
        new_triplet_type_to_index: Dict[Tuple[int, int, int], int] = {}
        new_triplet_indices: List[int] = []
        for head, tail, edge in zip(
            self.head_indices.tolist(), self.tail_indices.tolist(), self.edge_indices.tolist()
        ):
            triplet_type = (node_type_by_index[head], index_to_edge_name[edge], node_type_by_index[tail])
            key = (
                self.node_type_to_index[triplet_type[0]],
                self.edge_to_index[triplet_type[1]],
                self.node_type_to_index[triplet_type[2]],
            )
            if key not in new_triplet_type_to_index:
                new_triplet_types.append(triplet_type)
                new_triplet_type_to_index[key] = len(new_triplet_types) - 1
            new_triplet_indices.append(new_triplet_type_to_index[key])

        self.triplet_types = new_triplet_types
        self.triplet_type_to_index = new_triplet_type_to_index
        self.graphindices[3] = torch.tensor(new_triplet_indices, dtype = self.graphindices.dtype, device = self.graphindices.device)


    def get_dataframe(self, include_splits: bool = False) -> pd.DataFrame:
        """
        Returns a Pandas DataFrame with columns ['head', 'tail', 'edge'].

        Returns
        -------
        
        **dataframe** *(pd.DataFrame)*
        : Dataframe with columns ['head', 'tail', 'edge'].
        
        """
        index_to_node = {value: key for key, value in self.node_to_index.items()}
        index_to_edge = {value: key for key, value in self.edge_to_index.items()}

        dataframe = pd.DataFrame(cat((self.head_indices.view(1, -1),
                            self.tail_indices.view(1, -1),
                            self.edge_indices.view(1, -1))).transpose(0, 1).numpy(),
                            columns = ['head', 'tail', 'edge'])

        dataframe['head'] = dataframe['head'].apply(lambda x: index_to_node[x])
        dataframe['tail'] = dataframe['tail'].apply(lambda x: index_to_node[x])
        dataframe['edge'] = dataframe['edge'].apply(lambda x: index_to_edge[x])

        if include_splits:
            dataframe["split"] = "ground_truth"
            # Boolean masks must be numpy arrays for pandas `.loc` (torch tensors
            # are interpreted as a list of labels, not as a mask).
            dataframe.loc[self.train_mask.numpy(), "split"] = "train"
            dataframe.loc[self.validation_mask.numpy(), "split"] = "validation"
            dataframe.loc[self.test_mask.numpy(), "split"] = "test"

        return dataframe
    

    def generate_masks(self,
                split_proportions: Tuple[float, float, float] = (0.8, 0.1, 0.1), 
                sizes: Tuple[int, int, int] | None = None
                ) -> None:
        """
        Generate the masks corresponding to three subsets of the knowledge graph: train, validation, test

        Arguments
        ---------
        
        **split_proportions** *(Tuple[float, float, float], optional, default to (0.8, 0.1, 0.1))*
        : Proportions of the given knowledge graph data that must be attributed 
        respectively to the subsets train, validation and test.
        
        **sizes** *(Tuple[int, int, int], optional, default to None)*
        : Sizes of respectively to the subsets train, validation and test.

        Raises
        ------
        
        **AssertionError #1**
        : The sum of provided sizes must match the number of triplets.
        
        **AssertionError #2**
        : The sum of provided shares (`split_proportions`) must be equal to 1.

        """
        if sizes is not None:
            assert sum(sizes) == self.triplet_count, "The sum of provided sizes must match the number of triplets."
            
            train_mask = cat([
                tensor([1] * (sizes[0])), 
                tensor([0] * (sizes[1] + sizes[2]))
            ]).bool()
            
            validation_mask = cat([
                tensor([0] * sizes[0]),
                tensor([1] * sizes[1]),
                tensor([0] * sizes[2])
            ]).bool()
            
            test_mask = ~(train_mask | validation_mask)
        else:
            assert sum(split_proportions) == 1, "The sum of provided shares (`split_proportions`) must be equal to 1."
            train_mask, validation_mask, test_mask = self.get_mask(split_proportions)
            

        # Ensure the training set has all nodes
        unique_nodes = np.arange(self.node_count)
        unique_train_set_nodes = cat([self.head_indices[train_mask], self.tail_indices[train_mask]]).unique()
        if len(unique_train_set_nodes) < self.node_count:
            missing_nodes = tensor(list(set(unique_nodes.tolist()) - set(unique_train_set_nodes.tolist())),
                                    dtype = torch.long)
            if sizes is not None:
                logging.warning(f"{self.node_count - len(unique_train_set_nodes)} nodes are not present in the training set \
                                after splitting according to given size. To perform the training, a proportion of the missing nodes \
                                will be moved from the validation or test set to the training set.")
                split_proportions = [size*100/sum(sizes) for size in sizes]

            for node in missing_nodes:
                # Tensor of all the indices of triplets where this node is present as either head or tail
                mask_subset = ((self.head_indices == node) |
                                (self.tail_indices == node)).nonzero(as_tuple = False)[:, 0]
                count = len(mask_subset)
                random = torch.randperm(count)

                train_set_size = max(1, int(count * split_proportions[0]))

                # We put some nodes in the train set, then remove them from both validation
                # and test set (they are in either one, but we don't know which one).
                train_mask[mask_subset[random[:train_set_size]]] = True
                validation_mask[mask_subset[random[:train_set_size]]] = False
                test_mask[mask_subset[random[:train_set_size]]] = False
        
        assert not (train_mask & validation_mask & test_mask).any().item()
        
        self.train_mask = train_mask
        self.validation_mask = validation_mask
        self.test_mask = test_mask


    def get_mask(self,
                split_proportions: Tuple[float, float, float]
                ) -> Tuple[Tensor, Tensor, Tensor]:
        """
        Return the proper train, validation and test masks with proportion of each triplet type corresponding to the given values.
        
        This method is called by the `generate_masks` method.

        Arguments
        ---------
        
        **split_proportions: Tuple[float, float, float]
        : Proportions of the given knowledge graph data that must be attributed 
        respectively to the subsets train, validation and test.

        Raises
        ------
        
        **AssertionError #1**
        : The size of the mask subset must correspond to the number of unique edges.
        
        **AssertionError #2**
        : The sum of train, validation and test sets sizes mus correspond to the mask subset size.
        
        **AssertionError #3**
        : The train mask subset and the validation mask subset must not have any common item.

        Returns
        -------
        
        **train_mask** *(torch.Tensor)*
        : Boolean mask representing the train set.
        
        **validation_mask** *(torch.Tensor)*
        : Boolean mask representing the validation set.
        
        **test_mask** *(torch.Tensor)*
        : Boolean mask representing the test set.
            
        """
        unique_edges, edge_counts = self.edge_indices.unique(return_counts = True)

        train_mask = torch.zeros_like(self.edge_indices).bool()
        validation_mask = torch.zeros_like(self.edge_indices).bool()
        for i, edge in enumerate(unique_edges):
            count = edge_counts[i].item()
            random = torch.randperm(count)

            mask_subset = torch.eq(self.edge_indices, edge).nonzero(as_tuple = False)[:, 0]

            assert len(mask_subset) == count
            
            train_set_size = max(1, int(count * split_proportions[0]))
            validation_set_size = min(count - train_set_size, ceil(count * split_proportions[1]))
            test_set_size = count - (train_set_size + validation_set_size)

            assert train_set_size + validation_set_size + test_set_size == count

            train_mask[mask_subset[random[:train_set_size]]] = True
            validation_mask[mask_subset[random[train_set_size:train_set_size + validation_set_size]]] = True

        test_mask = ~(train_mask | validation_mask)
        
        return train_mask, validation_mask, test_mask

    def delete_triplets(self,
                        indices_to_delete: List[int] | torch.Tensor
                        ) -> None:
        """
        Deletes specified triplets from the knowledge graph permanently.

        This does not change the indexing of nodes and edges. Nodes may become isolated if all edges
        leading to them are deleted, but will still exist in the knowledge graph.

        Warning: deleting valid edges from the knowledge graph may lead to a loss of
        ground truth. If you want to remove triplets from the training completely,
        use `remove_triplets_from_training` instead.

        Arguments
        ---------
        **indices_to_delete** *(List[int] or torch.Tensor)*
        : Indices of triplets to delete from the knowledge graph.
        """
        mask = torch.ones(self.graphindices.size(1), dtype=bool)
        mask[indices_to_delete] = False
        self.graphindices = self.graphindices[:, mask]

    def remove_triplets_from_training(self,
                        indices_to_remove: List[int] | torch.Tensor
                        ) -> None:
        """
        Removes specified triplets from all splits (train, validation and test) of the knowledge graph.
        The triplets remain part of the ground truth, but are no longer used during training or evaluation.

        Arguments
        ---------
        **indices_to_remove** *(List[int] or torch.Tensor)*
        : Indices of the triplets to remove from the splits.
        """
        self.train_mask[indices_to_remove] = False
        self.validation_mask[indices_to_remove] = False
        self.test_mask[indices_to_remove] = False
    
    
    def add_triplets(self,
                    new_triplets: torch.Tensor,
                    split: Literal["train", "validation", "test"] | None = None
                    ) -> None:
        """
        Adds new triplets to the Knowledge Graph.

        This method cannot add new nodes or edge types.

        Arguments
        ---------
        **new_triplets** *(torch.Tensor)*
        : Tensor of shape [4, n] where each column represents a triplet (head_index, tail_index, edge_index, triplet_type).
        
        **split** *("train", "validation" or "test", optional)*
        : The split to which the new triplets belong to. If not given, the new triplets will not belong to any split.

        Raises
        ------
        
        **AssertionError**
        : The tensor new_triplets must have shape [4, n].
        
        **ValueError #1**
        : The maximum node index must not be superior to the number of nodes.
        
        **ValueError #2**
        : The maximum triplet type index must not be superior to the number of triplet types.
        
        """
        assert new_triplets.dim() == 2 and new_triplets.size(0) == 4, "new_triplets must have shape [4, n]"

        max_node_index = max(new_triplets[0].max().item(), new_triplets[1].max().item())
        max_triplet_index = new_triplets[3].max().item()

        if max_node_index >= self.node_count:
            raise ValueError(f"The maximum node index ({max_node_index}) is superior to the number of nodes ({self.node_count}).")
        if max_triplet_index >= len(self.triplet_types):
            raise ValueError(f"The maximum triplet index ({max_triplet_index}) is superior to the number of edges ({len(self.triplet_types)}).")

        # Concatenate new triplets to existing ones
        self.graphindices = cat([self.graphindices, new_triplets], dim = 1)

        # Update masks
        positive_mask = torch.ones_like(new_triplets[0]).bool()
        negative_mask = torch.zeros_like(new_triplets[0]).bool()
        self.train_mask = cat([self.train_mask, positive_mask if split == "train" else negative_mask], dim = 0)
        self.validation_mask = cat([self.validation_mask, positive_mask if split == "validation" else negative_mask], dim = 0)
        self.test_mask = cat([self.test_mask, positive_mask if split == "test" else negative_mask], dim = 0)
    

    def add_reverse_edges(self,
                        undirected_edges: List[int]
                        ) -> List[int]:
        """
        Adds reverse triplets for the specified undirected edges in the knowledge graph.
        
        Adds the reverse triplets of the given undirected edge types to the ground truth, so that both 
        (A, edge, B) and (B, edge, A) as well as the reversed variants (A, edge_rev, B) and (B, edge_rev, A) are represented.

        Arguments
        ----------
        
        **undirected_edges: List[int])*
        : List of undirected edges for which reverse triplets should be added.

        Returns
        -------
        
        **reverse_list** *(List[Tuple[int, int]])* 
        : One (original edge index, reverse edge index) pair for each undirected edge processed.
        
        """
        index_to_edge = {value: key for key, value in self.edge_to_index.items()}
        reverse_list = []

        # New triplets list
        new_graphindices = [self.graphindices]
        for edge_index in undirected_edges:
            reverse_edge = f"{index_to_edge[edge_index]}_rev"

            # Check if the edge exists in the graph
            if edge_index not in self.edge_to_index.values():
                logging.warning(f"Edge {edge_index} not found in knowledge graph. Skipping...")
                continue

            edge_triplets = self.graphindices[:, self.graphindices[2] == edge_index]
            triplets_indices: torch.Tensor = edge_triplets[3].unique()
            # Create a new ID for the reverse edge
            reverse_edge_index = self.edge_count
            
            self.edge_to_index[reverse_edge] = reverse_edge_index

            # For each triplet that has this edge type, reverse it
            for triplet_index in triplets_indices:
                original_triplet = self.triplet_types[triplet_index]
                reverse_triplet_index = len(self.triplet_types)

                reverse_triplet = (original_triplet[2], reverse_edge, original_triplet[0])
                if reverse_triplet != original_triplet:
                    self.triplet_types.append(reverse_triplet)
                
                mask = self.graphindices[3] == triplet_index
                subset = self.graphindices[:, mask]

                # Since we are making an undirected edge directed, we need to make sure
                # that both (A, edge, B), (B, edge, A), (A, edge_rev, B) and (B, edge_rev, A)
                # appear in the ground truth. So far this is only the case for (A, edge, B) so
                # we add the rest
                new_heads = subset[1]
                new_tails = subset[0]
                new_triplets = torch.stack([
                        torch.cat([new_heads.repeat(2), new_tails]),
                        torch.cat([new_tails.repeat(2), new_heads]),
                        torch.cat([subset[2], tensor(reverse_edge_index).repeat(subset.size(1) * 2)]),
                        torch.cat([subset[3], tensor(reverse_triplet_index).repeat(subset.size(1) * 2)])
                    ])

                new_graphindices.append(new_triplets)
                
            reverse_list.append((edge_index, reverse_edge_index))

        self.graphindices = cat(new_graphindices, dim = 1)

        return reverse_list


    def remove_duplicate_triplets(self) -> None:
        """
        Remove duplicate triplets from a knowledge graph for each edge and keep only unique triplets.

        This function processes each edge separately, identifies unique triplets based on head and tail indices, 
        and retains only the unique triplets by filtering out duplicates.
        
        The function also updates a dictionary `pair_dictionary` which holds pairs of head and tail indices for each edge 
        along with their original indices in the dataset.
        """
        pair_dictionary = {}  # Dictionary to store pairs for each edge
        indices_to_keep = torch.tensor([], dtype = torch.long)  # Tensor to store indices of triplets to keep

        head_indices, tail_indices, edge_indices = self.head_indices, self.tail_indices, self.edge_indices

        # Process each edge
        for edge_type_index in tqdm(range(self.edge_count)):
            # Create a mask for the current edge
            mask = (edge_indices == edge_type_index)

            # Extract pairs of head and tail indices for the current edge
            original_indices = torch.arange(head_indices.size(0))[mask]
            pairs = torch.stack((head_indices[mask],
                                tail_indices[mask]),
                                dim = 1)
            pairs = torch.sort(pairs,
                                dim = 1).values
            pairs = torch.cat([pairs,
                                original_indices.unsqueeze(1)],
                                dim = 1)

            # Create a dictionary entry for the edge with pairs
            pair_dictionary[edge_type_index] = pairs

            # Identify unique triplets and their original indices
            unique_triplets, indices, counts = torch.unique(pairs[:, :2],
                                                            dim = 0,
                                                            sorted = True,
                                                            return_inverse = True,
                                                            return_counts = True)
            _, sorted_indices = torch.sort(indices, stable = True)
            cum_sum = counts.cumsum(0)
            cum_sum = torch.cat((torch.tensor([0]), cum_sum[:-1]))
            first_indices = sorted_indices[cum_sum]

            # Retrieve original indices of first unique entries
            adjusted_indices = pairs[first_indices, 2]

            # Accumulate unique indices globally
            indices_to_keep = torch.cat((indices_to_keep, adjusted_indices))

            # Logging duplicate information
            if len(pairs) - len(unique_triplets) > 0:
                logging.info(f"{len(pairs) - len(unique_triplets)} duplicates found. Keeping {len(unique_triplets)} unique triplets for edge {edge_type_index}")
        
        keep = torch.zeros(self.triplet_count, dtype=torch.bool)
        keep[indices_to_keep] = True
        self.remove_triplets_from_training(~keep)


    def get_pairs(  self,
                    edge_type_index: int,
                    split: Literal["train", "validation", "test"] | None = None
                    ) -> Tensor:
        """
        Give back the node pair associated to an edge.

        References
        ----------
        
        Function copied from TorchKGE.

        Arguments
        ---------
        
        **edge_type_index** *(int)*
        : Index of the edge type to get the node pair of.
        
        **split** *("train", "validation" or "test", optional)*
        : If given, only the triplets belonging to this split are considered.

        Returns
        -------
        
        **node_pair** *(torch.Tensor, shape: [2, n])*
        : The head and tail indices of the triplets with the given edge type,
        : the first row being the head indices and the second the tail indices.
        
        """
        if split is not None:
            split_mapping = {
                "train": self.train_mask,
                "validation": self.validation_mask,
                "test": self.test_mask
            }
            mask = (self.edge_indices == edge_type_index) & split_mapping[split]
        else:
            mask = (self.edge_indices == edge_type_index)

        return self.graphindices[:2, mask]
        
        
    def duplicates( self,
                    theta_first_edge_type: float = 0.8,
                    theta_second_edge_type: float = 0.8,
                    reverse_edges_list: List[int] 
                        | None = None
                    ) -> Tuple[List[Tuple[int, int]], List[Tuple[int, int]]]:
        """
        Return the duplicate and reverse duplicate edges as explained 
        in paper by Akrami et al.

        References
        ----------
        
        * Farahnaz Akrami, Mohammed Samiul Saeef, Quingheng Zhang.
        
            `Realistic Re-evaluation of Knowledge Graph Completion Methods: 
            An Experimental Study.`
        
            <https://arxiv.org/pdf/2003.08001.pdf>
        
            SIGMOD’20, June 14–19, 2020, Portland, OR, USA

        Arguments
        ---------
        
        **theta_first_edge_type** *(float, default to 0.8)*
        : First threshold (see paper).
        
        **theta_second_edge_type** *(float, default to 0.8)*
        : Second threshold (see paper).
        
        **reverse_edges_list** *(List[int], optional, default to None)*
        : List of known reverse edges.

        Returns
        -------
        
        **duplicates** *(List[Tuple[int, int]])*
        : List of pairs giving duplicate edges.
        
        **reverse_duplicates** *(List[Tuple[int, int]])*
        : List of pairs giving reverse duplicate edges.
        
        """
        if reverse_edges_list is None:
            reverse_edges_list = []

        pair_dictionnary = dict()
        reverse_pair_dictionnary = dict()
        triplets_count_per_edge_type = dict()

        head_indices, tail_indices, edge_indices = self.head_indices, self.tail_indices, self.edge_indices

        for edge_type_index in tqdm(range(self.edge_count)):
            mask = (edge_indices == edge_type_index)
            triplets_count_per_edge_type[edge_type_index] = mask.sum().item()

            pairs = cat((head_indices[mask].view(-1, 1),
                        tail_indices[mask].view(-1, 1)),
                        dim = 1)

            pair_dictionnary[edge_type_index] = set([(head_index.item(),
                                                    tail_index.item())
                                                    for head_index, tail_index
                                                    in pairs])
            reverse_pair_dictionnary[edge_type_index] = set([(tail_index.item(),
                                                            head_index.item())
                                                            for head_index, tail_index
                                                            in pairs])

        logging.info("Finding duplicate edges")

        duplicates: List[Tuple[int, int]] = []
        reverse_duplicates: List[Tuple[int, int]] = []

        list_of_edge_indices = list(combinations(range(self.edge_count), 2))

        for first_edge_type, second_edge_type in tqdm(list_of_edge_indices):
            duplicate_triplets_proportion_first_edge_type = len(pair_dictionnary[first_edge_type].intersection(pair_dictionnary[second_edge_type])) / triplets_count_per_edge_type[first_edge_type]
            duplicate_triplets_proportion_second_edge_type = len(pair_dictionnary[first_edge_type].intersection(pair_dictionnary[second_edge_type])) / triplets_count_per_edge_type[second_edge_type]

            if duplicate_triplets_proportion_first_edge_type > theta_first_edge_type and duplicate_triplets_proportion_second_edge_type > theta_second_edge_type:
                duplicates.append((first_edge_type, second_edge_type))

            if (first_edge_type, second_edge_type) not in reverse_edges_list:
                duplicate_triplets_proportion_first_edge_type = len(pair_dictionnary[first_edge_type].intersection(reverse_pair_dictionnary[second_edge_type])) / triplets_count_per_edge_type[first_edge_type]
                duplicate_triplets_proportion_second_edge_type = len(pair_dictionnary[first_edge_type].intersection(reverse_pair_dictionnary[second_edge_type])) / triplets_count_per_edge_type[second_edge_type]

                if duplicate_triplets_proportion_first_edge_type > theta_first_edge_type and duplicate_triplets_proportion_second_edge_type > theta_second_edge_type:
                    reverse_duplicates.append((first_edge_type, second_edge_type))

        logging.info("Duplicate edges: {}".format(len(duplicates)))
        logging.info("Reverse duplicate edges: "
                "{}\n".format(len(reverse_duplicates)))

        return duplicates, reverse_duplicates


    def cartesian_product_edges(self,
                                theta: float = 0.8
                                ) -> List[int]:
        """
        Return the cartesian product edges as explained in paper by 
        Akrami et al.

        References
        ----------
        
        * Farahnaz Akrami, Mohammed Samiul Saeef, Quingheng Zhang.
            
            `Realistic Re-evaluation of Knowledge Graph Completion Methods: An 
            Experimental Study.`
            
            <https://arxiv.org/pdf/2003.08001.pdf>
        
            SIGMOD’20, June 14–19, 2020, Portland, OR, USA

        Arguments
        ---------
        
        **theta** *(float, default to 0.8)*
        : Threshold used to compute the cartesian product edges.

        Returns
        -------
        
        **selected_edges** *(List[int])*
        : List of edge indices that are cartesian product edges 
        (see paper for details).

        """
        selected_edges = []

        head_indices, tail_indices, edge_indices = self.head_indices, self.tail_indices, self.edge_indices

        head_nodes = dict()
        tail_nodes = dict()
        triplets_count_per_edge_type = dict()

        for edge_type_index in tqdm(range(self.edge_count)):
            mask = (edge_indices == edge_type_index)
            triplets_count_per_edge_type[edge_type_index] = mask.sum().item()

            head_nodes[edge_type_index] = set(head_index.item()
                                                for head_index
                                                in head_indices[mask])
            tail_nodes[edge_type_index] = set(tail_index.item()
                                                for tail_index
                                                in tail_indices[mask])

            if triplets_count_per_edge_type[edge_type_index] / (len(head_nodes[edge_type_index]) * len(tail_nodes[edge_type_index])) > theta:
                selected_edges.append(edge_type_index)

        return selected_edges


    # Attributes holding derived caches (device copies, masked triplets, full-graph
    # encoder structures). They are rebuilt on demand and never pickled.
    _CACHE_ATTRIBUTES = ("_encoder_graph_cache", "_device_tensor_cache", "_homogeneous_layout_cache")

    # Maximum number of (mask, device) entries kept in the encoder graph cache.
    _ENCODER_GRAPH_CACHE_SIZE = 4


    def __getstate__(self):
        state = self.__dict__.copy()
        for attribute in self._CACHE_ATTRIBUTES:
            state.pop(attribute, None)
        return state


    @staticmethod
    def _normalize_device(device: torch.device | str) -> torch.device:
        """Make `cuda` and `cuda:<current>` compare equal."""
        device = torch.device(device)
        if device.type == "cuda" and device.index is None:
            device = torch.device("cuda", torch.cuda.current_device())
        return device


    def _device_tensor(self, name: str, device: torch.device) -> Tensor:
        """
        Copy of the tensor attribute `name` on `device`, cached until the attribute is replaced.
        """
        source = getattr(self, name)
        if self._normalize_device(source.device) == device:
            return source

        cache = self.__dict__.setdefault("_device_tensor_cache", {})
        key = (name, str(device))
        entry = cache.get(key)
        if entry is None or entry[0] is not source:
            entry = (source, source.to(device))
            cache[key] = entry

        return entry[1]


    def _get_encoder_graph_cache(self, mask: Tensor | None, device: torch.device) -> dict:
        """
        Cached per-(mask, device) data used to build encoder inputs:

        - `graphindices`: the masked triplets, on `device`;
        - `full_graph`: the full-graph encoder structure (built lazily, see `get_full_graph_encoder_input`);
        - `dense`: per `full_graph_threshold`, whether the k-hop subgraphs of a batch were found to
          cover the masked graph enough to use the full graph instead;
        - `node_total`: the number of nodes appearing in the masked triplets;
        - `neighbor_csr`: the undirected CSR adjacency used by `neighbor` sampling (built lazily,
          see `_build_sample_csr`);
        - `homogeneous_full_graph`: the full-graph structure of the homogeneous encoder input (built
          lazily, see `get_full_graph_encoder_input`).

        The mask object itself is kept alive in the cache, so identity comparison is a safe key.
        Entries are invalidated when `graphindices` is replaced (e.g. after `delete_triplets`).
        """
        cache = self.__dict__.setdefault("_encoder_graph_cache", [])

        for entry in cache:
            if entry["mask"] is mask and entry["device"] == device and entry["source"] is self.graphindices:
                return entry

        graphindices = self.graphindices if mask is None else self.graphindices[:, mask.to(self.graphindices.device)]

        entry = {
            "mask": mask,
            "device": device,
            "source": self.graphindices,
            "graphindices": graphindices.to(device),
            "full_graph": None,
            "dense": {},
            "node_total": None,
            "neighbor_csr": None,
            "homogeneous_full_graph": None,
        }
        cache.append(entry)
        if len(cache) > self._ENCODER_GRAPH_CACHE_SIZE:
            cache.pop(0)

        return entry


    def _build_full_graph_structure(self, graphindices: Tensor) -> Tuple[Dict, Dict, Dict, bool]:
        """
        Build the edge index dictionary, node mapping and seed mapping of the full graph
        made of `graphindices` (plus every node of the knowledge graph), on the device of
        `graphindices`. The local row of a node in its node type is its local index
        (`global_to_local_indices`), so that `x_dict` can directly be the embedding tables.
        """
        device = graphindices.device
        global_to_local = self._device_tensor("global_to_local_indices", device)

        edge_index_dict: Dict[Tuple[str, str, str], Tensor] = {}

        head_local = global_to_local[graphindices[0]]
        tail_local = global_to_local[graphindices[1]]

        type_order = torch.argsort(graphindices[3], stable = True)
        unique_types, type_counts = torch.unique_consecutive(graphindices[3][type_order], return_counts = True)
        start = 0
        for triplet_index, count in zip(unique_types.tolist(), type_counts.tolist()):
            segment = type_order[start:start + count]
            start += count
            edge_index_dict[self.triplet_types[triplet_index]] = torch.stack([head_local[segment], tail_local[segment]], dim = 0)

        node_mapping: Dict[str, Tensor] = {}
        seed_mapping: Dict[str, Tensor] = {}
        for node_type in self.node_type_to_index:
            global_index = self.node_type_to_global[node_type].to(device)
            node_mapping[node_type] = global_index

            positions = torch.arange(global_index.size(0), device = device)
            edge_index_dict[(node_type, "self", node_type)] = torch.stack([positions, positions], dim = 0)
            seed_mapping[node_type] = positions

        concatenated = torch.cat(list(node_mapping.values())) if node_mapping else torch.empty(0, dtype = torch.long, device = device)
        global_order = bool(concatenated.numel() == self.node_count
                            and torch.equal(concatenated, torch.arange(self.node_count, device = device)))

        return edge_index_dict, node_mapping, seed_mapping, global_order


    def _homogeneous_layout(self, device: torch.device) -> dict:
        """
        Row layout of the homogeneous encoder input: the node embedding tables concatenated in node
        type index order (`_flat_node_embeddings`). Cached per device until `node_types` is replaced.

        - `node_index`: global node index of each row;
        - `global_to_row`: row of each global node index;
        - `global_order`: whether row `i` is node `i` (single node type, or type-contiguous indices);
        - `node_type`: node type index of each row;
        - `node_type_names`: node type names, indexed by node type index.
        """
        cache = self.__dict__.setdefault("_homogeneous_layout_cache", {})
        entry = cache.get(str(device))
        if entry is not None and entry["source"] is self.node_types:
            return entry

        ordered_types = sorted(self.node_type_to_index, key = self.node_type_to_index.get)
        node_index = torch.cat([self.node_type_to_global[node_type] for node_type in ordered_types]).long().to(device)
        global_to_row = torch.empty(self.node_count, dtype = torch.long, device = device)
        global_to_row[node_index] = torch.arange(node_index.numel(), device = device)
        global_order = bool(node_index.numel() == self.node_count
                            and torch.equal(node_index, torch.arange(self.node_count, device = device)))

        node_type_names = [None] * (max(self.node_type_to_index.values(), default = -1) + 1)
        for node_type, type_index in self.node_type_to_index.items():
            node_type_names[type_index] = node_type

        entry = {"source": self.node_types, "node_index": node_index, "global_to_row": global_to_row, "global_order": global_order,
                 "node_type": self.node_types.to(device)[node_index], "node_type_names": node_type_names}
        cache[str(device)] = entry
        return entry


    def _flat_node_embeddings(self, device: torch.device) -> Tensor:
        """
        The node embeddings of every node type as a single matrix (rows: see `_homogeneous_layout`).
        With a single node type, this is the embedding table itself (no copy).
        """
        tables = [table.to(device) for table in self.node_embeddings]
        return tables[0] if len(tables) == 1 else torch.cat(tables, dim = 0)


    def _homogeneous_encoder_input(self, subgraph: Tensor, subgraph_nodes: Tensor, seed_nodes: Tensor,
                                   device: torch.device) -> EncoderInput:
        """
        Homogeneous encoder input of a sampled subgraph (`subgraph`: [4, e] triplets in global indices),
        whose nodes are `subgraph_nodes` and the seeds (seeds without any triplet only get their root term).
        """
        node_index = torch.unique(torch.cat([subgraph_nodes.to(device), seed_nodes]))
        row_of_global = torch.full((self.node_count,), -1, dtype = torch.long, device = device)
        row_of_global[node_index] = torch.arange(node_index.numel(), device = device)

        layout = self._homogeneous_layout(device)
        rows = layout["global_to_row"][node_index]
        x = self._flat_node_embeddings(device)[rows]

        return EncoderInput(None, None, None, None,
                            x = x, homogeneous_edge_index = row_of_global[subgraph[:2]],
                            edge_triplet_type = subgraph[3], node_index = node_index, node_type = layout["node_type"][rows],
                            triplet_types = self.triplet_types, node_type_names = layout["node_type_names"])


    def get_full_graph_encoder_input(self,
                                     *,
                                     mask: Tensor | None = None,
                                     device: torch.device | str | None = None,
                                     homogeneous: bool = False
                                     ) -> EncoderInput:
        """
        Build the `EncoderInput` of the whole graph (restricted to the triplets selected by `mask`).

        Every node of the knowledge graph is part of the input (nodes without any triplet only get
        their self-loop). The edge structure is computed once per (mask, device) and cached; only
        `x_dict` is rebuilt at each call, and it holds the embedding tables themselves (no copy), so
        that gradients flow directly to them.

        On graphs where the `hop_count`-hop neighborhood of a batch covers most of the graph, this is
        both cheaper than extracting the k-hop subgraph at each batch and the exact receptive field of
        every node.

        Arguments
        ---------

        **mask** *(torch.Tensor, dtype: bool, size: [triplet_count], optional)*
        : Mask to limit the message passing to a given split of the KG (e.g. the training triplets).

        **device** *(torch.device or str, optional)*
        : Device of the returned input. Defaults to the device of the node embeddings.

        **homogeneous** *(bool, default to False)*
        : Build the homogeneous form of the input (see `EncoderInput`), for encoders whose
        `homogeneous_input` attribute is True.

        Returns
        -------

        **encoder_input** *(EncoderInput)*
        : The full-graph encoder input. `node_mapping[node_type]` holds the global indices of every
        node of that type, in local index order, and `seed_mapping[node_type]` is `arange` over them.
        In the homogeneous form, `x` is the concatenated embedding tables and `node_index` the global
        index of each of its rows.
        """
        device = self._normalize_device(device if device is not None else self.node_embeddings[0].device)

        entry = self._get_encoder_graph_cache(mask, device)

        if homogeneous:
            layout = self._homogeneous_layout(device)
            if entry["homogeneous_full_graph"] is None:
                graphindices = entry["graphindices"]
                entry["homogeneous_full_graph"] = (layout["global_to_row"][graphindices[:2]], graphindices[3])
            edge_index, edge_triplet_type = entry["homogeneous_full_graph"]
            return EncoderInput(None, None, None, None, full_graph = True, global_order = layout["global_order"],
                                x = self._flat_node_embeddings(device), homogeneous_edge_index = edge_index,
                                edge_triplet_type = edge_triplet_type, node_index = layout["node_index"],
                                node_type = layout["node_type"], triplet_types = self.triplet_types,
                                node_type_names = layout["node_type_names"])

        if entry["full_graph"] is None:
            entry["full_graph"] = self._build_full_graph_structure(entry["graphindices"])

        edge_index_dict, node_mapping, seed_mapping, global_order = entry["full_graph"]

        x_dict = {
            node_type: self.node_embeddings[self.node_type_to_index[node_type]].to(device)
            for node_type in node_mapping
        }

        return EncoderInput(x_dict, dict(edge_index_dict), dict(node_mapping), dict(seed_mapping),
                            full_graph = True, global_order = global_order)


    def encode_all_nodes(self,
                         encoder: nn.Module,
                         *,
                         mask: Tensor | None = None,
                         mixed_precision: bool = False,
                         device: torch.device | str | None = None
                         ) -> Tensor:
        """
        Run the encoder once on the full graph (restricted to the triplets selected by `mask`) and
        return the embeddings of every node, indexed by global node index.

        This replaces the extraction of the `hop_count`-hop subgraph of every node (in chunks), which
        on dense graphs amounts to running the encoder on (nearly) the whole graph once per chunk.
        It runs without gradient tracking. If the GPU runs out of memory, the pass is retried on CPU.

        Arguments
        ---------

        **encoder** *(GNN)*
        : The encoder, taking `(x_dict, edge_index_dict)` and returning a node type -> embeddings dictionary.

        **mask** *(torch.Tensor, dtype: bool, size: [triplet_count], optional)*
        : The triplets the encoder may pass messages through (e.g. the training triplets when
        evaluating on the validation set). Defaults to every triplet.

        **mixed_precision** *(bool, default to False)*
        : Run the encoder under bfloat16 autocast (CUDA only). The output is returned as float32.

        **device** *(torch.device or str, optional)*
        : Device of the computation and of the output. Defaults to the device of the node embeddings.

        Returns
        -------

        **node_embeddings** *(torch.Tensor, dtype: torch.float, shape: [node_count, encoder_output_dimensions])*
        """
        device = self._normalize_device(device if device is not None else self.node_embeddings[0].device)

        try:
            return self._encode_all_nodes_on(encoder, mask, device, mixed_precision)
        except torch.OutOfMemoryError:
            if device.type != "cuda":
                raise
            logging.warning("Out of GPU memory while encoding the full graph: retrying on CPU (slower).")
            torch.cuda.empty_cache()

        # Moving the module in place keeps the same Parameter objects, so the optimizer
        # references stay valid once it is moved back.
        encoder_device = next(encoder.parameters()).device
        encoder.cpu()
        try:
            embeddings = self._encode_all_nodes_on(encoder, mask, torch.device("cpu"), False)
        finally:
            encoder.to(encoder_device)

        return embeddings.to(device)


    def _encode_all_nodes_on(self,
                             encoder: nn.Module,
                             mask: Tensor | None,
                             device: torch.device,
                             mixed_precision: bool
                             ) -> Tensor:
        encoder_input = self.get_full_graph_encoder_input(mask = mask, device = device,
                                                          homogeneous = getattr(encoder, "homogeneous_input", False))

        with torch.no_grad(), torch.autocast(device_type = device.type,
                                             dtype = torch.bfloat16,
                                             enabled = mixed_precision and device.type == "cuda"):
            output, global_index = encoder_input.run(encoder)

        output = output.float()
        if global_index is None:
            return output

        node_embeddings = torch.zeros((self.node_count, output.shape[1]), device = device, dtype = torch.float)
        node_embeddings[global_index] = output

        return node_embeddings


    def get_encoder_input(  self, 
                            *,
                            seed_nodes: Tensor,
                            hop_count: int,
                            mask: Tensor | None = None,
                            sampling: str = "k_hop",
                            neighbor_fanout: int = 16,
                            full_graph_threshold: float | None = None,
                            homogeneous: bool = False
                            ) -> EncoderInput:
        """
        From a `graphindices`-like tensor and node embeddings, build the `EncoderInput` object that will be fed to the GNN encoder.

        The subgraph extraction runs on the device of the node embeddings, and the masked triplets
        are cached on that device, so that no full copy of the graph is made at each batch.

        Arguments
        ---------
        **seed_nodes** *(torch.Tensor, shape: [batch_size])*
        : Tensor containing the unique nodes that will be the source of the encoder input.

        **hop_count** *(int)*
        : How far the subgraph will be sampled. Must correspond to the number of GNN layers.
        
        **mask** *(torch.Tensor, dtype: bool, size: [triplet_count], optional)*
        : Mask to limit the subgraph to a given sample of the original KG.

        **sampling** *(str, optional)*
        : Subgraph sampling strategy.

        - `k_hop` (default): exact `hop_count`-hop neighborhood of the seeds. On dense graphs the
          neighborhood can cover (nearly) the whole KG, in which case the cost is independent of the
          batch size.
        - `neighbor`: bounded per-hop fanout sampling (the sampling engine behind PyTorch Geometric's
          `NeighborLoader`/`NeighborSampler`), so that the subgraph size stays proportional to the
          batch size even on dense graphs. Requires the `pyg-lib` package.
        - `full`: the whole (masked) graph, without any sampling (see `get_full_graph_encoder_input`).

        **neighbor_fanout** *(int, optional)*
        : Maximum number of neighbors sampled per node per hop. Only used when `sampling` is `neighbor`.
        Defaults to 16.

        **full_graph_threshold** *(float, optional)*
        : Only used with `k_hop` sampling. If the k-hop subgraph of the first batch covers at least this
        fraction of the nodes of the masked graph, the full graph is used for this batch and every
        following one (with the same mask), which avoids extracting a near-complete subgraph at each
        batch. The full graph contains the k-hop neighborhood of every seed, so the seeds' receptive
        field is unchanged. If None (default), the k-hop subgraph is always extracted.

        **homogeneous** *(bool, default to False)*
        : Build the homogeneous form of the input (see `EncoderInput`), for encoders whose
        `homogeneous_input` attribute is True: the sampled triplets are kept as a single edge list
        with their edge index, instead of being split per triplet type.

        Returns
        -------
        
        **encoder_input** *(EncoderInput)*
        : Object simulating the needed part of HeteroData to be fed to a Pytorch Geometric encoder 
        from a subsampling according to a given batch.
        
        """
        device = self._normalize_device(self.node_embeddings[0].device)

        if sampling == "full":
            return self.get_full_graph_encoder_input(mask = mask, device = device, homogeneous = homogeneous)

        if sampling not in ("k_hop", "neighbor"):
            raise ValueError(f"Unknown encoder subgraph sampling strategy {sampling!r}; expected 'k_hop', 'neighbor' or 'full'.")

        seed_nodes = seed_nodes.to(device).long().unique()

        if sampling == "k_hop":
            entry = self._get_encoder_graph_cache(mask, device)

            if full_graph_threshold is not None and entry["dense"].get(full_graph_threshold):
                return self.get_full_graph_encoder_input(mask = mask, device = device, homogeneous = homogeneous)

            subgraph, subgraph_nodes = self._sample_khop_subgraph(
                seed_nodes = seed_nodes,
                hop_count = hop_count,
                graphindices = entry["graphindices"]
            )

            if full_graph_threshold is not None and full_graph_threshold not in entry["dense"]:
                if entry["node_total"] is None:
                    entry["node_total"] = int(entry["graphindices"][:2].unique().numel())
                coverage = subgraph_nodes.numel() / max(1, entry["node_total"])
                entry["dense"][full_graph_threshold] = coverage >= full_graph_threshold
                if entry["dense"][full_graph_threshold]:
                    logging.info(f"The {hop_count}-hop subgraph of a batch covers {coverage:.1%} of the graph's nodes "
                                 f"(threshold: {full_graph_threshold:.1%}): using the full graph as encoder input from now on.")
                    return self.get_full_graph_encoder_input(mask = mask, device = device, homogeneous = homogeneous)
        else:
            subgraph, subgraph_nodes = self._sample_neighbor_subgraph(
                seed_nodes = seed_nodes.cpu(),
                hop_count = hop_count,
                mask = mask,
                neighbor_fanout = neighbor_fanout
            )
            subgraph = subgraph.to(device)
            subgraph_nodes = subgraph_nodes.to(device)

        if homogeneous:
            return self._homogeneous_encoder_input(subgraph, subgraph_nodes, seed_nodes, device)

        node_types = self._device_tensor("node_types", device)
        global_to_local_indices = self._device_tensor("global_to_local_indices", device)

        # Isolated seeds: seed nodes that appear in no triplet of the subgraph.
        # With `k_hop` sampling, `k_hop_subgraph` keeps them in its node subset, but with no edges
        # they are absent from the subgraph, so they would get no x_dict row and no representation
        # after the encoder pass. (With `neighbor` sampling, seeds are always part of the sampled
        # boundary, so isolated seeds are already handled there.)
        all_subgraph_nodes = subgraph_nodes
        seen_nodes = torch.zeros(self.node_count, dtype = torch.bool, device = device)
        seen_nodes[all_subgraph_nodes] = True
        isolated_seeds = seed_nodes[~seen_nodes[seed_nodes]].unique()

        missing_nodes_indices: Dict[str, Tensor] = defaultdict(lambda: torch.empty(0, dtype=torch.long, device=device))  # key: node type, value: isolated seed indices
        for node_type, node_type_index in self.node_type_to_index.items():
            sel = isolated_seeds[node_types[isolated_seeds] == node_type_index]
            if sel.numel() > 0:
                missing_nodes_indices[node_type] = sel

        # Create empty tensor to preallocate memory with the correct dtype and device 
        node_indices: Dict[str, Tensor] = defaultdict(lambda: torch.empty(0, dtype=torch.long, device=device))
        seed_mapping = {}

        pyg_edge_index = {}
        x_dict = {}

        for node_type, node_type_index in self.node_type_to_index.items():
            type_mask = node_types[all_subgraph_nodes] == node_type_index
            node_indices[node_type] = all_subgraph_nodes[type_mask]

        # If we have node types without any sampled edge, we add them forcefully to node_indices here
        missing_node_types = [missing_node_type_key for missing_node_type_key in missing_nodes_indices if missing_node_type_key not in node_indices.keys()]
        for missing_node_type in missing_node_types:
            node_indices[missing_node_type] = missing_nodes_indices[missing_node_type]
            del missing_nodes_indices[missing_node_type]

        # Final per-type node lists (isolated seeds included), plus a single dense
        # `global node index -> local row position` map. This replaces the former
        # per-triplet-type `torch.sort` + `torch.searchsorted` pair, which re-sorted the
        # same node lists once per triplet type present in the subgraph.
        local_by_global = torch.full((self.node_count,), -1, dtype = torch.long, device = device)
        for node_type, indices in node_indices.items():
            # Add missing nodes back here to be considered in the final input
            indices = torch.cat((indices, missing_nodes_indices[node_type])).long()
            node_indices[node_type] = indices
            local_by_global[indices] = torch.arange(indices.numel(), dtype = torch.long, device = device)

        head_local = local_by_global[subgraph[0]]
        tail_local = local_by_global[subgraph[1]]

        # Group the subgraph's triplet rows by triplet type with a single stable argsort
        # (replaces the per-type full scan `subgraph[3] == triplet_index` + boolean
        # selection). The row order within each type is preserved, as in the former code.
        type_order = torch.argsort(subgraph[3], stable = True)
        type_sorted = subgraph[3][type_order]
        unique_types, type_counts = torch.unique_consecutive(type_sorted, return_counts = True)

        # A single device -> host transfer for the segment bounds
        start = 0
        for triplet_index, count in zip(unique_types.tolist(), type_counts.tolist()):
            triplet_type = self.triplet_types[triplet_index]
            seg = type_order[start:start + count]
            start += count

            edge_list = torch.stack([
                head_local[seg],
                tail_local[seg]
            ], dim = 0)

            pyg_edge_index[triplet_type] = edge_list

        for node_type, indices in node_indices.items():
            node_type_index = self.node_type_to_index[node_type]

            local_index = global_to_local_indices[indices]
            x_dict[node_type] = self.node_embeddings[node_type_index][local_index]

            # We add self-loops to each nodes, to make sure they are their own neighbors.
            triplet_type = (node_type, "self", node_type)
            self_loops = torch.arange(indices.size(0), device = device)
            edge_index_self = torch.stack([self_loops, self_loops], dim = 0)
            pyg_edge_index[triplet_type] = edge_index_self

            #seed node mapping
            node_type_mask = (node_types[seed_nodes] == node_type_index)
            current_seed_nodes = seed_nodes[node_type_mask]

            if len(current_seed_nodes) == 0:
                continue

            # Under both sampling strategies the seeds are present in `indices` (`neighbor`
            # sampling always includes them in the boundary; `k_hop` keeps them in its node
            # subset), so the dense map yields their exact local positions.
            local_seed_positions = local_by_global[current_seed_nodes]

            seed_mapping[node_type] = local_seed_positions

        encoder_input = EncoderInput(x_dict, pyg_edge_index, node_indices, seed_mapping)

        return encoder_input


    def _sample_khop_subgraph(self,
                              *,
                              seed_nodes: Tensor,
                              hop_count: int,
                              mask: Tensor | None = None,
                              graphindices: Tensor | None = None
                              ) -> Tuple[Tensor, Tensor]:
        """
        Extract the exact `hop_count`-hop subgraph of `seed_nodes` (default `get_encoder_input` strategy).

        Arguments
        ---------

        **graphindices** *(torch.Tensor, shape: [4, n_triplets], optional)*
        : The (already masked) triplets to sample from. If None, `self.graphindices[:, mask]` is used.

        Returns
        -------

        **subgraph** *(torch.Tensor, shape: [4, n_triplets])*
        : The masked triplets contained in the `hop_count`-hop neighborhood of the seeds, in global indices.

        **subgraph_nodes** *(torch.Tensor, shape: [n_nodes])*
        : The nodes appearing in `subgraph` (global indices).
        """
        if graphindices is None:
            graphindices = self.graphindices if mask is None else self.graphindices[:, mask]

        seed_nodes = seed_nodes.to(graphindices.device)

        subset, edge_index, mapping, edge_mask = k_hop_subgraph(
            node_idx = seed_nodes,
            num_hops = hop_count,
            edge_index = graphindices[:2],
            num_nodes = self.node_count
        )

        subgraph = graphindices[:, edge_mask]

        return subgraph, subgraph[:2].unique()


    def _build_sample_csr(self, graphindices: Tensor) -> Tuple[Tensor, Tensor, Tensor]:
        """
        Build the undirected CSR adjacency of `graphindices` used for neighbor sampling.

        Every triplet appears twice, once in the row of its head (with its tail as neighbor) and
        once in the row of its tail (with its head as neighbor), so that a node samples from its
        in- and out-neighborhood together. `eid` maps each CSR entry back to its triplet (row of
        `graphindices`), so that sampled edges can be re-projected onto their original
        (head -> tail) orientation and triplet type.

        Returns
        -------

        **(rowptr, col, eid)** *(tuple of torch.Tensor, dtype torch.long, CPU)*
        : The CSR row pointers, neighbors and triplet index of each entry.
        """
        triplet_count = graphindices.shape[1]
        rows = torch.cat([graphindices[0], graphindices[1]]).cpu()
        neighbors = torch.cat([graphindices[1], graphindices[0]]).cpu()
        eids = torch.arange(triplet_count, dtype = torch.long).repeat(2)

        order = torch.argsort(rows, stable = True)
        rowptr = torch.zeros(self.node_count + 1, dtype = torch.long)
        rowptr[1:] = torch.cumsum(torch.bincount(rows, minlength = self.node_count), dim = 0)

        return rowptr, neighbors[order], eids[order]


    def _neighbor_sample(self,
                        seed_nodes: Tensor,
                        num_neighbors: List[int],
                        csr: Tuple[Tensor, Tensor, Tensor]
                        ) -> Tuple[Tensor, Tensor]:
        """
        Bounded-fanout neighborhood sampling with `pyg_lib` (the sampling engine behind PyTorch
        Geometric's `NeighborLoader`).

        Expands `seed_nodes` hop by hop: at each hop, every frontier node samples up to `fanout`
        neighbors (uniformly, without replacement) from its combined in- and out-neighborhood.
        Each sampled triplet is returned once.

        Arguments
        ---------

        **seed_nodes** *(torch.Tensor, dtype: torch.long, shape: [n_seeds])*
        : Global node indices to sample around.

        **num_neighbors** *(list[int], length: n_hops)*
        : Maximum number of neighbors sampled per node at each hop.

        **csr** *(tuple of torch.Tensor)*
        : The undirected adjacency built by `_build_sample_csr`.

        Returns
        -------

        **(eid, boundary)** *(tuple of torch.Tensor, dtype torch.long)*
        : `eid` the sampled triplets, as indices (columns) of the sampled `graphindices`, each once;
        `boundary` the global node indices of the sampled subgraph (seeds included).
        """
        try:
            import pyg_lib
        except ImportError as error:
            raise ImportError("`subgraph_sampling = \"neighbor\"` requires the `pyg-lib` package, built for the installed "
                              "PyTorch and CUDA versions (see https://data.pyg.org/whl/).") from error

        rowptr, col, csr_eid = csr
        seed_nodes = seed_nodes.cpu().long().unique()

        if len(num_neighbors) == 0 or seed_nodes.numel() == 0:
            return torch.empty(0, dtype = torch.long), seed_nodes

        _, _, boundary, sampled_entries, _, _ = pyg_lib.sampler.neighbor_sample(
            rowptr, col, seed_nodes, [int(fanout) for fanout in num_neighbors],
            replace = False, directed = True, return_edge_id = True)

        # A triplet can be sampled from both of its endpoints: keep it once.
        eid = csr_eid[sampled_entries].unique()

        return eid, boundary


    def _sample_neighbor_subgraph(self,
                                  *,
                                  seed_nodes: Tensor,
                                  hop_count: int,
                                  mask: Tensor | None = None,
                                  neighbor_fanout: int = 16
                                  ) -> Tuple[Tensor, Tensor]:
        """
        Extract a bounded-fanout subgraph of `seed_nodes` (NeighborLoader-style sampling strategy).

        See :func:`_neighbor_sample` for the sampling semantics.

        Returns
        -------

        **subgraph** *(torch.Tensor, shape: [4, n_triplets])*
        : The sampled triplets, in global indices, in their original (head, tail) orientation.

        **subgraph_nodes** *(torch.Tensor, shape: [n_nodes])*
        : The nodes of the sampled subgraph (global indices), including the seeds.
        """
        # The sampler runs on CPU: use the CPU entry of the encoder graph cache
        entry = self._get_encoder_graph_cache(mask, torch.device("cpu"))
        if entry["neighbor_csr"] is None:
            entry["neighbor_csr"] = self._build_sample_csr(entry["graphindices"])

        eid, boundary = self._neighbor_sample(
            seed_nodes = seed_nodes,
            num_neighbors = [neighbor_fanout] * max(0, int(hop_count)),
            csr = entry["neighbor_csr"]
        )

        return entry["graphindices"][:, eid], boundary


    def flatten_embeddings(self) -> Tensor:
        """
        Flatten the node embeddings of all node types into a single tensor.

        Returns
        -------
        
        embeddings: torch.Tensor
        : Tensor of shape [node_count, embedding_dimensions] containing the embedding of each node,
        : gathered in the order of their global index in the knowledge graph.
        
        """
        embeddings: torch.Tensor = torch.zeros((self.node_count, self.node_embeddings[0].size(1)),
                                                device = self.node_embeddings[0].device,
                                                dtype = torch.float)

        for node_type_index in self.node_type_to_index.values():
            mask = (self.node_types == node_type_index)
            embeddings[mask] = self.node_embeddings[node_type_index][self.global_to_local_indices[mask]]
        
        return embeddings
    

    def clean(self) -> None:
        """
        Clean the KnowledgeGraph object by removing all self loops with "self" as their edge type.
        
        """
        self.triplet_types = [triplet for triplet in self.triplet_types if triplet[1] != "self"]

    def sanity_check(self,
                    max_examples: int = 5,
                    raise_on_error: bool = False
                    ) -> List[Dict[str, str]]:
        """
        Run a sanity check on the internal consistency of the knowledge graph.

        This is a read-only check: it does not modify the knowledge graph. It verifies that

        * `node_to_index` and `edge_to_index` are valid identifier-to-index mappings
          (unique, non-negative and contiguous indices `0 .. count - 1`), so that every
          index in the graph resolves to exactly one identifier and `node_count` /
          `edge_count` are correct,
        * every identifier used in `graphindices` exists: head and tail indices in
          `node_to_index`, edge indices in `edge_to_index`, and triplet type indices in
          `triplet_types`,
        * each triplet is semantically consistent: its row-3 index matches
          `triplet_type_to_index` for the (head node type, edge, tail node type) of the
          triplet,
        * the derived structures (`node_types`, `node_type_to_global`,
          `global_to_local_indices` and the split masks) are consistent with the
          primary mappings.

        Arguments
        ---------

        **max_examples** *(int, optional, default to 5)*
        : Maximum number of offending entries quoted in each issue report.

        **raise_on_error** *(bool, optional, default to False)*
        : If True, a `ValueError` is raised when at least one issue is found.
        : Otherwise, the issues are logged and returned.

        Returns
        -------

        **issues** *(List[Dict[str, str]])*
        : One record per issue found, with keys `"check"`, `"severity"` and `"message"`.
        : An empty list means the knowledge graph is consistent.

        Raises
        ------

        **ValueError**
        : If `raise_on_error` is True and at least one issue is found.

        """
        issues: List[Dict[str, str]] = []

        def add_issue(check: str, message: str) -> None:
            issues.append({"check": check, "severity": "error", "message": message})

        def example_triplets(mask: Tensor) -> str:
            """
            Format up to `max_examples` triplet columns selected by `mask` as
            `"(head, tail, edge)"` identifier tuples, for the issue report.

            """
            columns = mask.nonzero(as_tuple = True)[0][:max_examples]
            index_to_node = {value: key for key, value in self.node_to_index.items()}
            index_to_edge = {value: key for key, value in self.edge_to_index.items()}
            unknown = "?"
            examples = []
            for column in columns:
                head = index_to_node.get(self.head_indices[column].item(), unknown)
                tail = index_to_node.get(self.tail_indices[column].item(), unknown)
                edge = index_to_edge.get(self.edge_indices[column].item(), unknown)
                examples.append(f"column {column.item()} ({head}, {tail}, {edge})")
            return "; ".join(examples)

        node_count = max(self.node_to_index.values()) + 1 if self.node_to_index else 0
        edge_count = max(self.edge_to_index.values()) + 1 if self.edge_to_index else 0
        known_node_indices = tensor(list(dict.fromkeys(self.node_to_index.values())), dtype = torch.long)
        known_edge_indices = tensor(list(dict.fromkeys(self.edge_to_index.values())), dtype = torch.long)

        # node_to_index / edge_to_index mappings 

        for name, mapping in (("node_to_index", self.node_to_index), ("edge_to_index", self.edge_to_index)):
            if not mapping:
                continue  # an empty mapping is only an issue if graphindices references something (checked below)

            indices = tensor(list(mapping.values()), dtype = torch.long)

            if (indices < 0).any():
                bad = indices[indices < 0].tolist()
                add_issue(f"{name}.non_negative", f"{len(bad)} negative index value(s): {bad[:max_examples]}")

            unique_values, counts = indices.unique(return_counts = True)
            if (counts > 1).any():
                duplicated = [index for index, count in zip(unique_values.tolist(), counts.tolist()) if count > 1][:max_examples]
                examples = [f"'{identifier}'" for identifier, index in mapping.items() if index in duplicated]
                add_issue(f"{name}.unique", f"{len(examples)} identifier(s) share the same index (e.g. index {duplicated} used by {', '.join(examples)})")

            if indices.min().item() != 0 or indices.max().item() + 1 != len(mapping):
                count_name = "node_count" if name == "node_to_index" else "edge_count"
                add_issue(f"{name}.contiguous", f"indices must be exactly 0..{len(mapping) - 1}, but found min={indices.min().item()} and max={indices.max().item()} for {len(mapping)} identifier(s); {count_name} would be {max(mapping.values()) + 1}")

        # Metadata consistency with node_to_index 

        if self.metadata is not None:
            metadata_ids = self.metadata["id"]

            if metadata_ids.duplicated().any():
                add_issue("node_to_index.metadata_consistency", f"the 'id' column of the metadata contains {int(metadata_ids.duplicated().sum())} duplicated identifier(s).")

            missing = set(self.node_to_index) - set(metadata_ids.tolist())
            extra = set(metadata_ids.tolist()) - set(self.node_to_index)
            if missing or extra:
                message = "the 'id' column of the metadata and node_to_index do not match"
                if missing:
                    message += f"; {len(missing)} node_to_index identifier(s) missing from the metadata (e.g. {list(missing)[:max_examples]})"
                if extra:
                    message += f"; {len(extra)} metadata identifier(s) not in node_to_index (e.g. {list(extra)[:max_examples]})"
                add_issue("node_to_index.metadata_consistency", message + ".")

        # Identifiers used in graphindices 

        if self.graphindices.dim() != 2 or self.graphindices.size(0) != 4:
            add_issue("graphindices.shape", f"graphindices must be a tensor of shape [4, triplet_count], but got {tuple(self.graphindices.shape)}.")

        if self.triplet_count > 0:
            if node_count == 0:
                add_issue("graphindices.nodes_known", f"node_to_index is empty but graphindices contains {self.triplet_count} triplet(s).")
            else:
                unknown_head = ~torch.isin(self.head_indices, known_node_indices)
                if unknown_head.any():
                    add_issue("graphindices.nodes_known", f"{int(unknown_head.sum())} head index(es) not present in node_to_index: {example_triplets(unknown_head)}")

                unknown_tail = ~torch.isin(self.tail_indices, known_node_indices)
                if unknown_tail.any():
                    add_issue("graphindices.nodes_known", f"{int(unknown_tail.sum())} tail index(es) not present in node_to_index: {example_triplets(unknown_tail)}")

            if edge_count == 0:
                add_issue("graphindices.edges_known", f"edge_to_index is empty but graphindices contains {self.triplet_count} triplet(s).")
            else:
                unknown_edge = ~torch.isin(self.edge_indices, known_edge_indices)
                if unknown_edge.any():
                    add_issue("graphindices.edges_known", f"{int(unknown_edge.sum())} edge index(es) not present in edge_to_index: {example_triplets(unknown_edge)}")

            if len(self.triplet_types) == 0:
                add_issue("graphindices.triplet_types_known", f"triplet_types is empty but graphindices contains {self.triplet_count} triplet(s).")
            else:
                unknown_type = (self.triplets < 0) | (self.triplets >= len(self.triplet_types))
                if unknown_type.any():
                    add_issue("graphindices.triplet_types_known", f"{int(unknown_type.sum())} triplet type index(es) outside of 0..{len(self.triplet_types) - 1}: {example_triplets(unknown_type)}")

        # Triplet type consistency

        for position, triplet_type in enumerate(self.triplet_types):
            head_type_name, edge_name, tail_type_name = triplet_type
            try:
                key = (
                    self.node_type_to_index[head_type_name],
                    self.edge_to_index[edge_name],
                    self.node_type_to_index[tail_type_name],
                )
            except KeyError as error:
                add_issue("triplet_types.resolvable", f"triplet type {position} {triplet_type} references an unknown node type or edge: {error}")
                continue

            if self.triplet_type_to_index.get(key) != position:
                add_issue("triplet_types.resolvable", f"triplet type {position} {triplet_type} is mapped to triplet type index {self.triplet_type_to_index.get(key)} in triplet_type_to_index, expected {position}")

        if self.triplet_count > 0 and node_count > 0 and edge_count > 0 and len(self.triplet_types) > 0:
            in_range = (
                (self.head_indices < node_count) & (self.tail_indices < node_count) &
                (self.edge_indices < edge_count) &
                (self.triplets >= 0) & (self.triplets < len(self.triplet_types))
            )
            if in_range.any():
                head_type = self.node_types[self.head_indices[in_range]]
                tail_type = self.node_types[self.tail_indices[in_range]]
                edge_index = self.edge_indices[in_range]
                row3 = self.triplets[in_range]

                untyped = (head_type < 0) | (tail_type < 0)
                if untyped.any():
                    global_mask = torch.zeros(self.triplet_count, dtype = torch.bool, device = self.graphindices.device)
                    global_mask[in_range] = untyped
                    add_issue("triplet_types.consistency", f"{int(untyped.sum())} triplet(s) reference a node without a type: {example_triplets(global_mask)}")

                registered = ~untyped
                if registered.any():
                    combos = torch.stack([head_type[registered], edge_index[registered], tail_type[registered]], dim = 1)
                    unique_combos = combos.unique(dim = 0)

                    problems = 0
                    examples = []
                    for combo in unique_combos:
                        key = tuple(combo.tolist())
                        combo_mask = (combos == torch.as_tensor(key, device = combos.device)).all(dim = 1)
                        combo_size = int(combo_mask.sum())

                        if key not in self.triplet_type_to_index:
                            problems += combo_size
                            if len(examples) < max_examples:
                                examples.append(f"(head type, edge, tail type) = {key} is not registered in triplet_type_to_index for {combo_size} triplet(s)")
                        else:
                            expected = self.triplet_type_to_index[key]
                            mismatched = row3[registered][combo_mask] != expected
                            if mismatched.any():
                                problems += int(mismatched.sum())
                                if len(examples) < max_examples:
                                    examples.append(f"(head type, edge, tail type) = {key} is registered as triplet type {expected}, but {int(mismatched.sum())} triplet(s) use a different row-3 index")

                    if problems:
                        example_text = "; ".join(examples)
                        add_issue("triplet_types.consistency", f"{problems} triplet(s) inconsistent with triplet_type_to_index: {example_text}")

        # Derived node type structures 

        if node_count > 0:
            if self.node_types.numel() != node_count:
                add_issue("node_types.shape", f"node_types has {self.node_types.numel()} entry/entries for {node_count} node(s).")
            elif (self.node_types < -1).any() or (len(self.node_type_to_index) > 0 and (self.node_types >= len(self.node_type_to_index)).any()):
                add_issue("node_types.values", f"node_types contains value(s) outside of -1..{len(self.node_type_to_index) - 1}.")
            else:
                for node_type, type_index in self.node_type_to_index.items():
                    expected_global = (self.node_types == type_index).nonzero(as_tuple = True)[0]
                    actual_global = self.node_type_to_global.get(node_type)
                    if actual_global is None:
                        add_issue("node_types.consistency", f"node_type_to_global has no entry for node type {node_type!r}")
                    elif not torch.equal(actual_global, expected_global):
                        add_issue("node_types.consistency", f"node_type_to_global[{node_type!r}] lists {actual_global.numel()} node(s), but {expected_global.numel()} node(s) have this type")

                if self.global_to_local_indices.numel() != node_count:
                    add_issue("global_to_local_indices.shape", f"global_to_local_indices has {self.global_to_local_indices.numel()} entry/entries for {node_count} node(s).")
                else:
                    untyped = self.node_types < 0
                    if (self.global_to_local_indices[untyped] != -1).any() or (self.global_to_local_indices[~untyped] < 0).any():
                        add_issue("global_to_local_indices.values", "global_to_local_indices must be -1 for untyped nodes and a non-negative local index for typed nodes.")
                    else:
                        for node_type, type_index in self.node_type_to_index.items():
                            expected_global = (self.node_types == type_index).nonzero(as_tuple = True)[0]
                            if not torch.equal(self.global_to_local_indices[expected_global],
                                               torch.arange(expected_global.numel(), device = self.global_to_local_indices.device)):
                                add_issue("global_to_local_indices.values", f"the local indices are not a 0..n-1 permutation of the nodes of type {node_type!r}")
                                break

        # Split masks 

        mask_sizes_ok = True
        for name in ("train_mask", "validation_mask", "test_mask"):
            mask = getattr(self, name)
            if mask.numel() != self.triplet_count:
                mask_sizes_ok = False
                add_issue("masks.size", f"{name} has {mask.numel()} entry/entries for {self.triplet_count} triplet(s).")

        if mask_sizes_ok and self.triplet_count > 0:
            overlap = (self.train_mask & self.validation_mask) | (self.train_mask & self.test_mask) | (self.validation_mask & self.test_mask)
            if overlap.any():
                add_issue("masks.exclusive", f"{int(overlap.sum())} triplet(s) belong to more than one split.")

        # Report

        if issues:
            report_lines = []
            for record in issues:
                report_lines.append("- [" + record["check"] + "] " + record["message"])
            report = "\n".join(report_lines)
            logging.error(f"[sanity_check] Found {len(issues)} issue(s) in the knowledge graph:\n{report}")
            if raise_on_error:
                raise ValueError(f"The knowledge graph sanity check found {len(issues)} issue(s):\n{report}")
        else:
            logging.info("[sanity_check] No issue found: node_to_index, edge_to_index and graphindices are consistent.")

        return issues

    @classmethod
    def from_hetero_data(cls, hetero_data: HeteroData) -> "KnowledgeGraph":
        """
        Create a new KGATE KnowledgeGraph instance from the PyTorch Geometric HeteroData object.

        The conversion follows the standard PyG conventions for heterogeneous graphs:

        * Each node type of the HeteroData becomes a KGATE node type.
        * Each edge type (source_type, relation, target_type) becomes a KGATE triplet type,
          with its `edge_index` providing the head and tail local indices of the triplets.
        * The relation name is the KGATE edge: edge types that share the same relation name
          (with different node types) share a single edge index, as in the dataframe-based construction.

        Since PyG nodes are only identified by their local index within their node type, nodes are
        assigned the deterministic identifier "<node_type>_<local_index>" (e.g. "A_0", "B_3").
        Global node indices are assigned contiguously, node type by node type, in the order of
        `hetero_data.node_types`; node types that only appear in edge types are appended afterwards.

        Arguments
        ---------
        **hetero_data** *(HeteroData)*
        : The knowledge graph as a PyTorch Geometric HeteroData object.

        Returns
        -------
        **KnowledgeGraph**
        : The knowledge graph as a KGATE KnowledgeGraph object.

        Raises
        ------
        **TypeError**
        : If `hetero_data` is not a PyTorch Geometric HeteroData object.

        **ValueError #1**
        : If the HeteroData contains no node, i.e. no node type with an `x` or `num_nodes`
          attribute and no `edge_index`.

        **ValueError #2**
        : If the HeteroData contains no edge, i.e. no edge type with a non-empty `edge_index`.
        """
        if not isinstance(hetero_data, HeteroData):
            raise TypeError(f"Expected a torch_geometric.data.HeteroData object, but got {type(hetero_data)}.")

        edge_types = list(hetero_data.edge_types)

        # Node types: the declared node types first, then the node types that only appear in edge types
        node_types = list(hetero_data.node_types)
        for source_type, _, target_type in edge_types:
            for node_type in (source_type, target_type):
                if node_type not in node_types:
                    node_types.append(node_type)

        # Number of nodes per node type, inferred from the node storage
        node_counts: Dict[str, int] = {node_type: 0 for node_type in node_types}
        for node_type in node_types:
            store = hetero_data[node_type]
            if len(store) > 0:
                num_nodes = store.num_nodes
                if num_nodes is not None:
                    node_counts[node_type] = int(num_nodes)
            x = store.get("x")
            if x is not None and x.dim() >= 1:
                node_counts[node_type] = max(node_counts[node_type], int(x.size(0)))

        # Collect the non-empty edge types, extending the node counts with the referenced local indices
        edge_data: List[Tuple[Tuple[str, str, str], Tensor]] = []
        for source_type, relation, target_type in edge_types:
            edge_index = hetero_data[(source_type, relation, target_type)].get("edge_index")
            if edge_index is None or edge_index.size(1) == 0:
                continue
            edge_index = edge_index.long()
            node_counts[source_type] = max(node_counts[source_type], int(edge_index[0].max()) + 1)
            node_counts[target_type] = max(node_counts[target_type], int(edge_index[1].max()) + 1)
            edge_data.append(((source_type, relation, target_type), edge_index))

        # Global index of the first node of each node type (contiguous blocks per node type)
        type_offsets: Dict[str, int] = {}
        offset = 0
        for node_type in node_types:
            type_offsets[node_type] = offset
            offset += node_counts[node_type]

        # Node identifiers and global indices: contiguous blocks per node type
        node_to_index: Dict[str, int] = {}
        for node_type in node_types:
            for local_index in range(node_counts[node_type]):
                node_to_index[f"{node_type}_{local_index}"] = type_offsets[node_type] + local_index

        if not node_to_index:
            raise ValueError("The HeteroData object contains no node: at least one node type must have an `x` or `num_nodes` attribute, or an edge with an `edge_index`.")
        if not edge_data:
            raise ValueError("The HeteroData object contains no edge: at least one edge type must have a non-empty `edge_index`.")

        # Edge indices: one KGATE edge per relation name
        edge_to_index: Dict[str, int] = {}
        for triplet_type, _ in edge_data:
            if triplet_type[1] not in edge_to_index:
                edge_to_index[triplet_type[1]] = len(edge_to_index)

        # Build the [4, triplet_count] tensor and the list of triplet types.
        # Note: PyG edge_index uses local indices within each node type, so they are
        # remapped to the global node indices of the knowledge graph here.
        triplet_types: List[Tuple[str, str, str]] = []
        graphindices = []
        for (source_type, relation, target_type), edge_index in edge_data:
            edge_index_row = torch.full((edge_index.size(1),), edge_to_index[relation], dtype = torch.long, device = edge_index.device)
            triplet_type_row = torch.full((edge_index.size(1),), len(triplet_types), dtype = torch.long, device = edge_index.device)
            graphindices.append(torch.stack([
                edge_index[0] + type_offsets[source_type],
                edge_index[1] + type_offsets[target_type],
                edge_index_row,
                triplet_type_row
            ], dim = 0))
            triplet_types.append((source_type, relation, target_type))

        graphindices = torch.cat(graphindices, dim = 1)

        # Metadata so that node identities and types stay accessible
        metadata = pd.DataFrame({
            "id": list(node_to_index.keys()),
            "type": [node_type for node_type in node_types for _ in range(node_counts[node_type])]
        })

        return cls(
            graphindices = graphindices,
            metadata = metadata,
            triplet_types = triplet_types,
            node_to_index = node_to_index,
            edge_to_index = edge_to_index,
            node_type_to_index = {node_type: index for index, node_type in enumerate(node_types)}
        )

    @classmethod
    def from_torchkge(  cls,
                        torchkge_kg: torchkge.KnowledgeGraph,
                        metadata: pd.DataFrame | None = None
                        ) -> "KnowledgeGraph":
        """
        Create a new KGATE KnowledgeGraph instance from the TorchKGE KnowledgeGraph object.
        
        Arguments
        ---------
        
        **torchkge_kg** *(torchKGE.KnowledgeGraph)*
        : The knowledge graph as a torchKGE KnowledgeGraph object.
        
        **metadata** *(pd.DataFrame, optional)*
        : The metadata of the knowledge graph, with at least the columns "id" and "type".

        Returns
        -------
        
        **KnowledgeGraph**
        : The knowledge graph as a KGATE KnowledgeGraph object.
        
        """
        if metadata is None:
            graphindices = torch.stack([torchkge_kg.head_idx,
                                        torchkge_kg.tail_idx,
                                        torchkge_kg.relations,
                                        torch.zeros(torchkge_kg.n_facts, dtype = torch.long)],
                                        dim = 0).long()
            node_type_to_index = {"Node":0}
            triplet_types = [("Node", edge, "Node")
                            for edge
                            in torchkge_kg.rel2ix]
            
            new_kg = cls(graphindices = graphindices,
                                    triplet_types = triplet_types,
                                    node_to_index = torchkge_kg.ent2ix,
                                    edge_to_index = torchkge_kg.rel2ix,
                                    node_type_to_index = node_type_to_index)
            return new_kg
        
        else:
            dataframe = torchkge_kg.get_df().rename(
                columns={"from": "head", "to": "tail", "rel": "edge"})

            new_kg = cls(dataframe = dataframe,
                                    metadata = metadata,
                                    node_to_index = torchkge_kg.ent2ix,
                                    edge_to_index = torchkge_kg.rel2ix)
            return new_kg