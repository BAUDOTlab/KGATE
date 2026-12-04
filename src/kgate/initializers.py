import math

from kgate import KnowledgeGraph

import pandas as pd
import torch
import torch.nn as nn
from torch import Tensor
from typing import Callable, Literal, Tuple, Dict, Any
import logging
from pathlib import Path
from torch_geometric.nn import Node2Vec
import sys
from tqdm import tqdm


# ------------------------------------------------------------------------------------
# Random distributions
# ------------------------------------------------------------------------------------
# Each function fills a [count, dimensions] tensor in place. Its keyword arguments are
# given by the `[model.initializer.*_distribution_parameters]` tables of the configuration.
# `scale` divides the bounds (uniform) or the standard deviation (normal) by the number of
# columns ("dim") or its square root ("sqrt_dim"), for the libraries whose bounds depend
# on the embedding dimensions.


def _dimension_scale(tensor: Tensor, scale: Literal["none", "dim", "sqrt_dim"]) -> float:
    match scale:
        case "none":
            return 1.0
        case "dim":
            return float(tensor.shape[-1])
        case "sqrt_dim":
            return math.sqrt(tensor.shape[-1])
        case _:
            raise ValueError(f"The distribution scale must be \"none\", \"dim\" or \"sqrt_dim\", but got \"{scale}\".")


def xavier_uniform(tensor: Tensor, gain: float = 1.0) -> Tensor:
    """
    Xavier (Glorot) uniform distribution, U(-b, b) with b = gain * sqrt(6 / (count + dimensions)).
    See https://docs.pytorch.org/docs/stable/nn.init.html#torch.nn.init.xavier_uniform_
    """
    return nn.init.xavier_uniform_(tensor, gain = gain)


def xavier_normal(tensor: Tensor, gain: float = 1.0) -> Tensor:
    """
    Xavier (Glorot) normal distribution, N(0, std²) with std = gain * sqrt(2 / (count + dimensions)).
    See https://docs.pytorch.org/docs/stable/nn.init.html#torch.nn.init.xavier_normal_
    """
    return nn.init.xavier_normal_(tensor, gain = gain)


def truncated_xavier_normal(tensor: Tensor, gain: float = 1.0) -> Tensor:
    """
    Truncated Xavier (Glorot) normal distribution, as Keras' GlorotNormal:
    a normal distribution truncated at two standard deviations, whose standard
    deviation is rescaled so that the truncated distribution has the Xavier variance
    gain² * 2 / (count + dimensions).
    """
    fan_in, fan_out = tensor.shape[-1], tensor.shape[0]
    # Standard deviation of a standard normal distribution truncated at [-2, 2]
    std = gain * math.sqrt(2.0 / (fan_in + fan_out)) / 0.87962566103423978
    return nn.init.trunc_normal_(tensor, mean = 0.0, std = std, a = -2 * std, b = 2 * std)


def uniform(tensor: Tensor,
            low: float = -1.0,
            high: float = 1.0,
            scale: Literal["none", "dim", "sqrt_dim"] = "none") -> Tensor:
    """
    Uniform distribution U(low / s, high / s), where s is given by `scale` ("none": 1,
    "dim": the number of dimensions, "sqrt_dim": its square root).
    """
    divisor = _dimension_scale(tensor, scale)
    return nn.init.uniform_(tensor, a = low / divisor, b = high / divisor)


def normal(tensor: Tensor,
           mean: float = 0.0,
           std: float = 1.0,
           scale: Literal["none", "dim", "sqrt_dim"] = "none") -> Tensor:
    """
    Normal distribution N(mean, (std / s)²), where s is given by `scale` ("none": 1,
    "dim": the number of dimensions, "sqrt_dim": its square root). 
    """
    return nn.init.normal_(tensor, mean = mean, std = std / _dimension_scale(tensor, scale))


def unit_modulus_phases(tensor: Tensor, low: float = 0.0, high: float = 2 * math.pi) -> Tensor:
    """
    Complex numbers of modulus 1 with a phase drawn uniformly in [low, high] (default to [0, 2 pi]),
    for decoders whose embeddings are stored as [real part | imaginary part] (RotatE, ComplEx).
    Each row is filled with [cos(phases) | sin(phases)], which makes each edge a pure rotation.
    """
    if tensor.shape[-1] % 2 != 0:
        raise ValueError(f"unit_modulus_phases needs an even number of columns ([real | imaginary]), but got {tensor.shape[-1]}.")
    with torch.no_grad():
        phases = torch.empty(*tensor.shape[:-1], tensor.shape[-1] // 2, device = tensor.device).uniform_(low, high)
        tensor.copy_(torch.cat((torch.cos(phases), torch.sin(phases)), dim = -1))
    return tensor


# The random distributions, indexed by the name used in the configuration.
RANDOM_DISTRIBUTIONS: dict[str, Callable[..., Tensor]] = {
    "xavier_uniform": xavier_uniform,
    "xavier_normal": xavier_normal,
    "truncated_xavier_normal": truncated_xavier_normal,
    "uniform": uniform,
    "normal": normal,
    "unit_modulus_phases": unit_modulus_phases,
}


class Initializer:
    """
    Random initializer of the node and edge embeddings, and base class of the other initializers.

    Each kind of embedding has its own random distribution, selected by name among
    `RANDOM_DISTRIBUTIONS`, with its own keyword arguments:
    - `node`: the node embeddings of the knowledge graph.
    - `edge`: the edge embeddings of the knowledge graph.
    - `decoder`: the embedding-like parameters created by the decoders (e.g. the TransH normal
      vectors, the TransD projection vectors, the TransR projection matrices and the RESCAL edge
      matrices).

    Arguments
    ---------
    **node_distribution** *(str, default to "xavier_uniform")*
    : The random distribution of the node embeddings.

    **node_parameters** *(dict, optional)*
    : Keyword arguments of the node distribution.

    **edge_distribution** *(str, optional)*
    : The random distribution of the edge embeddings. Defaults to the node distribution and parameters.

    **edge_parameters** *(dict, optional)*
    : Keyword arguments of the edge distribution.

    **decoder_distribution** *(str, optional)*
    : The random distribution of the decoder parameters. Defaults to the node distribution and parameters.

    **decoder_parameters** *(dict, optional)*
    : Keyword arguments of the decoder distribution.

    Raises
    ------
    **ValueError**
    : A distribution is not one of `RANDOM_DISTRIBUTIONS`.
    """
    # Class-level defaults, for the subclasses that do not call Initializer.__init__
    distributions: dict[str, tuple[str, dict]] = {"node": ("xavier_uniform", {}),
                                                  "edge": ("xavier_uniform", {}),
                                                  "decoder": ("xavier_uniform", {})}

    def __init__(self,
                 node_distribution: str = "xavier_uniform",
                 node_parameters: dict | None = None,
                 edge_distribution: str | None = None,
                 edge_parameters: dict | None = None,
                 decoder_distribution: str | None = None,
                 decoder_parameters: dict | None = None):
        node = (node_distribution, dict(node_parameters or {}))
        self.distributions = {
            "node": node,
            "edge": (edge_distribution, dict(edge_parameters or {})) if edge_distribution else node,
            "decoder": (decoder_distribution, dict(decoder_parameters or {})) if decoder_distribution else node,
        }
        for target, (distribution, _) in self.distributions.items():
            if distribution not in RANDOM_DISTRIBUTIONS:
                raise ValueError(f"Unknown {target} random distribution \"{distribution}\". "
                                 f"Supported distributions are: {', '.join(RANDOM_DISTRIBUTIONS)}.")

    def initialize_embedding(self,
                            sample_count: int,
                            embedding_dimensions: int,
                            device: torch.device | str = "cpu",
                            target: Literal["node", "edge", "decoder"] = "node") -> nn.Parameter:
        """
        Initialize an embedding table with the random distribution of the given target.

        Arguments
        ---------
        **sample_count** *(int)*
         : Number of nodes/edges in the embedding.
        **embedding_dimensions** *(int)*
         : Dimensions of embeddings.
        **device** *(torch.device or str, default = "cpu")*
         : Indicate if data should be sent to GPU or CPU.
         : GPU is referenced to as Cuda.
        **target** *("node", "edge" or "decoder", default to "node")*
         : Which random distribution to use.

        Returns
        -------
        **embedding** *(nn.Parameter)*
         : Embedding tensor of shape [sample_count, embedding_dimensions].
        """
        distribution, parameters = self.distributions[target]
        embedding = nn.Parameter(torch.empty((sample_count, embedding_dimensions), device = device))
        RANDOM_DISTRIBUTIONS[distribution](embedding.data, **parameters)

        return embedding

    def initialize_all_embeddings(self,
                                    knowledge_graph: KnowledgeGraph,
                                    *,
                                    node_embedding_dimensions: int,
                                    edge_embedding_dimensions: int,
                                    device: torch.device | str = "cpu",
                                    inplace: bool = False,
                                    decoder: Any = None
                                ) -> Tuple[nn.ParameterList, nn.Parameter] | None:
        """Initialize all node and edge embeddings.

        This is a generic function that calls the initializer.initialize_embedding(). Refer to the
        initializer's `initialize_embedding` method for the actual initialization logic.

        If a decoder is given and it uses several embedding spaces (e.g. RotatE and ComplEx,
        with a real and an imaginary part), the node and edge embeddings are initialized with
        `embedding_spaces * dimensions` columns so that they match what the decoder expects.

        Arguments
        ---------
        **knowledge_graph** *(KnowledgeGraph)*
         : The knowledge graph for which the embeddings are initialized.
        **node_embedding_dimensions** *(int)*
         : The embedding dimensions of the nodes.
        **edge_embedding_dimensions** *(int)*
         : The embedding dimensions of the edges. For most models, this is the same as above.
        **device** *(torch.device or str, optional, defaults = "cpu")*
         : The PyTorch device where the embeddings should be created in.
        **inplace** *(bool, optional, defaults = False)*
         : Whether the embeddings should be returned or directly applied to the knowledge graph.

        Returns
        -------
        Only if inplace = False
        **node_embeddings** *(nn.ParameterList)*
         : The generated node embeddings
        **edge_embeddings** *(nn.Parameter)*
         : The generated edge embeddings
        """
        if hasattr(decoder, "embedding_spaces"):
            node_embedding_dimensions = node_embedding_dimensions * decoder.embedding_spaces
            edge_embedding_dimensions = edge_embedding_dimensions * decoder.embedding_spaces

        node_embeddings = nn.ParameterList()
        for node_type in knowledge_graph.node_type_to_global:
            node_count = knowledge_graph.node_type_to_global[node_type].size(0)

            node_embeddings.append(self.initialize_embedding(node_count, node_embedding_dimensions, device, target = "node"))

        edge_embeddings = self.initialize_embedding(knowledge_graph.edge_count, edge_embedding_dimensions, device, target = "edge")

        if inplace:
            knowledge_graph.embeddings = node_embeddings, edge_embeddings
        else:
            return node_embeddings, edge_embeddings


class FeatureInitializer(Initializer):
    """
    Initializer using user-supplied features
    """
    def __init__(self, node_features: Dict[str, pd.DataFrame], edge_features: pd.DataFrame) -> None:
        self.node_features = node_features
        self.edge_features = edge_features

    def initialize_embedding(  self,
                                features: torch.Tensor,
                                knowledge_graph: KnowledgeGraph,
                                node_type: str,
                                device: torch.device | str = "cpu") -> nn.Parameter:
        """
        Initialize the embeddings of a node type given a set of input features.

        Arguments
        ---------
        **features** *(torch.Tensor)*
        : The feature vector. Its shape must match the node count of the node_type.

        **knowledge_graph** *(KnowledgeGraph)*
        : The knowledge graph containing the embeddings to be initialized.

        **node_type** *(str)*
        : The name of the node_type corresponding to the features.

        **device** *(torch.device or str, optional, default = "cpu")**
        : The PyTorch device where the embeddings should be created in.

        Returns
        -------
        **embeddings** *(nn.Parameter)*
        : The embedding vector
        """
        node_count = knowledge_graph.node_type_to_global[node_type].size(0)
        assert features.shape[0] == node_count, f"The length of the given attribute ({features.shape[0]}) must match the number of nodes of this type ({node_count})."
        input_features = torch.empty((node_count, features.shape[1]), dtype = torch.float, device = device)
        
        index_to_node_type = {value: key for key,value in knowledge_graph.node_type_to_index.items()}

        for node in features.index:
            node_index = knowledge_graph.node_to_index[node]
            node_type_index = knowledge_graph.node_types[node_index]
            local_index = knowledge_graph.global_to_local_indices[node_index]
            assert node_type_index == knowledge_graph.node_type_to_index[node_type], f"The node {node} is given as {node_type} but registered as {index_to_node_type[str(node_type_index)]} in the KG."

            input_features[local_index] = torch.tensor(features.loc[node], dtype = torch.float, device = device)

        return nn.Parameter(input_features)
        

    def initialize_all_embeddings(self,
                                    knowledge_graph: KnowledgeGraph,
                                    *,
                                    node_embedding_dimensions: int, 
                                    edge_embedding_dimensions: int,
                                    device: torch.device | str = "cpu",
                                    inplace: bool = False
                                ) -> Tuple[nn.ParameterList, nn.Parameter] | None:
        """
        Initialize all node and edge embeddings using user-supplied features.

        If a node or edge type was not provided with any feature, its embeddings will be 
        randomly initialized.

        Arguments
        ---------
        **knowledge_graph** *(KnowledgeGraph)*
         : The knowledge graph for which the embeddings are initialized.
        **node_embedding_dimensions** *(int)*
         : The embedding dimensions of the nodes.
        **edge_embedding_dimensions** *(int)*
         : The embedding dimensions of the edges. For most models, this is the same as above.
        **device** *(torch.device or str, optional, defaults = "cpu")*
         : The PyTorch device where the embeddings should be created in.
        **inplace** *(bool, optional, defaults = False)*
         : Whether the embeddings should be returned or directly applied to the knowledge graph.

        Returns
        -------
        Only if inplace = False
        **node_embeddings** *(nn.ParameterList)*
         : The generated node embeddings
        **edge_embeddings** *(nn.Parameter)*
         : The generated edge embeddings
        """
        node_embeddings = nn.ParameterList()
        
        for node_type in knowledge_graph.node_type_to_global:
            node_count = knowledge_graph.node_type_to_global[node_type].size(0)

            if node_type in self.node_features:
                current_feature: pd.DataFrame = self.node_features[node_type]
                
                node_type_embeddings = self.initialize_embedding(current_feature, knowledge_graph, node_type, device = device)
                
                node_embeddings.append(nn.Parameter(node_type_embeddings))
            else:
                logging.warning(f"Node type {node_type} was not given any feature, will initialize random embeddings.")
                embeddings: nn.Parameter = super().initialize_embedding(node_count, node_embedding_dimensions, device)
                node_embeddings.append(embeddings)

        if self.edge_features is not None and len(self.edge_features) > 0:
            assert self.edge_features.shape[0] == knowledge_graph.edge_count, f"The length of the edge features ({self.edge_features.shape[0]}) must match the number of edges in the graph ({knowledge_graph.edge_count})."
            edge_embeddings = torch.empty((knowledge_graph.edge_count, self.edge_features.shape[1]), dtype = torch.float, device = device)

            for edge in self.edge_features.index:
                edge_index = knowledge_graph.edge_to_index[edge]
                edge_embeddings[edge_index] = torch.tensor(self.edge_features.loc[edge], dtype = torch.float, device = device)
        else:
            edge_embeddings: nn.Parameter = super().initialize_embedding(knowledge_graph.edge_count, edge_embedding_dimensions, device, target = "edge")
        if inplace:
            knowledge_graph.embeddings = node_embeddings, edge_embeddings
        else:
            return node_embeddings, edge_embeddings

class Node2VecInitializer(Initializer):
    """
        Implementation of node2vec model detailed in the paper referenced below.

        References
        ----------
        * Aditya Grover, Jure Leskovec
            
            `node2vec: Scalable Feature Learning for Networks`
            
            <https://arxiv.org/pdf/1607.00653>
            
            In Proceedings of the 22nd ACM SIGKDD International Conference on Knowledge Discovery and Data Mining, 2016.

        Arguments
        ---------
        
        **edge_indices** *(torch.Tensor)*
        : Indices of edges.
        
        **embedding_dimensions** *(int)*
        : Dimensions of embedding, both of nodes and edges.
        
        **walk_length** *(int)*
        : The walk length.
        
        **context_size** *(int)*
        : The actual context size which is considered for positive samples.
        : This parameter increases the effective sampling rate by reusing samples across different source nodes.
        
        **device** *(torch.device or Literal["cuda", "cpu"])*
        : Indicate if data should be sent to GPU or CPU.
        : GPU is referenced to as Cuda.
        
        **output_directory** *(Path)*
        : Path to the directory where files will be created.

        Attributes
        ----------
        
        **device** *(torch.device or Literal["cuda", "cpu"])*
        : Indicate if data should be sent to GPU or CPU.
        : GPU is referenced to as Cuda.
        
        **output_directory** *(Path)*
        : Path to the directory where files will be created.
        
        **model** *(torch_geometric.nn.Node2Vec)*
        : The Node2Vec model object.
        : Node2Vec documentation: <https://pytorch-geometric.readthedocs.io/en/2.5.1/generated/torch_geometric.nn.models.Node2Vec.html>
        
        **loader** *(torch.utils.data.DataLoader)*
        : DataLoader yielding batches of (positive, negative) random walks used to train the model.
        
        **optimizer** *(torch.optim.SparseAdam)*
        : Optimizer used to train the Node2Vec model (sparse Adam on the model parameters).

        """
    def __init__(self,
                edge_indices: torch.Tensor,
                embedding_dimensions: int,
                walk_length: int,
                context_size: int,
                output_directory: Path,
                device: torch.device | str = "cuda",
                **node2vec_kwargs) -> None:
        self.device = device
        self.output_directory = output_directory
        self.model = Node2Vec(
            edge_index = edge_indices,
            embedding_dim = embedding_dimensions,
            walk_length = walk_length,
            context_size = context_size,
            **node2vec_kwargs
            ).to(device)

        workers_count = 4 if sys.platform == 'linux' else 0
        self.loader = self.model.loader(batch_size = 128, shuffle = True, num_workers = workers_count)
        self.optimizer = torch.optim.SparseAdam(list(self.model.parameters()), lr = 0.01)
    
    
    def initialize_all_embeddings(self,
                                knowledge_graph: KnowledgeGraph,
                                *,
                                device: torch.device | str = "cpu",
                                inplace: bool = False,
                                **_) -> Any | None:
        """
        Generate initial embeddings using random walk
        """
        for epoch in range(1,101):
            epoch_loss = 0
            for positive_random_walk, negative_random_walk in tqdm(self.loader):
                self.optimizer.zero_grad()
                loss = self.model.loss(positive_random_walk.to(self.device), negative_random_walk.to(self.device))
                loss.backward()
                self.optimizer.step()
                epoch_loss += loss.item()
            
            logging.info(f"Epoch {epoch: 03d}, Embedding Loss: {loss: .4f}")

        torch.save(self.model.embedding, self.output_directory.joinpath("embeddings_node2vec.pt"))
        logging.info(f"Embedding fully generated, saved in {self.output_directory}")

        if inplace:
            #TODO
            pass
