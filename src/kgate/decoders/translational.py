"""
Translational decoder classes for training and inference.

Original code for the decoders from TorchKGE developers
@author: Armand Boschin <aboschin@enst.fr>

Modifications and additional functionalities added by Benjamin Loire <benjamin.loire@univ-amu.fr>:
- 

The modifications are licensed under the BSD license according to the source license.

"""

from typing import Callable, Tuple, Literal
from math import pi

from tqdm import tqdm

import torch
from torch import nn, empty, matmul, tensor, Tensor, tensor_split, stack
from torch.cuda import empty_cache
from torch.nn.functional import normalize
from torch.nn import Module, Parameter, ParameterList

from torchkge.utils.dissimilarities import  l1_dissimilarity, \
                                            l2_dissimilarity, \
                                            l1_torus_dissimilarity, \
                                            l2_torus_dissimilarity, \
                                            el2_torus_dissimilarity

from ..initializers import Initializer
from .scoring_utils import candidate_dot, candidate_distance, shared_candidates



def l2_distance(a: Tensor, b: Tensor) -> Tensor:
    """
    Non-squared L2 dissimilarity ||a - b||_2, the counterpart of torchkge's `l2_dissimilarity`
    (squared L2 norm ||a - b||_2^2).
    """
    assert len(a.shape) == len(b.shape)
    return (a - b).norm(p = 2, dim = -1)


def l2_dissimilarity_function(squared: bool) -> Callable[[Tensor, Tensor], Tensor]:
    """
    The L2 dissimilarity, squared (as in the TransH, TransR and TransD papers and TorchKGE) or not
    (as in the TransE paper, PyKEEN and DGL-KE).
    """
    return l2_dissimilarity if squared else l2_distance


# Maximum number of elements of the temporary [batch_size, chunk, dimensions] tensors
# created when scoring candidates in `TranslationalDecoder.inference_score`
# (2**25 float32 elements = 128 MiB per temporary tensor).
INFERENCE_CHUNK_ELEMENTS = 2 ** 25


class TranslationalDecoder(Module):
    def __init__(self):
        """
        Interface for translational decoders of KGATE.

        This interface is largely inspired by TorchKGE's TranslationModel, and exposes 
        the methods that all translational decoders must use to be compatible with KGATE.

        The interface inherits from the Module PyTorch class.

        Furthermore, this interface doesn't implement anything but is a type helper. 
        However, functions from this class returning None can be used directly from inheriting classes. 
        Exception for the `inference_score` function, fully implemented in this class.

        Attributes
        ----------
        **dissimilarity** *(Callable)*
        : The dissimilarity function used to compare translated head embeddings 
        to tail embeddings. Must be set by the subclasses.
        : Most translational decoders use either L1 or L2, but TorusE has a specific 
        : set of dissimilarity functions.
        : See details from torchkge here: <https://torchkge.readthedocs.io/en/latest/reference/utils.html#dissimilarities>

        """
        super().__init__()
    
        
    def score(  self,
                *,
                head_embeddings: Tensor,
                tail_embeddings: Tensor,
                edge_embeddings: Tensor,
                head_indices: Tensor,
                tail_indices: Tensor,
                edge_indices: Tensor
                ) -> Tensor:
        """
        Interface method for the decoder's score function.

        Refer to the specific decoder for details on this function's implementation.
        
        While all arguments are given when called from the Architect class, most 
        decoders only use some of them.

        Arguments
        ---------
        
        **head_embeddings** *(torch.Tensor, dtype: torch.float, shape: [batch_size, node_embedding_dimensions], keyword-only)*
        : The embeddings of the head entities for the current batch.
        
        **tail_embeddings** *(torch.Tensor, dtype: torch.float, shape: [batch_size, node_embedding_dimensions], keyword-only)*
        : The embeddings of the tail entities for the current batch.
        
        **edge_embeddings** *(torch.Tensor, dtype: torch.float, shape: [batch_size, edge_embedding_dimensions], keyword-only)*
        : The embeddings of the edges for the current batch.
        
        **head_indices** *(torch.Tensor, dtype: torch.long, shape: [batch_size], keyword-only)*
        : The indices of the head entities for the current batch.
        
        **tail_indices** *(torch.Tensor, dtype: torch.long, shape: [batch_size], keyword-only)*
        : The indices of the tail entities for the current batch.
        
        **edge_indices** *(torch.Tensor, dtype: torch.long, shape: [batch_size], keyword-only)*
        : The indices of the edges for the current batch.
        
        Raises
        ------
        
        **NotImplementedError**
        : The score method must be implemented by a translational decoder 
        inheriting from this interface.

        Returns
        -------
        
        **batch_score** *(torch.Tensor, dtype: torch.float, shape: [batch_size])*
        : The score of each triplet as a tensor.
        
        Notes
        -----
        
        The batch can be the whole graph if it fits in memory.
        
        """
        raise NotImplementedError("The `score` method must be implemented by the translational decoder.")

    #TODO: either remove completely from the interface or add a normalisation flag
    # def normalize_parameters(self,
    #                         node_embeddings: nn.ParameterList,
    #                         edge_embeddings: nn.Parameter
    #                         ) -> tuple[nn.ParameterList, nn.Parameter] | None:
    #     """
    #     Interface method for the decoder's parameters normalization function.

    #     Refer to the specific decoder for details on this function's implementation.
        
        # Arguments
        # ---------
        
        # **node_embeddings** *(torch.nn.ParameterList, dtype: torch.float, shape: [batch_size, node_embedding_dimensions])*
        # : The node embedding as a ParameterList containing one Parameter by node type, 
        # or only one if there is no node type.
        
        # **edge_embeddings** *(torch.nn.Parameter, dtype: torch.float, shape: [batch_size, edge_embedding_dimensions])*
        # : The edge embedding as a nn.Parameter containing one Parameter by edge type, 
        # or only one if there is no node type.
        
        # Returns
        # -------
        
        # **node_embeddings** *(torch.nn.ParameterList, dtype: torch.float, shape: [batch_size, node_embedding_dimensions])*
        # : The normalized node embedding object.
        
        # **edge_embeddings** *(torch.nn.Parameter, dtype: torch.float, shape: [batch_size, edge_embedding_dimensions])*
        # : The normalized edge embedding object.
        
        # Notes
        # -----
        
        # The `normalize_parameters` method can be implemented by a translational decoder inheriting from this class 
        # if it has specific parameters to normalize.
        
        # If the decoder doesn't have dedicated normalization, nothing is returned. In 
        # this case, it is not necessary to implement this method from the interface.
        
    #     """
    #     return None


    def get_embeddings(self) -> dict[str, Tensor] | None:
        """
        Get the decoder-specific embeddings.

        Refer to the specific decoder for details on this function's implementation.
        
        Returns
        -------
        **embeddings** *(dict[str, torch.Tensor] or None)*
        : Decoder-specific embeddings, or None.
        
        Notes
        -----
        
        The get_embeddings method can be implemented by a translational decoder inheriting from this class 
        if it needed.
        
        If the decoder doesn't have dedicated embeddings, nothing is returned. In 
        this case, it is not necessary to implement this method from the interface.
        
        """
        return None


    def inference_prepare_candidates(self,
                                    *,
                                    node_embeddings: Tensor,
                                    edge_embeddings: nn.Parameter,
                                    head_indices: Tensor,
                                    tail_indices: Tensor,
                                    edge_indices: Tensor,
                                    node_inference: bool = True
                                    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        """
        Link prediction evaluation helper function. Get node embeddings 
        and edge embeddings. The output will be fed to the 
        `inference_score` method.
        
        Refer to the specific decoder for details on this function's implementation.
        
        While all arguments are given when called from the Architect class, most 
        decoders only use some of them.
        
        Arguments
        ---------
        
        **node_embeddings** *(torch.Tensor, dtype: torch.float, shape: [node_count, node_embedding_dimensions], keyword-only)*
        : Embeddings of all nodes.
        
        **edge_embeddings** *(torch.nn.Parameter, dtype: torch.float, shape: [edge_count, edge_embedding_dimensions], keyword-only)*
        : Embeddings of all edges.
        
        **head_indices** *(torch.Tensor, dtype: torch.long, shape: [batch_size], keyword-only)*
        : The indices of the head nodes (from KG).
        
        **tail_indices** *(torch.Tensor, dtype: torch.long, shape: [batch_size], keyword-only)*
        : The indices of the tail nodes (from KG).
        
        **edge_indices** *(torch.Tensor, dtype: torch.long, shape: [batch_size], keyword-only)*
        : The indices of the edges (from KG).
        
        **node_inference** *(bool, optional, default to True, keyword-only)*
        : If True, prepare candidate nodes; otherwise, prepare candidate edges.
        
        Raises
        ------
        
        **NotImplementedError**
        : The inference_prepare_candidates method must be implemented by a translational decoder 
        inheriting from this interface.
            
        Returns
        -------
        
        **head_embeddings** *(torch.Tensor, dtype: torch.float, shape: [batch_size, node_embedding_dimensions])*
        : Head node embeddings.
        
        **tail_embeddings** *(torch.Tensor, dtype: torch.float, shape: [batch_size, node_embedding_dimensions])*
        : Tail node embeddings.
        
        **edge_embeddings_inferred** *(torch.Tensor, dtype: torch.float, shape: [batch_size, edge_embedding_dimensions])*
        : Edge embeddings.
        
        **candidates** *(torch.Tensor)*
        : Candidate embeddings for nodes or edges.
        
        """
        raise NotImplementedError("The `inference_prepare_candidates` method must be implemented by the translational decoder.")


    def inference_score(self, 
                        *,
                        head_embeddings: Tensor,
                        tail_embeddings: Tensor,
                        edge_embeddings: Tensor
                        ) -> Tensor:
        """
        Link prediction evaluation helper function. Compute the scores 
        of (head, candidate, edge) or (candidate, tail, edge) for any candidate.
        
        The arguments should match the ones of the output of `inference_prepare_candidates`.

        When the candidates are not scored with `torch.cdist` (see `inference_norm_p`), the
        candidate axis is processed in chunks so that the temporary
        [batch_size, chunk, dimensions] tensors stay within `INFERENCE_CHUNK_ELEMENTS` elements.

        Refer to the specific decoder for details on this function's implementation.
        
        While all arguments are given when called from the Architect class, most 
        decoders only use some of them.
        
        Arguments
        ---------
        
        **head_embeddings** *(torch.Tensor, dtype: torch.float, shape: [batch_size, node_embedding_dimensions], keyword-only)*
        : Embeddings of the head nodes in the knowledge graph.
        
        **tail_embeddings** *(torch.Tensor, dtype: torch.float, shape: [batch_size, node_embedding_dimensions], keyword-only)*
        : Embeddings of the tail nodes in the knowledge graph.
        
        **edge_embeddings** *(torch.Tensor, dtype: torch.float, shape: [batch_size, edge_embedding_dimensions], keyword-only)*
        : Embeddings of the edges in the knowledge graph.
        
        Raises
        ------
        
        **AssertionError #1**
        : When inferring heads, the head_embeddings tensor should be of shape 
        : [batch_size, node_count, node_embedding_dimensions] (3 dimensions).
        
        **AssertionError #2**
        : When inferring tails, the head_embeddings tensor should be of shape 
        : [batch_size, node_embedding_dimensions] (2 dimensions).

        Returns
        -------
        
        **score** *(torch.Tensor, dtype: torch.float, shape: [batch_size, candidate_count])*
        : Tensor of score values.
            : First dimension: incomplete triplets tested
            : Second dimension: candidate indices
        : For example, if the function is called to infer the score of tails:
            : First dimension: (head_indices, edge_indices)
            : Second dimension: tail_indices
        
        """
        batch_size = head_embeddings.shape[0]

        head_embeddings_shape = len(head_embeddings.shape)
        tail_embeddings_shape = len(tail_embeddings.shape)
        edge_embeddings_shape = len(edge_embeddings.shape)
        # Simplifying cases of inference
        if head_embeddings_shape == 3 and \
            tail_embeddings_shape == 2 and \
            edge_embeddings_shape == 2:
                inference_target = "heads"
        elif head_embeddings_shape == 2 and \
            tail_embeddings_shape == 3 and \
            edge_embeddings_shape == 2:
                inference_target = "tails"
        elif head_embeddings_shape == tail_embeddings_shape and \
            head_embeddings_shape in (2, 3) and \
            edge_embeddings_shape == 3:
                # Projection decoders (TransH, TransR, TransD) give the heads and tails
                # projected for every candidate edge: [batch_size, edge_count, dimensions].
                inference_target = "edges"
        else:
            raise ValueError("Mismatch in the shapes of the embeddings. To properly infer heads, tails or edges, the corresponding tensor must be of length 3 and the other two of length 2.")

        # Identify which tensor holds the candidates (3-D: [B, N, D]) and the
        # number of candidates along axis 1.
        if inference_target == "heads":
            candidate_count = head_embeddings.shape[1]
        elif inference_target == "tails":
            candidate_count = tail_embeddings.shape[1]
        else:
            candidate_count = edge_embeddings.shape[1]

        # Decoders whose dissimilarity is a plain p-norm of (head + edge - tail) can
        # declare it with `inference_norm_p` (and `inference_norm_squared`). When the
        # candidates are shared between the queries of the batch, the distances are then
        # computed with `torch.cdist` (see `scoring_utils.candidate_distance`), without
        # materializing the [batch_size, candidate_count, dimensions] difference tensor.
        norm_p = getattr(self, "inference_norm_p", None)
        if norm_p is not None and not hasattr(self, "evaluated_projections"):
            if inference_target == "heads":
                # ||candidate + edge - tail|| = ||candidate - (tail - edge)||
                query, candidates = tail_embeddings - edge_embeddings, head_embeddings
            elif inference_target == "tails":
                # ||head + edge - candidate||
                query, candidates = head_embeddings + edge_embeddings, tail_embeddings
            else:
                # ||head + candidate - tail|| = ||candidate - (tail - head)||
                query, candidates = tail_embeddings - head_embeddings, edge_embeddings

            if shared_candidates(candidates) is not None:
                distances = candidate_distance(query, candidates, p = norm_p)
                if getattr(self, "inference_norm_squared", False):
                    distances = distances ** 2
                return - distances

        # Number of candidates scored at once, so that the temporary
        # [batch_size, chunk, dimensions] tensors stay within a fixed memory budget.
        candidate_tensor = {"heads": head_embeddings, "tails": tail_embeddings, "edges": edge_embeddings}[inference_target]
        inner_batch_size = max(1, INFERENCE_CHUNK_ELEMENTS // max(1, batch_size * candidate_tensor.shape[-1]))

        # Fast path: candidates fit in one chunk.
        if candidate_count <= inner_batch_size:
            if inference_target == "heads":
                edges_extended = edge_embeddings.view(batch_size, 1, edge_embeddings.size(1))
                tails_extended = tail_embeddings.view(batch_size, 1, tail_embeddings.size(1))
                return - self.dissimilarity(head_embeddings + edges_extended, tails_extended)
            elif inference_target == "tails":
                translated_heads = (head_embeddings + edge_embeddings).view(batch_size, 1, edge_embeddings.size(1))
                return - self.dissimilarity(translated_heads, tail_embeddings)
            else:  # edges
                if hasattr(self, "evaluated_projections"):
                    h = head_embeddings.view(batch_size, -1, edge_embeddings.size(2))
                    t = tail_embeddings.view(batch_size, -1, edge_embeddings.size(2))
                else:
                    h = head_embeddings.view(batch_size, -1, head_embeddings.size(1))
                    t = tail_embeddings.view(batch_size, -1, tail_embeddings.size(1))
                return - self.dissimilarity(h + edge_embeddings, t)

        # Chunked path: score candidates in slices along axis 1 to bound peak
        # memory.
        score_chunks = []
        for start in range(0, candidate_count, inner_batch_size):
            end = min(start + inner_batch_size, candidate_count)
            if inference_target == "heads":
                h = head_embeddings[:, start:end, :]
                edges_extended = edge_embeddings.view(batch_size, 1, edge_embeddings.size(1))
                tails_extended = tail_embeddings.view(batch_size, 1, tail_embeddings.size(1))
                score_chunks.append(- self.dissimilarity(h + edges_extended, tails_extended))
            elif inference_target == "tails":
                t = tail_embeddings[:, start:end, :]
                translated_heads = (head_embeddings + edge_embeddings).view(batch_size, 1, edge_embeddings.size(1))
                score_chunks.append(- self.dissimilarity(translated_heads, t))
            else:  # edges
                e = edge_embeddings[:, start:end, :]
                if hasattr(self, "evaluated_projections"):
                    h = head_embeddings.view(batch_size, -1, edge_embeddings.size(2))
                    t = tail_embeddings.view(batch_size, -1, edge_embeddings.size(2))
                    if h.size(1) > 1:
                        # Heads and tails projected for each candidate edge
                        h, t = h[:, start:end, :], t[:, start:end, :]
                else:
                    h = head_embeddings.view(batch_size, -1, head_embeddings.size(1))
                    t = tail_embeddings.view(batch_size, -1, tail_embeddings.size(1))
                score_chunks.append(- self.dissimilarity(h + e, t))
        return torch.cat(score_chunks, dim=1)



class TransE(TranslationalDecoder):
    def __init__(self, dissimilarity_type: Literal["L1", "L2"] = "L2", squared_l2: bool = True):
        """
        Implementation of TransE model detailed in the paper referenced below.

        This class inherits from the TranslationalDecoder interface, whose interface methods it implements.

        References
        ----------

        * Antoine Bordes, Nicolas Usunier, Alberto Garcia-Duran, Jason Weston, and Oksana Yakhnenko.

            `Translating Embeddings for Modeling Multi-relational Data.`

            <https://papers.nips.cc/paper/5071-translating-embeddings-for-modeling-multi-relational-data>

            In Advances in Neural Information Processing Systems 26, pages 2787–2795, 2013.

        Arguments
        ---------

        **dissimilarity_type** *(Literal["L1", "L2"], default to "L2")*
        : The type of dissimilarity function that will be used, 
        either "L1" or "L2".

        **squared_l2** *(bool, default to True)*
        : Whether the L2 dissimilarity is squared (||.||_2^2) or not (||.||_2).

        Raises
        ------

        **ValueError**
        : The dissimilarity_type must be "L1" or "L2".

        Attributes
        ----------

        **dissimilarity** *(Callable)*
        : The dissimilarity function used to compare translated head embeddings 
        to tail embeddings.
        : See details from torchkge here: <https://torchkge.readthedocs.io/en/latest/reference/utils.html#dissimilarities>

        """
        super().__init__()
        match dissimilarity_type:
            case "L1":
                self.dissimilarity = l1_dissimilarity
                # Used by `inference_score` to score shared candidates with `torch.cdist`
                self.inference_norm_p = 1
                self.inference_norm_squared = False
            case "L2":
                self.dissimilarity = l2_dissimilarity_function(squared_l2)
                self.inference_norm_p = 2
                self.inference_norm_squared = squared_l2
            case _:
                raise ValueError(f"TransE decoder can only use L1 or L2 dissimilarity, but got \"{dissimilarity_type}\"")


    def score(  self,
                *,
                head_embeddings: Tensor,
                tail_embeddings: Tensor,
                edge_embeddings: Tensor,
                **_) -> Tensor:
        """
        Compute the score function for the triplets given as argument.
        
        See referenced paper for more details on the score: 
        https://papers.nips.cc/paper/5071-translating-embeddings-for-modeling-multi-relational-data

        Arguments
        ---------
        
        **head_embeddings** *(torch.Tensor, dtype: torch.float, shape: [batch_size, embedding_dimensions], keyword-only)*
        : Embeddings of the head nodes in the knowledge graph.
        
        **tail_embeddings** *(torch.Tensor, dtype: torch.float, shape: [batch_size, embedding_dimensions], keyword-only)*
        : Embeddings of the tail nodes in the knowledge graph.
        
        **edge_embeddings** *(torch.Tensor, dtype: torch.float, shape: [batch_size, embedding_dimensions], keyword-only)*
        : The edge embeddings.

        Returns
        -------
        
        **batch_score** *(torch.Tensor, dtype: torch.float, shape: [batch_size])*
        : The score of each triplet as a tensor.
            
        The head and tail embeddings are expected to be normalized between the
        encoder and the decoder step: this used to be done by this `score`
        method itself (row-wise L2 normalization), and is now gathered in the
        `Normalizer` module (see `kgate.normalizers`), selected through the
        configuration (`[model.normalizer]`) and applied by the Architect
        (see `Architect.scoring_function`).
        
        """
        batch_score = - self.dissimilarity( head_embeddings + edge_embeddings,
                                            tail_embeddings)
    
        return batch_score
    
    
    def normalize_parameters(self,
                            node_embeddings: nn.ParameterList,
                            edge_embeddings: nn.Parameter
                            ) -> tuple[nn.ParameterList, nn.Parameter]:
        """
        Normalize parameters for the TransE model.
        
        According to the original paper, the node embeddings should be normalized.
        
        Arguments
        ---------
        
        **node_embeddings** *(torch.nn.ParameterList, dtype: torch.float)*
        : The node embedding as a ParameterList containing one Parameter per node type,
        : each of shape [node_count for the node type, embedding_dimensions],
        : or only one if there is no node type.
        
        **edge_embeddings** *(torch.nn.Parameter, dtype: torch.float, shape: [edge_count, embedding_dimensions])*
        : The edge embeddings, which are not normalized as per the paper's recommendation.
        
        Returns
        -------
        
        **node_embeddings** *(torch.nn.ParameterList, dtype: torch.float)*
        : The normalized node embedding object (row-wise L2 normalization in place).
        
        **edge_embeddings** *(torch.nn.Parameter, dtype: torch.float)*
        : The untouched edge embedding object.
        
        """
        for embedding in node_embeddings:
            embedding.data = normalize(embedding.data, p = 2, dim = 1)
            
        return node_embeddings, edge_embeddings


    def inference_prepare_candidates(self,
                                    *,
                                    node_embeddings: Tensor,
                                    edge_embeddings: nn.Parameter,
                                    head_indices: Tensor,
                                    tail_indices: Tensor,
                                    edge_indices: Tensor,
                                    node_inference: bool = True
                                    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        """
        Link prediction evaluation helper function. Get node embeddings 
        and edge embeddings. The output will be fed to the 
        `inference_score` method.

        Arguments
        ---------
        
        **node_embeddings** *(torch.Tensor, dtype: torch.float, shape: [node_count, embedding_dimensions], keyword-only)*
        : Embeddings of all nodes.
        
        **edge_embeddings** *(torch.nn.Parameter, dtype: torch.float, shape: [edge_count, embedding_dimensions], keyword-only)*
        : Embeddings of all edges.
        
        **head_indices** *(torch.Tensor, dtype: torch.long, shape: [batch_size], keyword-only)*
        : The indices of the head nodes (from KG).
        
        **tail_indices** *(torch.Tensor, dtype: torch.long, shape: [batch_size], keyword-only)*
        : The indices of the tail nodes (from KG).
        
        **edge_indices** *(torch.Tensor, dtype: torch.long, shape: [batch_size], keyword-only)*
        : The indices of the edges (from KG).
        
        **node_inference** *(bool, optional, default to True, keyword-only)*
        : If True, prepare candidate nodes; otherwise, prepare candidate edges.
        
        Returns
        -------
        
        **head_embeddings** *(torch.Tensor, dtype: torch.float, shape: [batch_size, embedding_dimensions])*
        : Head node embeddings.
        
        **tail_embeddings** *(torch.Tensor, dtype: torch.float, shape: [batch_size, embedding_dimensions])*
        : Tail node embeddings.
        
        **edge_embeddings_inferred** *(torch.Tensor, dtype: torch.float, shape: [batch_size, embedding_dimensions])*
        : Edge embeddings.
        
        **candidates** *(torch.Tensor, dtype: torch.float, shape: [batch_size, node_count or edge_count, embedding_dimensions])*
        : Candidate embeddings for nodes or edges.

        """
        batch_size = head_indices.shape[0]

        # Get head, tail and edge embeddings
        head_embeddings = node_embeddings[head_indices]
        tail_embeddings = node_embeddings[tail_indices]
        edge_embeddings_inferred = edge_embeddings[edge_indices]

        if node_inference:
            # Prepare candidates for every node
            candidates = node_embeddings
        else:
            # Prepare candidates for every edge
            candidates = edge_embeddings.data
        
        candidates = candidates.unsqueeze(0).expand(batch_size, -1, -1)

        return head_embeddings, tail_embeddings, edge_embeddings_inferred, candidates



class TransH(TranslationalDecoder):
    def __init__(self,
                embedding_dimensions: int,
                node_count: int,
                edge_count: int,
                device: torch.device,
                initializer: Initializer | None = None,
                squared_l2: bool = True):
        """
        Implementation of TransH model detailed in the paper referenced below.

        This class inherits from the TranslationalDecoder interface, whose interface methods it implements.

        References
        ----------
        
        * Zhen Wang, Jianwen Zhang, Jianlin Feng, and Zheng Chen.
            
            `Knowledge Graph Embedding by Translating on Hyperplanes.`
            
            <https://www.aaai.org/ocs/index.php/AAAI/AAAI14/paper/view/8531>
            
            In Twenty-Eighth AAAI Conference on Artificial Intelligence, June 2014.

        Arguments
        ---------
        
        **node_count** *(int)*
        : Number of nodes in the knowledge graph.
        
        **edge_count** *(int)*
        : Number of edges in the knowledge graph.
        
        **embedding_dimensions** *(int)*
        : Dimensions of node and edge embeddings.

        **device** *(torch.device)*
        : The device of the decoder-specific embeddings. Must be the same as the knowledge graph embeddings.

        Attributes
        ----------
        
        **normal_vector** *(torch.nn.Parameter, shape: [edge_count, embedding_dimensions])*
        : Normal vectors associated to each edge and used to compute the edge-specific hyperplanes nodes are projected on.
        : See paper for more details: https://www.aaai.org/ocs/index.php/AAAI/AAAI14/paper/view/8531
        : Initialized with Xavier uniform distribution and then normalized.
        
        **dissimilarity** *(Callable)*
        : The dissimilarity function used to compare translated head embeddings 
        to tail embeddings.
        : See details from torchkge here: <https://torchkge.readthedocs.io/en/latest/reference/utils.html#dissimilarities>
        
        **evaluated_projections** *(bool)*
        : Indicates whether `projected_nodes` has been computed.
        : This should be set to True every time a backward pass is done in train mode.
        
        **projected_nodes** *(torch.nn.Parameter, shape: [edge_count, node_count, embedding_dimensions])*
        : Contains the projection of each node in each edge-specific sub-space.

        """
        super().__init__()
        initializer = initializer or Initializer()
        self.normal_vector = initializer.initialize_embedding(
                    edge_count,
                    embedding_dimensions,
                    device,
                    target = "decoder")
        
        self.dissimilarity = l2_dissimilarity_function(squared_l2)

        self.evaluated_projections = False
        self.projected_nodes = Parameter(empty(size = (edge_count,
                                                    node_count,
                                                    embedding_dimensions)),
                                                    requires_grad = False)

    def embedding_parameters(self) -> list[Parameter]:
        """
        The embedding-like parameters of the decoder, which the normalizer and the regularizer can be
        applied to (`decoder` target): the normal vector of each edge hyperplane, kept of unit L2 norm in
        the paper.
        """
        return [self.normal_vector]

    def score(  self,
                *,
                head_embeddings: Tensor,
                tail_embeddings: Tensor,
                edge_embeddings: Tensor,
                edge_indices: Tensor,
                **_) -> Tensor:
        """
        Compute the score function for the triplets given as argument.
        
        See referenced paper for more details on the score: 
        <https://www.aaai.org/ocs/index.php/AAAI/AAAI14/paper/view/8531>

        Arguments
        ---------
        
        **head_embeddings** *(torch.Tensor, dtype: torch.float, shape [batch_size, embedding_dimensions], keyword-only)*
        : Embeddings of the head nodes in the knowledge graph.
        
        **tail_embeddings** *(torch.Tensor, dtype: torch.float, shape [batch_size, embedding_dimensions], keyword-only)*
        : Embeddings of the tail nodes in the knowledge graph.
        
        **edge_embeddings** *(torch.Tensor, dtype: torch.float, shape [batch_size, embedding_dimensions], keyword-only)*
        : Embeddings of edges.
        
        **edge_indices** *(torch.Tensor, dtype: torch.long, shape [batch_size], keyword-only)*
        : The indices of the edges (from KG).

        Returns
        -------
        
        **batch_score** *(torch.Tensor, dtype: torch.float, shape: [batch_size])*
        : The score of each triplet as a tensor.
        
        The head and tail embeddings are expected to be normalized between the
        encoder and the decoder step: this used to be done by this `score`
        method itself (row-wise L2 normalization), and is now gathered in the
        `Normalizer` module (see `kgate.normalizers`), selected through the
        configuration (`[model.normalizer]`) and applied by the Architect
        (see `Architect.scoring_function`).
        
        """
        self.evaluated_projections = False
        normal_vector = normalize(self.normal_vector[edge_indices], p = 2, dim = 1)
        
        batch_score = - self.dissimilarity( self.project(head_embeddings, normal_vector) + edge_embeddings,
                                            self.project(tail_embeddings, normal_vector))
        
        return batch_score
    
    
    @staticmethod
    def project(nodes: Tensor,
                normal_vector: Tensor
                ) -> Tensor:
        """
        Project the given nodes onto the normal vector.
        
        Arguments
        ---------
        
        **nodes** *(torch.Tensor)*
        : The not projected node embeddings.
        
        **normal_vector** *(torch.Tensor: [edge_count, embedding_dimensions])*
        : Normal vectors associated to each edge and used to compute the edge-specific hyperplanes nodes are projected on.
        : See paper for more details: <https://www.aaai.org/ocs/index.php/AAAI/AAAI14/paper/view/8531>
        
        Returns
        -------
        **projected_nodes_tensor** *(torch.Tensor, same shape as nodes)*
        : The node embeddings projected onto the hyperplane defined by normal_vector
        : (i.e. with their component along normal_vector removed).
        
        """
        projected_nodes_tensor = nodes - (nodes * normal_vector).sum(dim = 1).view(-1, 1) * normal_vector
        
        return projected_nodes_tensor


    def normalize_parameters(self,
                            node_embeddings: nn.ParameterList,
                            edge_embeddings: nn.Parameter
                            ) -> tuple[nn.ParameterList, nn.Parameter]:
        """
        Normalize parameters for the TransH model.
        
        According to the original paper, the node embeddings, edge embeddings 
        and the normal vector should be normalized.
        
        Arguments
        ---------
        
        **node_embeddings** *(torch.nn.ParameterList, dtype: torch.float)*
        : The node embedding as a ParameterList containing one Parameter per node type,
        : each of shape [node_count for the node type, embedding_dimensions],
        : or only one if there is no node type.
        
        **edge_embeddings** *(torch.nn.Parameter, dtype: torch.float, shape: [edge_count, embedding_dimensions])*
        : The edge embedding.
        
        Returns
        -------
        
        **node_embeddings** *(torch.nn.ParameterList, dtype: torch.float)*
        : The normalized node embedding object (row-wise L2 normalization in place).
        
        **edge_embeddings** *(torch.nn.Parameter, dtype: torch.float)*
        : The normalized edge embedding object.
        
        The normal vector of the model is also normalized in place.
    
        """
        for embedding in node_embeddings:
            embedding.data = normalize(embedding.data, p = 2, dim = 1)
        edge_embeddings.data = normalize(edge_embeddings.data, p = 2, dim = 1)
        self.normal_vector.data = normalize(self.normal_vector.data, p = 2, dim = 1)
        self.evaluated_projections = False

        return node_embeddings, edge_embeddings


    def get_embeddings(self) -> dict[str, Tensor]:
        """
        Return the decoder-specific embeddings of the current model,
        i.e. the edge normal vectors.

        Returns
        -------
        
        **embeddings** *(dict[str, torch.Tensor])*
        : Key: "normal_vector"
        : Value: tensor of shape [edge_count, embedding_dimensions]

        """
        return {"normal_vector": self.normal_vector.data}
    
    
    def inference_prepare_candidates(self,
                                    *,
                                    node_embeddings: Tensor,
                                    edge_embeddings: nn.Parameter,
                                    head_indices: Tensor,
                                    tail_indices: Tensor,
                                    edge_indices: Tensor,
                                    node_inference: bool = True
                                    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        """
        Link prediction evaluation helper function. Get node embeddings 
        and edge embeddings. The output will be fed to the 
        `inference_score` method.

        Arguments
        ---------
        
        **node_embeddings** *(torch.Tensor, dtype: torch.float, shape: [node_count, embedding_dimensions], keyword-only)*
        : Embeddings of all nodes.
        
        **edge_embeddings** *(torch.nn.Parameter, dtype: torch.float, shape: [edge_count, embedding_dimensions], keyword-only)*
        : Embeddings of all edges.
        
        **head_indices** *(torch.Tensor, dtype: torch.long, shape: [batch_size], keyword-only)*
        : The indices of the head nodes (from KG).
        
        **tail_indices** *(torch.Tensor, dtype: torch.long, shape: [batch_size], keyword-only)*
        : The indices of the tail nodes (from KG).
        
        **edge_indices** *(torch.Tensor, dtype: torch.long, shape: [batch_size], keyword-only)*
        : The indices of the edges (from KG).
        
        **node_inference** *(bool, optional, default to True, keyword-only)*
        : If True, prepare candidate nodes; otherwise, prepare candidate edges.

        Returns
        -------
        
        **head_embeddings** *(torch.Tensor, dtype: torch.float, shape: [batch_size, embedding_dimensions])*
        : Head node embeddings.
        
        **tail_embeddings** *(torch.Tensor, dtype: torch.float, shape: [batch_size, embedding_dimensions])*
        : Tail node embeddings.
        
        **edge_embeddings_inferred** *(torch.Tensor, dtype: torch.float, shape: [batch_size, embedding_dimensions])*
        : Edge embeddings.
        
        **candidates** *(torch.Tensor, dtype: torch.float)*
        : Candidate embeddings: shape [batch_size, node_count, embedding_dimensions]
        : when inferring nodes, [batch_size, edge_count, embedding_dimensions] when inferring edges.

        """
        batch_size = head_indices.shape[0]

        if not self.evaluated_projections:
            self.evaluate_projections(node_embeddings)

        edge_embeddings_inferred = edge_embeddings[edge_indices]

        if node_inference:
            head_embeddings = self.projected_nodes[edge_indices, head_indices]  # shape: [batch_size, embedding_dimensions]
            tail_embeddings = self.projected_nodes[edge_indices, tail_indices]  # shape: [batch_size, embedding_dimensions]
            candidates = self.projected_nodes[edge_indices]  # shape: [batch_size, edge_count, embedding_dimensions]
        else:
            head_embeddings = self.projected_nodes[:, head_indices].transpose(0, 1)  # shape: [batch_size, edge_count, embedding_dimensions]
            tail_embeddings = self.projected_nodes[:, tail_indices].transpose(0, 1)  # shape: [batch_size, edge_count, embedding_dimensions]
            candidates = edge_embeddings.data.unsqueeze(0).expand(batch_size, -1, -1)  # shape: [batch_size, edge_count, embedding_dimensions]

        return head_embeddings, tail_embeddings, edge_embeddings_inferred, candidates


    def evaluate_projections(self,
                            node_embeddings: Tensor):
        """
        Link prediction evaluation helper function. Project all nodes 
        according to each edge. Calling this method at the beginning of 
        link prediction makes the process faster by computing projections only 
        once.

        Arguments
        ---------
        
        **node_embeddings** *(torch.Tensor, dtype: torch.float, shape: [node_count, embedding_dimensions], keyword-only)*
        : Embeddings of all nodes.
        
        Notes
        -----
        
        Assure that `self.evaluated_projections` is True.
        First check if it already is to avoid unnecessary calculations.

        The projections are the same as in `score`: each node is projected onto the
        hyperplane of each edge, whose normal vector is L2-normalized,
        `h_perp = h - (h . w_r) w_r` with `||w_r|| = 1`.

        """
        if self.evaluated_projections:
            return

        edge_count, node_count, embedding_dimensions = self.projected_nodes.shape
        assert node_embeddings.shape == (node_count, embedding_dimensions), \
            f"TransH expects node embeddings of shape {(node_count, embedding_dimensions)}, got {tuple(node_embeddings.shape)}."

        with torch.no_grad():
            # Same normalization of the normal vectors as in `score`
            normal_vectors = normalize(self.normal_vector.detach(), p = 2, dim = 1)  # [edge_count, embedding_dimensions]
            node_embeddings = node_embeddings.detach().to(device = normal_vectors.device, dtype = normal_vectors.dtype)

            # One edge at a time: the temporary tensors stay of size [node_count, embedding_dimensions]
            for edge_index in range(edge_count):
                normal_vector = normal_vectors[edge_index]
                normal_components = node_embeddings @ normal_vector  # [node_count]
                self.projected_nodes[edge_index] = node_embeddings - normal_components.unsqueeze(1) * normal_vector

        self.evaluated_projections = True



class TransR(TranslationalDecoder):
    def __init__(self,
                node_count: int,
                edge_count: int,
                node_embedding_dimensions: int,
                edge_embedding_dimensions: int,
                device: torch.device,
                sphere_embeddings: bool = False,
                alpha: float = -1.0,
                beta: float = -1.0,
                dissimilarity_type: Literal["L1", "L2"] = "L2",
                projection_normalization: Callable[[Tensor], Tensor] | None = None,
                initializer: Initializer | None = None,
                squared_l2: bool = True):
        """
        Implementation of TransR model detailed in the paper referenced below.

        This class inherits from the TranslationalDecoder interface, whose interface methods it implements.

        References
        ----------
        
        * Yankai Lin, Zhiyuan Liu, Maosong Sun, Yang Liu, and Xuan Zhu.
        
            `Learning Entity and Relation Embeddings for Knowledge Graph Completion.`
        
            https://doi.org/10.1609/aaai.v29i1.9571
        
            In Twenty-Ninth AAAI Conference on Artificial Intelligence, February 2015
        
        * Zihao Li, Yuyi Ao, Jingrui He.
        
            `SpherE: Expressive and Interpretable Knowledge Graph Embedding for Set Retrieval.`
        
            https://arxiv.org/abs/2404.19130
        
            ACM SIGIR Conference on Research and Development in Information Retrieval (SIGIR 2024), July 14–18, 2024, Washington, DC, USA.
            (Reference for the optional `sphere_embeddings` adaptation.)

        Arguments
        ---------
        
        **node_count** *(int)*
        : Number of nodes in the knowledge graph.
        
        **edge_count** *(int)*
        : Number of edges in the knowledge graph.
        
        **node_embedding_dimensions** *(int)*
        : Dimensions of node embeddings.
        
        **edge_embedding_dimensions** *(int)*
        : Dimensions of edge embeddings.
        
        **device** *(torch.device)*
        : The device of the decoder-specific embeddings. Must be the same as the knowledge graph embeddings.
        
        **sphere_embeddings** *(bool, default to False)*
        : If node embeddings should be considered as spheres, and edge embeddings as a translation to apply.
        : Adaptation of SpherE.
        
        **alpha** *(float, default to -1)*
        : Hyperparameter used for spheric scoring. Only used if `sphere_embeddings` is True.
        
        **beta** *(float, default to -1)*
        : Hyperparameter used for spheric scoring. Only used if `sphere_embeddings` is True.
        
        **dissimilarity_type** *(Literal["L1", "L2"], default to "L2")*
        : The type of dissimilarity function that will be used, either "L1" or "L2".
        : The original paper reports L1 as the best dissimilarity on WN18 and FB15k.

        **squared_l2** *(bool, default to True)*
        : Whether the L2 dissimilarity is squared (||.||_2^2) or not (||.||_2).
        
        **projection_normalization** *(Callable[[torch.Tensor], torch.Tensor], optional)*
        : Function applied to the node embeddings once projected in the edge-specific
        : sub-space, both during training and inference. The original paper constrains the
        : projected entities to have a L2 norm lower than 1 (``||h M_r|| <= 1``), which is
        : enforced by a L2 normalization. If None, the projected embeddings are left as-is.
        : The Architect sets it to the training normalization of the configuration
        : (`[model.normalizer]`) when it targets the nodes.

        Raises
        ------
        
        **ValueError**
        : The dissimilarity_type must be "L1" or "L2".

        Attributes
        ----------
        
        **node_count** *(int)*
        : Number of nodes in the knowledge graph.
        
        **edge_count** *(int)*
        : Number of edges in the knowledge graph.
        
        **node_embedding_dimensions** *(int)*
        : Dimensions of node embeddings.
        
        **edge_embedding_dimensions** *(int)*
        : Dimensions of edge embeddings.
        
        **projection_matrix** *(torch.nn.Parameter, shape: [edge_count, edge_embedding_dimensions * node_embedding_dimensions])*
        : Edge-specific projection matrices. See paper for more details.
        : Stored flat; viewed as [edge_count, edge_embedding_dimensions, node_embedding_dimensions]
        : when used in `project`.
        
        **dissimilarity** *(function described in `torchkge.utils.dissimilarities`)*
        : The dissimilarity function used to compare translated head embeddings 
        to tail embeddings.
        : See details from torchkge here: <https://torchkge.readthedocs.io/en/latest/reference/utils.html#dissimilarities>
        
        **projection_normalization** *(Callable[[torch.Tensor], torch.Tensor] or None)*
        : Function applied to the projected node embeddings.
        
        **evaluated_projections** *(bool)*
        : Indicates whether `projected_nodes` has been computed.
        : Set to True by `evaluate_projections`; reset to False at the start of each `score` call.
        
        **projected_nodes** *(torch.nn.Parameter, shape: [edge_count, node_count, node_embedding_dimensions])*
        : Contains the projection of each node in each edge-specific sub-space.
        
        **node_radii** *(torch.nn.Parameter, shape: [node_count, 1])*
        : Node radii used for the SpherE scoring. Only used if `sphere_embeddings` is True.
        
        **alpha** *(float)*
        : Hyperparameter used for spheric scoring. Only used if `sphere_embeddings` is True.
        
        **beta** *(float)*
        : Hyperparameter used for spheric scoring. Only used if `sphere_embeddings` is True.

        """
        super().__init__()

        self.node_count = node_count
        self.edge_count = edge_count
        self.node_embedding_dimensions = node_embedding_dimensions
        self.edge_embedding_dimensions = edge_embedding_dimensions

        initializer = initializer or Initializer()
        self.projection_matrix = initializer.initialize_embedding(
                        edge_count,
                        edge_embedding_dimensions * node_embedding_dimensions,
                        device,
                        target = "decoder")

        match dissimilarity_type:
            case "L1":
                self.dissimilarity = l1_dissimilarity
            case "L2":
                self.dissimilarity = l2_dissimilarity_function(squared_l2)
            case _:
                raise ValueError(f"TransR decoder can only use L1 or L2 dissimilarity, but got \"{dissimilarity_type}\"")

        self.projection_normalization = projection_normalization

        self.evaluated_projections = False
        self.projected_nodes = Parameter(empty(size = ( edge_count,
                                                        node_count,
                                                        node_embedding_dimensions)),
                                                        requires_grad = False)
        
        # For SpherE
        self.sphere_embeddings = sphere_embeddings
        self.node_radii = Initializer().initialize_embedding(self.node_count, 1, device)	# 1 for the sphere radius
        self.alpha = alpha
        self.beta = beta


    def score(  self,
                *,
                head_embeddings: Tensor,
                tail_embeddings: Tensor,
                edge_embeddings: Tensor,
                head_indices: Tensor = None,
                tail_indices: Tensor = None,
                edge_indices: Tensor = None,
                **_) -> Tensor:
        """
        Compute the score function for the triplets given as argument.
        
        See referenced paper for more details on the score: 
        https://doi.org/10.1609/aaai.v29i1.9571

        Arguments
        ---------
        
        **head_embeddings** *(torch.Tensor, dtype: torch.float, shape: [batch_size, node_embedding_dimensions], keyword-only)*
        : Embeddings of the head nodes in the knowledge graph.
        
        **tail_embeddings** *(torch.Tensor, dtype: torch.float, shape: [batch_size, node_embedding_dimensions], keyword-only)*
        : Embeddings of the tail nodes in the knowledge graph.
        
        **edge_embeddings** *(torch.Tensor, dtype: torch.float, shape: [batch_size, edge_embedding_dimensions], keyword-only)*
        : The edge embeddings.
        
        **head_indices** *(torch.Tensor, dtype: torch.long, shape: [batch_size], keyword-only, optional)*
        : The indices of the head nodes (from KG).
        : Required if `sphere_embeddings` is `True` (used to look up the node radii).
        
        **tail_indices** *(torch.Tensor, dtype: torch.long, shape: [batch_size], keyword-only, optional)*
        : The indices of the tail nodes (from KG).
        : Required if `sphere_embeddings` is `True` (used to look up the node radii).
        
        **edge_indices** *(torch.Tensor, dtype: torch.long, shape: [batch_size], keyword-only, optional)*
        : The indices of the edges (from KG).

        Returns
        -------
        
        **batch_score** *(torch.Tensor, dtype: torch.float, shape: [batch_size])*
        : The score of each triplet as a tensor.
        
        The head and tail embeddings are expected to be normalized between the
        encoder and the decoder step: this used to be done by this `score`
        method itself (row-wise L2 normalization), and is now gathered in the
        `Normalizer` module (see `kgate.normalizers`), selected through the
        configuration (`[model.normalizer]`) and applied by the Architect
        (see `Architect.scoring_function`). The projected head and tail embeddings
        are normalized by `projection_normalization`, if it is set.
        
        """
        self.evaluated_projections = False
        batch_size = head_embeddings.shape[0]

        projection_matrix = self.projection_matrix[edge_indices].view(batch_size,
                                                            self.edge_embedding_dimensions,
                                                            self.node_embedding_dimensions)
        
        batch_score = - self.dissimilarity( self.project(head_embeddings, projection_matrix) + edge_embeddings,
                                            self.project(tail_embeddings, projection_matrix))
        
        # Apply spheric embeddings (SpherE, Li et al. 2024)
        if self.sphere_embeddings:
            if head_indices is None or tail_indices is None:
                raise ValueError(
                    "`head_indices` and `tail_indices` are required by `TransR.score` when `sphere_embeddings` is True "
                    "(they are used to look up the node radii).")
            batch_score = self.sphere_score(head_indices = head_indices,
                                            tail_indices = tail_indices,
                                            dissimilarity_score = -batch_score)
        
        return batch_score
    
    
    def project(self,
                nodes: Tensor,
                projection_matrix: Tensor
                ) -> Tensor:
        """
        Project the given nodes onto the projection matrix.
        
        Arguments
        ---------
        
        **nodes** *(torch.Tensor, shape: [batch_size, node_embedding_dimensions])*
        : The node embeddings to project.
        
        **projection_matrix** *(torch.Tensor, shape: [batch_size, edge_embedding_dimensions, node_embedding_dimensions])*
        : The edge-specific projection matrices used to project the nodes
        : into each edge-specific sub-space.
        
        Returns
        -------
        
        **projected_nodes_tensor** *(torch.Tensor, shape: [batch_size, edge_embedding_dimensions])*
        : The node embeddings projected into the edge-specific sub-spaces, normalized
        : by `projection_normalization` if it is set.
        
        """
        projected_nodes_tensor = matmul(projection_matrix, nodes.view(-1, self.node_embedding_dimensions, 1))
        projected_nodes_tensor = projected_nodes_tensor.view(-1, self.edge_embedding_dimensions)
        
        if self.projection_normalization is not None:
            projected_nodes_tensor = self.projection_normalization(projected_nodes_tensor)
        
        return projected_nodes_tensor
    
    
    def get_embeddings(self) -> dict[str, Tensor]:
        """
        Return the decoder-specific embeddings of the current model,
        i.e. the edge projection matrices.

        Returns
        -------
        
        **embeddings** *(dict[str, torch.Tensor])*
        : Key: "projection_matrix"
        : Value: tensor of shape [edge_count, edge_embedding_dimensions * node_embedding_dimensions]
            
        """
        return {"projection_matrix": self.projection_matrix.data.view(-1,
                                                        self.edge_embedding_dimensions,
                                                        self.node_embedding_dimensions)}
    
    
    def inference_prepare_candidates(self,
                                    *,
                                    node_embeddings: Tensor,
                                    edge_embeddings: nn.Parameter,
                                    head_indices: Tensor,
                                    tail_indices: Tensor,
                                    edge_indices: Tensor,
                                    node_inference: bool = True
                                    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        """
        Link prediction evaluation helper function. Get node embeddings 
        and edge embeddings. The output will be fed to the 
        `inference_score` method.

        Arguments
        ---------
        
        **node_embeddings** *(torch.Tensor, dtype: torch.float, shape: [node_count, node_embedding_dimensions], keyword-only)*
        : Embeddings of all nodes.
        
        **edge_embeddings** *(torch.nn.Parameter, dtype: torch.float, shape: [edge_count, edge_embedding_dimensions], keyword-only)*
        : Embeddings of all edges.
        
        **head_indices** *(torch.Tensor, dtype: torch.long, shape: [batch_size], keyword-only)*
        : The indices of the head nodes (from KG).
        
        **tail_indices** *(torch.Tensor, dtype: torch.long, shape: [batch_size], keyword-only)*
        : The indices of the tail nodes (from KG).
        
        **edge_indices** *(torch.Tensor, dtype: torch.long, shape: [batch_size], keyword-only)*
        : The indices of the edges (from KG).
        
        **node_inference** *(bool, optional, default to True, keyword-only)*
        : If True, prepare candidate nodes; otherwise, prepare candidate edges.

        Returns
        -------
        
        **head_embeddings** *(torch.Tensor, dtype: torch.float)*
        : Head node embeddings: shape [batch_size, node_embedding_dimensions]
        : when inferring nodes, [batch_size, edge_count, node_embedding_dimensions] when inferring edges.
        
        **tail_embeddings** *(torch.Tensor, dtype: torch.float)*
        : Tail node embeddings, with the same shape as `head_embeddings`.
        
        **edge_embeddings_inferred** *(torch.Tensor, dtype: torch.float, shape: [batch_size, edge_embedding_dimensions])*
        : Edge embeddings.
        
        **candidates** *(torch.Tensor, dtype: torch.float)*
        : Candidate embeddings: shape [batch_size, node_count, node_embedding_dimensions]
        : when inferring nodes, [batch_size, edge_count, edge_embedding_dimensions] when inferring edges.

        """
        batch_size = head_indices.shape[0]

        if not self.evaluated_projections:
            self.evaluate_projections(node_embeddings)

        # TODO: check that, below, all 'edge_embedding_dimensions' should not be 'node_embedding_dimensions'
        edge_embeddings_inferred = edge_embeddings[edge_indices]
        if node_inference:
            head_embeddings = self.projected_nodes[edge_indices, head_indices]  # shape: [batch_size, self.edge_embedding_dimensions]
            tail_embeddings = self.projected_nodes[edge_indices, tail_indices]  # shape: [batch_size, self.edge_embedding_dimensions]
            candidates = self.projected_nodes[edge_indices]  # shape: [batch_size, self.edge_count, self.edge_embedding_dimensions]
        else:
            head_embeddings = self.projected_nodes[:, head_indices].transpose(0, 1)  # shape: [batch_size, self.edge_count, self.edge_embedding_dimensions]
            tail_embeddings = self.projected_nodes[:, tail_indices].transpose(0, 1)  # shape: [batch_size, self.edge_count, self.edge_embedding_dimensions]
            candidates = edge_embeddings.data.unsqueeze(0).expand(batch_size, -1, -1)  # shape: [batch_size, self.edge_count, self.edge_embedding_dimensions]

        return head_embeddings, tail_embeddings, edge_embeddings_inferred, candidates
    
    
    def evaluate_projections(self,
                            node_embeddings: Tensor):
        """
        Link prediction evaluation helper function. Project all nodes 
        according to each edge. Calling this method at the beginning of 
        link prediction makes the process faster by computing projections only 
        once.

        Arguments
        ---------
        
        **node_embeddings** *(torch.Tensor, dtype: torch.float, shape: [node_count, node_embedding_dimensions], keyword-only)*
        : Embeddings of all nodes.

        Notes
        -----
        
        Assure that `self.evaluated_projections` is True. First check if it already is to avoid unnecessary calculations.
            
        """
        if self.evaluated_projections:
            return

        for i in tqdm(range(self.node_count), unit = "nodes", desc = "Projecting nodes"):
            projection_matrices = self.projection_matrix
            projection_matrices = projection_matrices.view(self.edge_count, self.edge_embedding_dimensions, self.node_embedding_dimensions)

            mask = tensor([i], device = projection_matrices.device).long()

            if projection_matrices.is_cuda:
                empty_cache()

            # TODO: find better name
            masked_node_embeddings = node_embeddings[mask]
            
            projected_masked_node_embeddings = matmul(projection_matrices, masked_node_embeddings.view(self.node_embedding_dimensions))
            projected_masked_node_embeddings = projected_masked_node_embeddings.view(self.edge_count, self.edge_embedding_dimensions)
            # Same normalization of the projected nodes as during training (see `project`)
            if self.projection_normalization is not None:
                projected_masked_node_embeddings = self.projection_normalization(projected_masked_node_embeddings)
            self.projected_nodes[:, i, :] = projected_masked_node_embeddings
            # projected_nodes is an object equivalent to projected_masked_node_embeddings

            del projected_masked_node_embeddings

        self.evaluated_projections = True


    def sphere_score(self,
                    *,
                    head_indices: Tensor,
                    tail_indices: Tensor,
                    dissimilarity_score: Tensor
                    )-> Tensor:
        """
        SpherE (Li et al. 2024) score function.
        
        Each node is represented by a center and a radius (`node_radii`); the
        edge is a translation applied to the head. A triplet is positive when
        the translated sphere of the head and the sphere of the tail overlap,
        i.e. when `dissimilarity_score - radius_head - radius_tail <= 0`.

        Only used in `score` if `sphere_embeddings` is True.

        References
        ----------
        
        Zihao Li, Yuyi Ao, Jingrui He.
        
        `SpherE: Expressive and Interpretable Knowledge Graph Embedding for Set Retrieval.`
        
        ACM SIGIR Conference on Research and Development in Information Retrieval (SIGIR 2024), July 14–18, 2024, Washington, DC, USA.
        
        https://arxiv.org/abs/2404.19130

        Arguments
        ---------
        
        **head_indices** *(torch.Tensor, dtype: torch.long, shape: [batch_size], keyword-only)*
        : The indices of the head nodes for the current batch.
        
        **tail_indices** *(torch.Tensor, dtype: torch.long, shape: [batch_size], keyword-only)*
        : The indices of the tail nodes for the current batch.
        
        **dissimilarity_score** *(torch.Tensor, dtype: torch.float, shape: [batch_size], keyword-only)*
        : The raw dissimilarity (distance) of each triplet, i.e. the negated
        : output of the non-spheric `score` function.
        
        Returns
        -------
        
        **score** *(torch.Tensor, dtype: torch.float, shape: [batch_size])*
        : The score of each triplet: `-max(d - r_head - r_tail, -alpha*r_head - beta*r_tail)`.
        : Positive for a positive triplet (overlapping spheres), negative otherwise.
        
        Notes
        -----
        Only returns score values. The Architect (or the caller) interprets
        these values as booleans — yes for positive and no for negative —
        and builds the list of results, as it does for hit@k ranked lists.
        
        """
        # Radius of the head and tail nodes of each triplet
        # (`[:, 0]` keeps the radii 1-D so they broadcast against the [batch] scores)
        head_radius = self.node_radii[head_indices, 0]
        tail_radius = self.node_radii[tail_indices, 0]
        
        # SpherE score: the first row is the overlap of the two spheres
        # (negative when they overlap, i.e. when the triplet is positive);
        # the second row is the radius penalty of the SpherE regularizer.
        # The best of the two rows is kept (maximum), and the result is
        # negated so that positive scores correspond to positive triplets.
        spheric_score = torch.stack([dissimilarity_score - head_radius - tail_radius,
                                    - self.alpha * head_radius - self.beta * tail_radius], dim = 0)
        
        opposite_score, _ = torch.max(spheric_score, dim = 0)
        
        score = - opposite_score
        
        return score



class TransD(TranslationalDecoder):
    def __init__(self,
                node_count: int,
                edge_count: int,
                node_embedding_dimensions: int,
                edge_embedding_dimensions: int,
                device: torch.device,
                initializer: Initializer | None = None,
                squared_l2: bool = True):
        """
        Implementation of TransD model detailed in the paper referenced below.

        This class inherits from the TranslationalDecoder interface, whose interface methods it implements.

        References
        ----------
        * Guoliang Ji, Shizhu He, Liheng Xu, Kang Liu, and Jun Zhao.
            
            `Knowledge Graph Embedding via Dynamic Mapping Matrix.`
            
            <https://aclweb.org/anthology/papers/P/P15/P15-1067/>
            
            In Proceedings of the 53rd Annual Meeting of the Association 
            for Computational Linguistics and the 7th International Joint Conference 
            on Natural Language Processing (Volume 1: Long Papers) pages 687–696, 
            Beijing, China, July 2015. Association for Computational Linguistics.

        Arguments
        ---------
        
        **node_count** *(int)*
        : Number of nodes in the knowledge graph.
        
        **edge_count** *(int)*
        : Number of edges in the knowledge graph.
        
        **node_embedding_dimensions** *(int)*
        : Dimensions of node embeddings.
        
        **edge_embedding_dimensions** *(int)*
        : Dimensions of edge embeddings.

        **device** *(torch.device)*
        : The device of the decoder-specific embeddings. Must be the same as the knowledge graph embeddings.

        Attributes
        ----------
        
        **node_count** *(int)*
        : Number of nodes in the knowledge graph.
        
        **edge_count** *(int)*
        : Number of edges in the knowledge graph.
        
        **node_embedding_dimensions** *(int)*
        : Dimensions of node embeddings.
        
        **edge_embedding_dimensions** *(int)*
        : Dimensions of edge embeddings.
        
        **node_projection_vector** *(torch.nn.Parameter, shape: [node_count, node_embedding_dimensions])*
        : Node-specific vector used to build projection matrices. See paper for more details.
        : Initialized with Xavier uniform distribution and then normalized.
        
        **edge_projection_vector** *(torch.nn.Parameter, shape: [edge_count, edge_embedding_dimensions])*
        : Edge-specific vector used to build projection matrices. See paper for more details.
        : Initialized with Xavier uniform distribution and then normalized.
        
        **dissimilarity** *(function described in `torchkge.utils.dissimilarities`)*
        : The dissimilarity function used to compare translated head embeddings 
        to tail embeddings.
        : See details from torchkge here: <https://torchkge.readthedocs.io/en/latest/reference/utils.html#dissimilarities>
        
        **evaluated_projections** *(bool)*
        : Indicates whether projected_nodes has been computed.
        : This should be set to True every time a backward pass is done in train mode.
        
        **projected_nodes** *(torch.nn.Parameter, shape: [edge_count, node_count, edge_embedding_dimensions])*
        : Contains the projection of each node in each edge-specific sub-space.

        """
        super().__init__()

        self.node_count = node_count
        self.edge_count = edge_count
        self.node_embedding_dimensions = node_embedding_dimensions
        self.edge_embedding_dimensions = edge_embedding_dimensions
        
        initializer = initializer or Initializer()
        # TODO: Might be changed to have 2 embedding spaces instead (meaning it will be encoded by a GNN if present)
        self.node_projection_vector = initializer.initialize_embedding(self.node_count,
                                                                       self.node_embedding_dimensions,
                                                                       device,
                                                                       target = "decoder")
        self.edge_projection_vector = initializer.initialize_embedding(self.edge_count, 
                                                                       self.edge_embedding_dimensions, 
                                                                       device,
                                                                       target = "decoder")

        self.dissimilarity = l2_dissimilarity_function(squared_l2)

        self.evaluated_projections = False
        self.projected_nodes = Parameter(empty(size = ( edge_count,
                                                        node_count,
                                                        node_embedding_dimensions)),
                                                        requires_grad = False)

    def embedding_parameters(self) -> list[Parameter]:
        """
        The embedding-like parameters of the decoder, which the normalizer and the regularizer can be
        applied to (`decoder` target): the node and edge projection vectors, L2-normalized by TorchKGE.
        """
        return [self.node_projection_vector, self.edge_projection_vector]

    def score(  self,
                *,
                head_embeddings: Tensor,
                tail_embeddings: Tensor,
                edge_embeddings: Tensor,
                head_indices: Tensor,
                tail_indices: Tensor,
                edge_indices: Tensor,
                **_) -> Tensor:
        """
        Compute the score function for the triplets given as argument.
        
        See referenced paper for more details on the score: 
        https://aclanthology.org/P15-1067/

        Arguments
        ---------
        
        **head_embeddings** *(torch.Tensor, dtype: torch.float, shape: [batch_size, node_embedding_dimensions], keyword-only)*
        : Embeddings of the head nodes in the knowledge graph.
        
        **tail_embeddings** *(torch.Tensor, dtype: torch.float, shape: [batch_size, node_embedding_dimensions], keyword-only)*
        : Embeddings of the tail nodes in the knowledge graph.
        
        **edge_embeddings** *(torch.Tensor, dtype: torch.float, shape: [batch_size, edge_embedding_dimensions], keyword-only)*
        : The edge embeddings.
        
        **head_indices** *(torch.Tensor, dtype: torch.long, shape: [batch_size], keyword-only)*
        : The indices of the head nodes (from KG).
        
        **edge_indices** *(torch.Tensor, dtype: torch.long, shape: [batch_size], keyword-only)*
        : The indices of the edges (from KG).
        
        **tail_indices** *(torch.Tensor, dtype: torch.long, shape: [batch_size], keyword-only)*
        : The indices of the tail nodes (from KG).

        Returns
        -------
        
        **batch_score** *(torch.Tensor, dtype: torch.float, shape: [batch_size])*
        : The score of each triplet as a tensor.
        
        The head, tail and edge embeddings are expected to be normalized
        between the encoder and the decoder step: this used to be done by
        this `score` method itself (row-wise L2 normalization), and is now
        gathered in the `Normalizer` module (see `kgate.normalizers`),
        selected through the configuration (`[model.normalizer]`) and applied
        by the Architect (see `Architect.scoring_function`). To restore the
        historical behavior of this decoder, set `[model.normalizer]
        training_parameters = "all"` (it used to normalize its edge
        embeddings as well).
        
        """
        head_projected_vectors = normalize(self.node_projection_vector[head_indices], p = 2, dim = 1)
        tail_projected_vectors = normalize(self.node_projection_vector[tail_indices], p = 2, dim = 1)
        edge_projected_vectors = normalize(self.edge_projection_vector[edge_indices], p = 2, dim = 1)

        projected_heads = self.project(head_embeddings, head_projected_vectors, edge_projected_vectors)
        projected_tails = self.project(tail_embeddings, tail_projected_vectors, edge_projected_vectors)
        
        batch_score = - self.dissimilarity( projected_heads + edge_embeddings,
                                            projected_tails)
        
        return batch_score
    
    
    def project(self,
                nodes: Tensor,
                node_projection_vector: Tensor,
                edge_projection_vector: Tensor
                ) -> Tensor:
        """
        Project the given nodes onto the projection vector.
        
        Arguments
        ---------
        
        **nodes** *(torch.Tensor, shape: [batch_size, node_embedding_dimensions])*
        : The node embeddings to project.
        
        **node_projection_vector** *(torch.Tensor, shape: [batch_size, node_embedding_dimensions])*
        : The node-specific projection vectors (one per node of the batch).
        
        **edge_projection_vector** *(torch.Tensor, shape: [batch_size, edge_embedding_dimensions])*
        : The edge-specific projection vectors (one per edge of the batch).
        
        Returns
        -------
        
        **projected_nodes_tensor** *(torch.Tensor, shape: [batch_size, edge_embedding_dimensions])*
        : The projected node embeddings, where each node is projected according to 
        : the scalar product with its node projection vector and the edge projection vector.
        
        """
        batch_size = nodes.shape[0]

        scalar_product = (nodes * node_projection_vector).sum(dim = 1)
        projected_nodes_tensor = (edge_projection_vector * scalar_product.view(batch_size, 1))

        return projected_nodes_tensor + nodes[:, :self.edge_embedding_dimensions]
    
    
    def normalize_parameters(self,
                            node_embeddings: nn.ParameterList,
                            edge_embeddings: nn.Parameter
                            ) -> tuple[nn.ParameterList, nn.Parameter]:
        """
        Normalize parameters for the TransD model.
        
        According to the original paper, the node embeddings, the edge embeddings 
        and both projection vectors should be normalized.
        
        Arguments
        ---------
        
        **node_embeddings** *(torch.nn.ParameterList, dtype: torch.float)*
        : The node embedding as a ParameterList containing one Parameter per node type,
        : each of shape [node_count for the node type, node_embedding_dimensions],
        : or only one if there is no node type.
        
        **edge_embeddings** *(torch.nn.Parameter, dtype: torch.float, shape: [edge_count, edge_embedding_dimensions])*
        : The edge embedding.
        
        Returns
        -------
        
        **node_embeddings** *(torch.nn.ParameterList, dtype: torch.float)*
        : The normalized node embedding object (row-wise L2 normalization in place).
        
        **edge_embeddings** *(torch.nn.Parameter, dtype: torch.float)*
        : The normalized edge embedding object.
        
        Both projection vectors of the model are also normalized in place.
        
        """
        for embedding in node_embeddings:
            embedding.data = normalize(embedding.data, p = 2, dim = 1)

        edge_embeddings.data = normalize(edge_embeddings.data, p = 2, dim = 1)

        self.node_projection_vector = normalize(self.node_projection_vector, p = 2, dim = 1)
        self.edge_projection_vector = normalize(self.edge_projection_vector, p = 2, dim = 1)

        return node_embeddings, edge_embeddings


    def get_embeddings(self) -> dict[str, Tensor]:
        """
        Return the decoder-specific embeddings of the current model,
        i.e. the node and edge projection vectors.
        
        Returns
        -------
        
        **embeddings** *(dict[str, torch.Tensor])*
        : Key: "node_projection_vector", "edge_projection_vector"
        : Value: tensors of shape [node_count, node_embedding_dimensions] and 
        : [edge_count, edge_embedding_dimensions] respectively
        
        """
        return {"node_projection_vector": self.node_projection_vector.data,
                "edge_projection_vector": self.edge_projection_vector.data}
    
    
    def inference_prepare_candidates(self,
                                    *,
                                    node_embeddings: Tensor,
                                    edge_embeddings: nn.Parameter,
                                    head_indices: Tensor,
                                    tail_indices: Tensor,
                                    edge_indices: Tensor,
                                    node_inference: bool = True
                                    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        """
        Link prediction evaluation helper function. Get node embeddings 
        and edge embeddings. The output will be fed to the 
        `inference_score` method.

        Arguments
        ---------
        
        **node_embeddings** *(torch.Tensor, dtype: torch.float, shape: [node_count, node_embedding_dimensions], keyword-only)*
        : Embeddings of all nodes.
        
        **edge_embeddings** *(torch.nn.Parameter, dtype: torch.float, shape: [edge_count, edge_embedding_dimensions], keyword-only)*
        : Embeddings of all edges.
        
        **head_indices** *(torch.Tensor, dtype: torch.long, shape: [batch_size], keyword-only)*
        : The indices of the head nodes (from KG).
        
        **tail_indices** *(torch.Tensor, dtype: torch.long, shape: [batch_size], keyword-only)*
        : The indices of the tail nodes (from KG).
        
        **edge_indices** *(torch.Tensor, dtype: torch.long, shape: [batch_size], keyword-only)*
        : The indices of the edges (from KG).
        
        **node_inference** *(bool, optional, default to True, keyword-only)*
        : If True, prepare candidate nodes; otherwise, prepare candidate edges.

        Returns
        -------
        
        **head_embeddings** *(torch.Tensor, dtype: torch.float)*
        : Head node embeddings: shape [batch_size, node_embedding_dimensions]
        : when inferring nodes, [batch_size, edge_count, node_embedding_dimensions] when inferring edges.
        
        **tail_embeddings** *(torch.Tensor, dtype: torch.float)*
        : Tail node embeddings, with the same shape as `head_embeddings`.
        
        **edge_embeddings_inferred** *(torch.Tensor, dtype: torch.float, shape: [batch_size, edge_embedding_dimensions])*
        : Edge embeddings.
        
        **candidates** *(torch.Tensor, dtype: torch.float)*
        : Candidate embeddings: shape [batch_size, node_count, node_embedding_dimensions]
        : when inferring nodes, [batch_size, edge_count, edge_embedding_dimensions] when inferring edges.

        """
        batch_size = head_indices.shape[0]

        if not self.evaluated_projections:
            self.evaluate_projections(node_embeddings)

        edge_embeddings_inferred = edge_embeddings[edge_indices]

        if node_inference:
            head_embeddings = self.projected_nodes[edge_indices, head_indices]  # shape: [batch_size, self.node_embedding_dimensions]
            tail_embeddings = self.projected_nodes[edge_indices, tail_indices]  # shape: [batch_size, self.node_embedding_dimensions]
            candidates = self.projected_nodes[edge_indices]  # shape: [batch_size, self.edge_count, self.node_embedding_dimensions]
        else:
            head_embeddings = self.projected_nodes[:, head_indices].transpose(0, 1)  # shape: [batch_size, self.edge_count, self.edge_embedding_dimensions]
            tail_embeddings = self.projected_nodes[:, tail_indices].transpose(0, 1)  # shape: [batch_size, self.edge_count, self.edge_embedding_dimensions]
            candidates = edge_embeddings.data.unsqueeze(0).expand(batch_size, self.edge_count, self.edge_embedding_dimensions)  # shape: [batch_size, self.edge_count, self.node_embedding_dimensions]

        return head_embeddings, tail_embeddings, edge_embeddings_inferred, candidates


    def evaluate_projections(self,
                            node_embeddings: Tensor):
        """
        Link prediction evaluation helper function. Project all nodes 
        according to each edge. Calling this method at the beginning of 
        link prediction makes the process faster by computing projections only 
        once.

        Arguments
        ---------
        
        **node_embeddings** *(torch.Tensor, dtype: torch.float, shape: [node_count, node_embedding_dimensions], keyword-only)*
        : Embeddings of all nodes.

        Notes
        -----
        
        Assure that `self.evaluated_projections` is True. 
        First check if it already is to avoid unnecessary calculations.
            
        """
        if self.evaluated_projections:
            return

        for i in tqdm(range(self.node_count), unit = "nodes", desc = "Projecting nodes"):
            edge_projection_vector = self.edge_projection_vector

            mask = tensor([i], device = edge_projection_vector.device).long()

            # TODO: find better name
            masked_node_embeddings = node_embeddings[mask]

            node_projection_vector = self.node_projection_vector[i]

            scalar_product = (node_projection_vector * masked_node_embeddings).sum(dim = 0)
            projected_nodes = scalar_product * edge_projection_vector + masked_node_embeddings[:self.edge_embedding_dimensions].view(1, -1)

            self.projected_nodes[:, i, :] = projected_nodes

            del projected_nodes

        self.evaluated_projections = True



class TorusE(TranslationalDecoder):
    def __init__(self,
                dissimilarity_type: Literal["L1", "torus_L1", "torus_L2", "torus_eL2"]):
        """
        Implementation of TorusE model detailed in the paper referenced below.

        This class inherits from the TranslationalDecoder interface, whose interface methods it implements.

        References
        ----------
        
        * Takuma Ebisu and Ryutaro Ichise
            
            `TorusE: Knowledge Graph Embedding on a Lie Group.`
            
            <https://arxiv.org/abs/1711.05435>
            
            In Proceedings of the 32nd AAAI Conference on Artificial Intelligence 
            (New Orleans, LA, USA, Feb. 2018),AAAI Press, pp. 1819–1826.

        Arguments
        ---------
        
        **dissimilarity_type** *(Literal["L1", "torus_L1", "torus_L2", "torus_eL2"])*
        : The type of dissimilarity function that will be used, 
        either "L1", "torus_L1", "torus_L2" or "torus_eL2".

        Raises
        ------
        
        **ValueError**
        : The dissimilarity_type must be "L1", "torus_L1", "torus_L2" or "torus_eL2".

        Attributes
        ----------
        
        **dissimilarity** *(Callable)*
        : The dissimilarity function used to compare translated head embeddings 
        to tail embeddings.
        : See details from torchkge here: https://torchkge.readthedocs.io/en/latest/reference/utils.html#dissimilarities
        
        **normalized** *(bool)*
        : True if parameters are normalized.

        """
        super().__init__()

        match dissimilarity_type:
            case "L1":
                self.dissimilarity = l1_dissimilarity
            case "torus_L1":
                self.dissimilarity = l1_torus_dissimilarity
            case "torus_L2":
                self.dissimilarity = l2_torus_dissimilarity
            case "torus_eL2":
                self.dissimilarity = el2_torus_dissimilarity
            case _:
                raise ValueError(f"TorusE decoder can only use `L1`, `torus_L1`, `torus_L2` or `torus_eL2` dissimilarity, but got \"{dissimilarity_type}\"")

        self.normalized = False
    
    
    def score(  self,
                *,
                head_embeddings: Tensor,
                tail_embeddings: Tensor,
                edge_embeddings: Tensor,
                **_) -> Tensor:
        """
        Compute the score function for the triplets given as argument.
        
        See referenced paper for more details on the score: 
        <https://arxiv.org/abs/1711.05435>

        Arguments
        ---------
        
        **head_embeddings** *(torch.Tensor, dtype: torch.float, shape: [batch_size, node_embedding_dimensions], keyword-only)*
        : Embeddings of the head nodes in the knowledge graph.
        
        **tail_embeddings** *(torch.Tensor, dtype: torch.float, shape: [batch_size, node_embedding_dimensions], keyword-only)*
        : Embeddings of the tail nodes in the knowledge graph.
        
        **edge_embeddings** *(torch.Tensor, dtype: torch.float, shape: [batch_size, edge_embedding_dimensions], keyword-only)*
        : Embeddings of edges.

        Returns
        -------
        
        **batch_score** *(torch.Tensor, dtype: torch.float, shape: [batch_size])*
        : The score of each triplet as a tensor.
        
        """
        self.normalized = False

        fractionned_head_embeddings = head_embeddings.frac()
        fractionned_tail_embeddings = tail_embeddings.frac()
        fractionned_edge_embeddings = edge_embeddings.frac()

        batch_score = - self.dissimilarity( fractionned_head_embeddings + fractionned_edge_embeddings,
                                            fractionned_tail_embeddings)
        
        return batch_score


    def normalize_parameters(self,
                            node_embeddings: nn.ParameterList,
                            edge_embeddings: nn.Parameter
                            ) -> tuple[nn.ParameterList, nn.Parameter]:
        """
        Normalize parameters for the TorusE model.
        
        According to the original paper, only the fraction of the embeddings 
        should be kept in the normalization step.
        
        Arguments
        ---------
        
        **node_embeddings** *(torch.nn.ParameterList, dtype: torch.float)*
        : The node embedding as a ParameterList containing one Parameter per node type,
        : each of shape [node_count for the node type, node_embedding_dimensions],
        : or only one if there is no node type.
        
        **edge_embeddings** *(torch.nn.Parameter, dtype: torch.float, shape: [edge_count, edge_embedding_dimensions])*
        : The edge embedding.
        
        Returns
        -------
        
        **node_embeddings** *(torch.nn.ParameterList, dtype: torch.float)*
        : The normalized node embedding object (fraction kept in place).
        
        **edge_embeddings** *(torch.nn.Parameter, dtype: torch.float)*
        : The normalized edge embedding object (fraction kept in place).
        
        """
        for embedding in node_embeddings:
            embedding.data.frac_() # Inplace fraction

        edge_embeddings.data.frac_()
        self.normalized = True

        return node_embeddings, edge_embeddings
    
    
    def inference_prepare_candidates(self,
                                    *,
                                    node_embeddings: Tensor,
                                    edge_embeddings: nn.Parameter,
                                    head_indices: Tensor,
                                    tail_indices: Tensor,
                                    edge_indices: Tensor,
                                    node_inference: bool = True
                                    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        """
        Link prediction evaluation helper function. Get node embeddings 
        and edge embeddings. The output will be fed to the 
        `inference_score` method.

        Arguments
        ---------
        
        **node_embeddings** *(torch.Tensor, dtype: torch.float, shape: [node_count, node_embedding_dimensions], keyword-only)*
        : Embeddings of all nodes.
        
        **edge_embeddings** *(torch.nn.Parameter, dtype: torch.float, shape: [edge_count, edge_embedding_dimensions], keyword-only)*
        : Embeddings of all edges.
        
        **head_indices** *(torch.Tensor, dtype: torch.long, shape: [batch_size], keyword-only)*
        : The indices of the head nodes (from KG).
        
        **tail_indices** *(torch.Tensor, dtype: torch.long, shape: [batch_size], keyword-only)*
        : The indices of the tail nodes (from KG).
        
        **edge_indices** *(torch.Tensor, dtype: torch.long, shape: [batch_size], keyword-only)*
        : The indices of the edges (from KG).
        
        **node_inference** *(bool, optional, default to True, keyword-only)*
        : If True, prepare candidate nodes; otherwise, prepare candidate edges.

        Returns
        -------
        
        **head_embeddings** *(torch.Tensor, dtype: torch.float, shape: [batch_size, node_embedding_dimensions])*
        : Head node embeddings.
        
        **tail_embeddings** *(torch.Tensor, dtype: torch.float, shape: [batch_size, node_embedding_dimensions])*
        : Tail node embeddings.
        
        **edge_embeddings_inferred** *(torch.Tensor, dtype: torch.float, shape: [batch_size, edge_embedding_dimensions])*
        : Edge embeddings.
        
        **candidates** *(torch.Tensor, dtype: torch.float, shape: [batch_size, node_count or edge_count, node_embedding_dimensions])*
        : Candidate embeddings for nodes or edges.
        """
        batch_size = head_indices.shape[0]

        if not self.normalized:
            # Very ugly transformation of the node embeddings into a ParameterList just for normalization
            # TODO: smoothen the cast (or avoid it)
            self.normalize_parameters(ParameterList([Parameter(node_embeddings)]), edge_embeddings)

        head_embeddings = node_embeddings[head_indices]
        tail_embeddings = node_embeddings[tail_indices]
        edge_embeddings_inferred = edge_embeddings[edge_indices]

        if node_inference:
            # Prepare candidates for every node
            candidates = node_embeddings
        else:
            # Prepare candidates for every edge
            candidates = edge_embeddings.data
            
        candidates = candidates.unsqueeze(0).expand(batch_size, -1, -1)
        
        return head_embeddings, tail_embeddings, edge_embeddings_inferred, candidates



class RotatE(TranslationalDecoder):
    """
    Implementation of the RotatE model (Sun et al. 2019), with an optional
    SpherE (Li et al. 2024) adaptation.

    RotatE represents each relation as a rotation in the complex space: each
    node embedding is split in a real part and an imaginary part (see
    `embedding_spaces`), the edge embedding is mapped to a rotation phase,
    and the score of a triplet is the negated L1 distance between the head and
    the rotated tail.

    When `sphere_embeddings` is enabled, each node additionally carries a
    radius (`node_radii`), and the score is computed with the SpherE formula
    (see `sphere_score`): a triplet is positive when the (translated) sphere
    of the head and the sphere of the tail overlap.

    This class inherits from the TranslationalDecoder interface, whose
    interface methods it implements.

    References
    ----------
    
    Zhiqing Sun, Zhihong Deng, Jian-Yun Nie, Jian Tang.
    
    `RotatE: Knowledge Graph Embedding by Relational Rotation in Complex Space.`
    
    International Conference on Learning Representations (ICLR 2019).
    
    https://arxiv.org/abs/1902.10197
    
    Zihao Li, Yuyi Ao, Jingrui He.
    
    `SpherE: Expressive and Interpretable Knowledge Graph Embedding for Set Retrieval.`
    
    ACM SIGIR Conference on Research and Development in Information Retrieval (SIGIR 2024), July 14–18, 2024, Washington, DC, USA.
    
    https://arxiv.org/abs/2404.19130

    Arguments
    ---------
    
    **node_count** *(int)*
    : Number of nodes in the knowledge graph.
    
    **edge_count** *(int)*
    : Number of edges in the knowledge graph.
    
    **embedding_dimensions** *(int)*
    : Dimensions of the (real) node and edge embeddings. Node embeddings are
    : stored with `2 * embedding_dimensions` columns (real and imaginary parts).
    
    **device** *(torch.device)*
    : The device of the decoder-specific embeddings (`node_radii`). Must be the
    : same as the knowledge graph embeddings.
    
    **sphere_embeddings** *(bool, default to False)*
    : If node embeddings should be considered as spheres, and edge embeddings as a translation to apply.
    : Adaptation of SpherE.
    
    **alpha** *(float, default to -1)*
    : Hyperparameter used for spheric scoring (radius penalty weight on the head).
    : Only used if `sphere_embeddings` is True.
    
    **beta** *(float, default to -1)*
    : Hyperparameter used for spheric scoring (radius penalty weight on the tail).
    : Only used if `sphere_embeddings` is True.

    Attributes
    ----------
    
    **node_count** *(int)*
    : Number of nodes in the knowledge graph.
    
    **edge_count** *(int)*
    : Number of edges in the knowledge graph.
    
    **embedding_dimensions** *(int)*
    : Dimensions of the (real) node and edge embeddings.
    
    **embedding_spaces** *(int)*
    : Number of "spaces" the node embeddings are split in (2 for the real and
    : imaginary parts of the complex space).
    
    **embedding_range** *(float)*
    : Range of the edge embeddings, assumed in [-embedding_range, embedding_range];
    : they are mapped to rotation phases in [-pi, pi] in `score`.
    
    **dissimilarity** *(function described in `torchkge.utils.dissimilarities`)*
    : The dissimilarity function used to compare translated head embeddings
    : to tail embeddings (L1 for RotatE).
    : See details from torchkge here: https://torchkge.readthedocs.io/en/latest/reference/utils.html#dissimilarities
    
    **sphere_embeddings** *(bool)*
    : If node embeddings should be considered as spheres (SpherE adaptation).
    
    **node_radii** *(torch.nn.Parameter, shape: [node_count, 1])*
    : Radius of each node (SpherE adaptation).
    : Used only if `sphere_embeddings` is True.
    
    **alpha** *(float)*
    : Hyperparameter used for spheric scoring (radius penalty weight on the head).
    
    **beta** *(float)*
    : Hyperparameter used for spheric scoring (radius penalty weight on the tail).
    
    """
    def __init__(self,
                node_count: int,
                edge_count: int,
                embedding_dimensions: int,
                device: torch.device,
                sphere_embeddings: bool = False,
                alpha: float = -1.0,
                beta: float = -1.0):
        super().__init__()

        self.node_count = node_count
        self.edge_count = edge_count
        self.embedding_dimensions = embedding_dimensions
        
        self.embedding_spaces = 2
        
        # The edge embeddings are assumed to live in [-1, 1] (the Xavier uniform
        # initialization used by `Initializer` keeps them in this range for the
        # typical embedding dimensions), and are mapped to rotation phases in
        # [-pi, pi] in `score`.
        self.embedding_range = 1.0

        self.dissimilarity = l1_dissimilarity
        
        # For SpherE (Li et al. 2024)
        self.sphere_embeddings = sphere_embeddings
        self.node_radii = Initializer().initialize_embedding(self.node_count, 1, device)	# 1 for the sphere radius
        self.alpha = alpha
        self.beta = beta


    def score(  self,
                *,
                head_embeddings: Tensor,
                tail_embeddings: Tensor,
                edge_embeddings: Tensor,
                head_indices: Tensor = None,
                tail_indices: Tensor = None,
                **_) -> Tensor:
        """
        Compute the score function for the triplets given as argument.
        
        Each node embedding is split in a real part and an imaginary part;
        the edge embedding is mapped to a rotation phase (see
        `embedding_range`), and the score is the negated L1 distance between
        the head and the rotated tail in the complex space.

        See referenced paper for more details on the score:
        https://arxiv.org/abs/1902.10197

        Arguments
        ---------
        
        **head_embeddings** *(torch.Tensor, dtype: torch.float, shape: [batch_size, 2 * embedding_dimensions], keyword-only)*
        : Embeddings of the head nodes in the knowledge graph.
        : Real part followed by imaginary part.
        
        **tail_embeddings** *(torch.Tensor, dtype: torch.float, shape: [batch_size, 2 * embedding_dimensions], keyword-only)*
        : Embeddings of the tail nodes in the knowledge graph.
        : Real part followed by imaginary part.
        
        **edge_embeddings** *(torch.Tensor, dtype: torch.float, shape: [batch_size, embedding_dimensions], keyword-only)*
        : The edge embeddings.
        
        **head_indices** *(torch.Tensor, dtype: torch.long, shape: [batch_size], keyword-only, optional)*
        : The indices of the head nodes (from KG).
        : Required if `sphere_embeddings` is `True` (used to look up the node radii).
        
        **tail_indices** *(torch.Tensor, dtype: torch.long, shape: [batch_size], keyword-only, optional)*
        : The indices of the tail nodes (from KG).
        : Required if `sphere_embeddings` is `True` (used to look up the node radii).

        Returns
        -------
        
        **score** *(torch.Tensor, dtype: torch.float, shape: [batch_size])*
        : The score of each triplet as a tensor (negated L1 dissimilarity, or
        : the SpherE score if `sphere_embeddings` is True).
        
        """
        real_head_embeddings, imaginary_head_embeddings = tensor_split(head_embeddings, 2, dim = 1)
        real_tail_embeddings, imaginary_tail_embeddings = tensor_split(tail_embeddings, 2, dim = 1)
        
        # If the edge embeddings have the same dimension as the node embeddings
        # (i.e. `2 * embedding_dimensions`), they are stored as [cos(phase), sin(phase)]
        # pairs and the rotation is applied via complex multiplication.
        # Otherwise, the edge embeddings are the raw phases in [-embedding_range, embedding_range]
        # and must be mapped to [-pi, pi] first.
        if edge_embeddings.shape[-1] == head_embeddings.shape[-1]:
            # Edge embeddings are already [cos, sin] pairs; use them directly.
            real_edge_embeddings, imaginary_edge_embeddings = tensor_split(edge_embeddings, 2, dim = 1)
        else:
            # Map the edge embeddings (assumed in [-embedding_range, embedding_range])
            # to rotation phases uniformly distributed in [-pi, pi]
            phase_edge = edge_embeddings / (self.embedding_range / pi)
            real_edge_embeddings = torch.cos(phase_edge)
            imaginary_edge_embeddings = torch.sin(phase_edge)
        
        real_score = (real_edge_embeddings * real_tail_embeddings + imaginary_edge_embeddings * imaginary_tail_embeddings) - real_head_embeddings
        imaginary_score = (real_edge_embeddings * imaginary_tail_embeddings - imaginary_edge_embeddings * real_tail_embeddings) - imaginary_head_embeddings
        
        # Per-dimension complex distance (norm of the 2-vector [real, imaginary])
        score = stack([real_score, imaginary_score], dim = 0)
        score = score.norm(dim = 0)
        
        # L1 dissimilarity, negated (the margin is applied by the loss function)
        score = - score.sum(dim = 1)
        
        # Apply spheric embeddings (SpherE, Li et al. 2024)
        if self.sphere_embeddings:
            if head_indices is None or tail_indices is None:
                raise ValueError(
                    "`head_indices` and `tail_indices` are required by `RotatE.score` when `sphere_embeddings` is True "
                    "(they are used to look up the node radii).")
            # `score` holds -dissimilarity; `sphere_score` expects the raw dissimilarity.
            score = self.sphere_score(head_indices = head_indices,
                                      tail_indices = tail_indices,
                                      dissimilarity_score = -score)
        
        return score
    
    
    def inference_prepare_candidates(self,
                                    *,
                                    node_embeddings: Tensor,
                                    edge_embeddings: nn.Parameter,
                                    head_indices: Tensor,
                                    tail_indices: Tensor,
                                    edge_indices: Tensor,
                                    node_inference: bool = True
                                    ) -> Tuple[
                                        Tuple[Tensor, Tensor],
                                        Tuple[Tensor, Tensor],
                                        Tuple[Tensor, Tensor],
                                        Tuple[Tensor, Tensor]]:
        """
        Link prediction evaluation helper function. Get node embeddings
        and edge embeddings. The output will be fed to the
        `inference_score` method.

        Arguments
        ---------
        
        **node_embeddings** *(torch.Tensor, dtype: torch.float, shape: [node_count, 2 * embedding_dimensions], keyword-only)*
        : Embeddings of all nodes (real part followed by imaginary part).
        
        **edge_embeddings** *(nn.Parameter, dtype: torch.float, shape: [edge_count, embedding_dimensions], keyword-only)*
        : Embeddings of all edges.
        
        **head_indices** *(torch.Tensor, dtype: torch.long, shape: [batch_size], keyword-only)*
        : The indices of the head nodes (from KG).
        
        **tail_indices** *(torch.Tensor, dtype: torch.long, shape: [batch_size], keyword-only)*
        : The indices of the tail nodes (from KG).
        
        **edge_indices** *(torch.Tensor, dtype: torch.long, shape: [batch_size], keyword-only)*
        : The indices of the edges (from KG).
        
        **node_inference** *(bool, optional, default to True, keyword-only)*
        : If True, prepare candidate nodes; otherwise, prepare candidate edges.
        
        Returns
        -------
        
        **(real_head_embeddings, imaginary_head_embeddings)** *(Tuple[Tensor, Tensor])*
        : Head node embeddings, both the real and the imaginary ones.
        
        **(real_tail_embeddings, imaginary_tail_embeddings)** *(Tuple[Tensor, Tensor])*
        : Tail node embeddings, both the real and the imaginary ones.
        
        **(real_edge_embeddings, imaginary_edge_embeddings)** *(Tuple[Tensor, Tensor])*
        : Edge embeddings, both the real and the imaginary ones.
        
        **(real_candidates, imaginary_candidates)** *(Tuple[Tensor, Tensor])*
        : Candidate embeddings for nodes or edges, both the real and the imaginary ones.

        """
        batch_size = head_indices.shape[0]

        real_head_embeddings, imaginary_head_embeddings = tensor_split(node_embeddings[head_indices], 2, dim = 1)
        real_tail_embeddings, imaginary_tail_embeddings = tensor_split(node_embeddings[tail_indices], 2, dim = 1)
        real_edge_embeddings, imaginary_edge_embeddings = tensor_split(edge_embeddings[edge_indices], 2, dim = 1)

        if node_inference:
            real_candidates, imaginary_candidates = tensor_split(node_embeddings, 2, dim = 1)
        else:
            real_candidates, imaginary_candidates = tensor_split(edge_embeddings.data, 2, dim = 1)
        
        real_candidates = real_candidates.unsqueeze(0).expand(batch_size, -1, -1)
        imaginary_candidates = imaginary_candidates.unsqueeze(0).expand(batch_size, -1, -1)

        return  (real_head_embeddings, imaginary_head_embeddings), \
                (real_tail_embeddings, imaginary_tail_embeddings), \
                (real_edge_embeddings, imaginary_edge_embeddings), \
                (real_candidates, imaginary_candidates)
    
    
    def inference_score(self,
                        *,
                        head_embeddings: Tuple[Tensor, Tensor],
                        tail_embeddings: Tuple[Tensor, Tensor],
                        edge_embeddings: Tuple[Tensor, Tensor]
                        ) -> Tensor:
        """
        Link prediction evaluation helper function. Compute the scores
        of (head, candidate, edge) or (candidate, tail, edge) for any candidate.
        The arguments should match the ones of `inference_prepare_candidates`.

        Arguments
        ---------
        
        **head_embeddings** *(Tuple[torch.Tensor, torch.Tensor], dtype: torch.float, shape: [batch_size, embedding_dimensions], keyword-only)*
        : Embeddings of the head nodes in the knowledge graph.
        : The first tensor corresponds to the real embeddings, the second one to the imaginary embeddings.
        
        **tail_embeddings** *(Tuple[torch.Tensor, torch.Tensor], dtype: torch.float, shape: [batch_size, embedding_dimensions], keyword-only)*
        : Embeddings of the tail nodes in the knowledge graph.
        : The first tensor corresponds to the real embeddings, the second one to the imaginary embeddings.
        
        **edge_embeddings** *(Tuple[torch.Tensor, torch.Tensor], dtype: torch.float, shape: [batch_size, embedding_dimensions], keyword-only)*
        : Embeddings of the edges in the knowledge graph.
        : The first tensor corresponds to the real embeddings, the second one to the imaginary embeddings.

        Raises
        ------
        
        **ValueError**
        : If none of the embeddings have a shape adapted to be inferred. Shapes must be of 3 for `head_embeddings`, `tail_embeddings` and `edge_embeddings`.

        Returns
        -------
        
        **score** *(torch.Tensor, dtype: torch.float, shape: [batch_size, candidate_count])*
        : Tensor of score values.
        : First dimension: incomplete triplets tested.
        : Second dimension: candidate indices.
        : For example, if the function is called to infer the score of tails:
        : First dimension: (head_indices, edge_indices)
        : Second dimension: tail_indices
        
        """
        real_head_embeddings, imaginary_head_embeddings = head_embeddings
        real_tail_embeddings, imaginary_tail_embeddings = tail_embeddings
        real_edge_embeddings, imaginary_edge_embeddings = edge_embeddings
        
        batch_size = real_head_embeddings.shape[0]
        
        real_head_embeddings_shape = len(real_head_embeddings.shape)
        real_tail_embeddings_shape = len(real_tail_embeddings.shape)
        real_edge_embeddings_shape = len(real_edge_embeddings.shape)
        # Simplifying cases of inference
        if real_head_embeddings_shape == 3 and \
            real_tail_embeddings_shape == 2 and \
            real_edge_embeddings_shape == 2:
                inference_target = "heads"
        elif real_head_embeddings_shape == 2 and \
            real_tail_embeddings_shape == 3 and \
            real_edge_embeddings_shape == 2:
                inference_target = "tails"
        elif real_head_embeddings_shape == 2 and \
            real_tail_embeddings_shape == 2 and \
            real_edge_embeddings_shape == 3:
                inference_target = "edges"
        else:
            raise ValueError("Mismatch in the shapes of the embeddings. To properly infer tails, heads or edges, the corresponding tensor must be of length 3 and the other two of length 2.")

        # The score is linear in the real and imaginary parts of the candidates: score
        # each part with a matrix product (see `scoring_utils.candidate_dot`) instead of
        # materializing the [batch_size, candidate_count, embedding_dimensions] products.
        if inference_target == "heads":
            score = candidate_dot(real_edge_embeddings * real_tail_embeddings
                                  + imaginary_edge_embeddings * imaginary_tail_embeddings,
                                  real_head_embeddings) \
                  + candidate_dot(real_edge_embeddings * imaginary_tail_embeddings
                                  - imaginary_edge_embeddings * real_tail_embeddings,
                                  imaginary_head_embeddings)
            return score
        elif inference_target == "tails":
            score = candidate_dot(real_head_embeddings * real_edge_embeddings
                                  - imaginary_head_embeddings * imaginary_edge_embeddings,
                                  real_tail_embeddings) \
                  + candidate_dot(real_head_embeddings * imaginary_edge_embeddings
                                  + imaginary_head_embeddings * real_edge_embeddings,
                                  imaginary_tail_embeddings)
            return score
        elif inference_target == "edges":
            score = candidate_dot(real_head_embeddings * real_tail_embeddings
                                  + imaginary_head_embeddings * imaginary_tail_embeddings,
                                  real_edge_embeddings) \
                  + candidate_dot(real_head_embeddings * imaginary_tail_embeddings
                                  - imaginary_head_embeddings * real_tail_embeddings,
                                  imaginary_edge_embeddings)
            return score
    

    def sphere_score(self,
                    *,
                    head_indices: Tensor,
                    tail_indices: Tensor,
                    dissimilarity_score: Tensor
                    )-> Tensor:
        """
        SpherE (Li et al. 2024) score function.
        
        Each node is represented by a center and a radius (`node_radii`); the
        edge is a rotation applied to the head. A triplet is positive when
        the rotated sphere of the head and the sphere of the tail overlap,
        i.e. when `dissimilarity_score - radius_head - radius_tail <= 0`.

        Only used in `score` if `sphere_embeddings` is True.

        References
        ----------
        
        Zihao Li, Yuyi Ao, Jingrui He.
        
        `SpherE: Expressive and Interpretable Knowledge Graph Embedding for Set Retrieval.`
        
        ACM SIGIR Conference on Research and Development in Information Retrieval (SIGIR 2024), July 14–18, 2024, Washington, DC, USA.
        
        https://arxiv.org/abs/2404.19130

        Arguments
        ---------
        
        **head_indices** *(torch.Tensor, dtype: torch.long, shape: [batch_size], keyword-only)*
        : The indices of the head nodes for the current batch.
        
        **tail_indices** *(torch.Tensor, dtype: torch.long, shape: [batch_size], keyword-only)*
        : The indices of the tail nodes for the current batch.
        
        **dissimilarity_score** *(torch.Tensor, dtype: torch.float, shape: [batch_size], keyword-only)*
        : The raw dissimilarity (distance) of each triplet, i.e. the negated
        : output of the non-spheric `score` function.
        
        Returns
        -------
        
        **score** *(torch.Tensor, dtype: torch.float, shape: [batch_size])*
        : The score of each triplet: `-max(d - r_head - r_tail, -alpha*r_head - beta*r_tail)`.
        : Positive for a positive triplet (overlapping spheres), negative otherwise.
        
        Notes
        -----
        Only returns score values. The Architect (or the caller) interprets
        these values as booleans — yes for positive and no for negative —
        and builds the list of results, as it does for hit@k ranked lists.
        
        """
        # Radius of the head and tail nodes of each triplet
        # (`[:, 0]` keeps the radii 1-D so they broadcast against the [batch] scores)
        head_radius = self.node_radii[head_indices, 0]
        tail_radius = self.node_radii[tail_indices, 0]
        
        # SpherE score: the first row is the overlap of the two spheres
        # (negative when they overlap, i.e. when the triplet is positive);
        # the second row is the radius penalty of the SpherE regularizer.
        # The best of the two rows is kept (maximum), and the result is
        # negated so that positive scores correspond to positive triplets.
        spheric_score = torch.stack([dissimilarity_score - head_radius - tail_radius,
                                    - self.alpha * head_radius - self.beta * tail_radius], dim = 0)
        
        opposite_score, _ = torch.max(spheric_score, dim = 0)
        
        score = - opposite_score
        
        return score
