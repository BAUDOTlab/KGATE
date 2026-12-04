"""
Bilinear decoder classes for training and inference.

Original code for the decoders from TorchKGE developers
@author: Armand Boschin <aboschin@enst.fr>

Modifications and additional functionalities added by Benjamin Loire <benjamin.loire@univ-amu.fr>:
- 

The modifications are licensed under the BSD license according to the source license.

"""
from typing import Literal

import torch
from torch import matmul, Tensor, nn, tensor_split
from torch.nn.functional import normalize
from torch.nn import Module

from ..initializers import Initializer
from .scoring_utils import candidate_dot, shared_candidates


class BilinearDecoder(Module):
    def __init__(self):
        """
        Interface for bilinear decoders of KGATE.

        This interface is largely inspired by TorchKGE's BilinearModel, and exposes 
        the methods that all bilinear decoders must use to be compatible with KGATE.

        Furthermore, this interface doesn't implement anything but is a type helper. 
        However, functions from this class returning None can be used directly from inheriting classes.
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
        : The embeddings of the head nodes for the current batch.
        
        **tail_embeddings** *(torch.Tensor, dtype: torch.float, shape: [batch_size, node_embedding_dimensions], keyword-only)*
        : The embeddings of the tail nodes for the current batch.
        
        **edge_embeddings** *(torch.Tensor, dtype: torch.float, shape: [batch_size, edge_embedding_dimensions], keyword-only)*
        : The embeddings of the edges for the current batch.
        
        **head_indices** *(torch.Tensor, dtype: torch.long, shape: [batch_size], keyword-only)*
        : The indices of the head nodes for the current batch.
        
        **tail_indices** *(torch.Tensor, dtype: torch.long, shape: [batch_size], keyword-only)*
        : The indices of the tail nodes for the current batch.
        
        **edge_indices** *(torch.Tensor, dtype: torch.long, shape: [batch_size], keyword-only)*
        : The indices of the edges for the current batch.
        
        Raises
        ------
        
        **NotImplementedError**
        : The score method must be implemented by a bilinear decoder 
        inheriting from this interface.

        Returns
        -------
        
        **batch_score** *(torch.Tensor, dtype: torch.float, shape: [batch_size])*
        : The score for each triplet given as a tensor by the decoder for the batch.
        
        Notes
        -----
        
        The batch can be the whole graph if it fits in memory.
        
        Here, [batch_size] is batch.shape[1].
        
        """
        raise NotImplementedError("The `score` method must be implemented by the bilinear decoder.")


    def normalize_parameters(self,
                            node_embeddings: nn.ParameterList,
                            edge_embeddings: nn.Parameter
                            ) -> tuple[nn.ParameterList, nn.Parameter] | None:
        """
        Interface method for the decoder's parameters normalization function.

        Refer to the specific decoder for details on this function's implementation.
        
        Arguments
        ---------
        
        **node_embeddings** *(torch.nn.ParameterList, dtype: torch.float)*
        : The node embedding as a ParameterList containing one Parameter per node type,
        : each of shape [node_count for the node type, embedding_dimensions],
        : or only one if there is no node type.
        
        **edge_embeddings** *(torch.nn.Parameter, dtype: torch.float, shape: [edge_count, embedding_dimensions])*
        : The edge embedding as a nn.Parameter containing one row per edge type,
        : or only one if there is no edge type.
        
        Returns
        -------
        
        **node_embeddings** *(torch.nn.ParameterList or None, dtype: torch.float)*
        : The normalized node embedding object, with the same structure as the input.
        
        **edge_embeddings** *(torch.nn.Parameter or None, dtype: torch.float)*
        : The normalized edge embedding object.
        
        Notes
        -----
        
        The normalize_parameters method can be implemented by a bilinear decoder inheriting from this class 
        if it has specific parameters to normalize.
        
        If the decoder doesn't have dedicated normalization, nothing is returned. In 
        this case, it is not necessary to implement this method from the interface.
        
        """    
        return None


    def get_embeddings(self) -> dict[str, Tensor] | None:
        """
        Get the decoder-specific embeddings.
        
        Refer to the specific decoder for details on this function's implementation.
        
        Returns
        -------
        
        **edge_embeddings_matrix** *(dict[str, torch.Tensor] or None)*
        : Decoder-specific embeddings, or None.
        
        Notes
        -----
        
        The get_embeddings method can be implemented by a bilinear decoder inheriting from this class 
        if needed.
        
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
                                    ) -> tuple[
                                                Tensor | tuple,
                                                Tensor | tuple,
                                                Tensor | tuple,
                                                Tensor | tuple
                                                ]:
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
        : The inference_prepare_candidates method must be implemented by a bilinear decoder 
        inheriting from this interface.
        
        Returns
        -------
        
        **head_embeddings** *(torch.Tensor or tuple, dtype: torch.float, shape: [batch_size, node_embedding_dimensions])*
        : Head node embeddings.
        
        **tail_embeddings** *(torch.Tensor or tuple, dtype: torch.float, shape: [batch_size, node_embedding_dimensions])*
        : Tail node embeddings.
        
        **edge_embeddings_inferred** *(torch.Tensor or tuple, dtype: torch.float, shape: [batch_size, edge_embedding_dimensions])*
        : Edge embeddings.
        
        **candidates** *(torch.Tensor or tuple)*
        : Candidate embeddings for nodes or edges.
        
        """
        raise NotImplementedError("The `inference_prepare_candidates` method must be implemented by the bilinear decoder.")


    def inference_score(self, 
                        *,
                        head_embeddings: Tensor | tuple,
                        tail_embeddings: Tensor | tuple,
                        edge_embeddings: Tensor | tuple
                        ) -> Tensor:
        """
        Link prediction evaluation helper function. Compute the scores 
        of (head, candidate, edge) or (candidate, tail, edge) for any candidate.
        
        The arguments should match the ones of the output of `inference_prepare_candidates`.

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
        
        **NotImplementedError**
        : The inference_score method must be implemented by a bilinear decoder
        inheriting from this interface.

        Returns
        -------
        
        **score** *(torch.Tensor, dtype: torch.float, shape: [batch_size, candidate_count])*
        : Tensor of score values.
            : First dimension: incomplete triplets tested
            : Second dimension: candidate indices
        : For example, if the function is called to infer the score of tails, so (head, candidate, edge):
            : First dimension: (head_indices, edge_indices)
            : Second dimension: tail_indices
        
        """
        raise NotImplementedError("Bilinear decoders must implement the `inference_score` function themselves.")



class RESCAL(BilinearDecoder):
    def __init__(self, 
                node_count: int,
                edge_count: int,
                embedding_dimensions: int,
                device: torch.device,
                initializer: Initializer | None = None):
        r"""
        Implementation of RESCAL model detailed in the paper referenced below. In the original paper, optimization
        is done using Alternating Least Squares (ALS). Here we use iterative gradient descent optimization.

        RESCAL factorizes the adjacency tensor X of the knowledge graph, where ``X[i, j, k] = 1`` if the triplet
        (node i, edge k, node j) exists and 0 otherwise (closed-world assumption). Each slice X_k is approximated by
        ``A R_k A^T``, with A the node embeddings (one row per node) and R_k a full matrix per edge type, so that the
        score of a triplet is ``a_i^T R_k a_j``. The paper minimizes the regularized squared reconstruction error:

        .. math::
            f(A, R) = \frac{1}{2} \sum_k \| X_k - A R_k A^T \|_F^2
                    + \frac{\lambda}{2} \left( \|A\|_F^2 + \sum_k \|R_k\|_F^2 \right)

        The reconstruction term is implemented by `reconstruction_loss` (selected with the `Reconstruction`
        loss): it is a sampled version of the Frobenius norm, where the positive triplets are the non-zero
        entries of X and the negative triplets are a sample of its zero entries (the full tensor has
        ``node_count^2 * edge_count`` entries). The regularization term is the optimizer weight decay
        (`[optimizer.params] weight_decay` = λ), whose gradient ``λ θ`` is exactly the gradient of
        ``λ/2 ||θ||^2`` for the node embeddings and edge matrices.

        This class inherits from the BilinearDecoder interface, whose interface methods it implements.

        References
        ----------
            
        * Maximilian Nickel, Volker Tresp, and Hans-Peter Kriegel.
            
            `A Three-way Model for Collective Learning on Multi-relational Data.`
            
            <https://dl.acm.org/doi/10.5555/3104482.3104584>
            
            In Proceedings of the 28th International Conference on Machine Learning, 2011.

        Arguments
        ---------
        
        **embedding_dimensions** *(int)*
        : Dimensions of embeddings.
        : This argument is only used for the matrix.
        
        **node_count** *(int)*
        : Number of nodes in the knowledge graph.
        
        **edge_count** *(int)*
        : Number of edges in the knowledge graph.
        
        **device** *(torch.device)*
        : Device on which the edge embeddings matrix is initialized.

        Attributes
        ----------
        
        **node_count** *(int)*
        : Number of nodes in the knowledge graph.
        
        **edge_count** *(int)*
        : Number of edges in the knowledge graph.
        
        **embedding_dimensions** *(int)*
        : Dimensions of embeddings.
        
        **edge_embeddings_matrix** *(torch.Tensor, dtype: torch.float, shape: [edge_count, embedding_dimensions, embedding_dimensions])*
        : The RESCAL projection matrix of each edge, stored as a tensor
        : of shape [edge_count, embedding_dimensions * embedding_dimensions]
        : and reshaped to [edge_count, embedding_dimensions, embedding_dimensions] when used.

        """
        super().__init__()
        
        self.node_count = node_count
        self.edge_count = edge_count
        self.embedding_dimensions = embedding_dimensions

        initializer = initializer or Initializer()
        self.edge_embeddings_matrix = initializer.initialize_embedding(self.edge_count,
                                                                       self.embedding_dimensions * self.embedding_dimensions,
                                                                       device = device,
                                                                       target = "decoder")


    def score(  self,
                *,
                head_embeddings: Tensor,
                tail_embeddings: Tensor,
                edge_indices: Tensor,
                **_
                ) -> Tensor:
        """
        Compute the score function for the triplets given as argument.
        
        See referenced paper for more details on the score: 
        https://dl.acm.org/citation.cfm?id=3104584

        Arguments
        ---------
        
        **head_embeddings** *(torch.Tensor, dtype: torch.float, shape: [batch_size, embedding_dimensions], keyword-only)*
        : The embeddings of the head nodes for the current batch.
        
        **tail_embeddings** *(torch.Tensor, dtype: torch.float, shape: [batch_size, embedding_dimensions], keyword-only)*
        : The embeddings of the tail nodes for the current batch.
        
        **edge_indices** *(torch.Tensor, dtype: torch.long, shape: [batch_size], keyword-only)*
        : The indices of the edges for the current batch.

        Returns
        -------
        
        **batch_score** *(torch.Tensor, dtype: torch.float, shape: [batch_size])* 
        : The score for each triplet given as a tensor by the decoder for the batch.
        
        Notes
        -----
        
        The batch can be the whole graph if it fits in memory.
        
        The head and tail embeddings are expected to be normalized between the
        encoder and the decoder step: this used to be done by this `score`
        method itself (row-wise L2 normalization), and is now gathered in the
        `Normalizer` module (see `kgate.normalizers`), selected through the
        configuration (`[model.normalizer]`) and applied by the Architect
        (see `Architect.scoring_function`).
        
        """
        # The edge matrices must not be detached (`.data`), otherwise they are never trained
        edge_embeddings = self.edge_embeddings_matrix[edge_indices].view(-1, self.embedding_dimensions, self.embedding_dimensions)
        head_edge_embeddings = matmul(head_embeddings.view(-1, 1, self.embedding_dimensions), edge_embeddings)
        
        return (head_edge_embeddings.view(-1, self.embedding_dimensions) * tail_embeddings).sum(dim = 1)


    def reconstruction_loss(self,
                            positive_scores: Tensor,
                            negative_scores: Tensor,
                            reduction: Literal["sum", "mean"] = "sum"
                            ) -> Tensor:
        """
        Squared reconstruction error of the RESCAL paper, ``1/2 sum_k ||X_k - A R_k A^T||_F^2``,
        estimated on a batch.

        The positive triplets are entries of the adjacency tensor equal to 1, and the negative
        triplets are (sampled) entries equal to 0, so that the error of each triplet is
        ``(score - 1)^2`` for positives and ``score^2`` for negatives.

        Selected in the configuration with `[model.loss] name = "Reconstruction"`. The L2
        regularization of the paper is given by the optimizer weight decay (see the class documentation).

        Arguments
        ---------

        **positive_scores** *(torch.Tensor, dtype: torch.float, shape: [batch_size * negative_triplet_count])*
        : Scores of the positive triplets, repeated by the Architect to match the negative scores.

        **negative_scores** *(torch.Tensor, dtype: torch.float, shape: [batch_size * negative_triplet_count])*
        : Scores of the negative triplets.

        **reduction** *(Literal["sum", "mean"], default to "sum")*
        : `sum` gives the paper's loss on the batch, `mean` divides it by the number of scored entries.

        Returns
        -------

        **loss** *(torch.Tensor, dtype: torch.float, shape: [])*
        : The reconstruction error of the batch.

        """
        squared_errors = torch.cat(((positive_scores - 1) ** 2, negative_scores ** 2))

        match reduction:
            case "sum":
                return 0.5 * squared_errors.sum()
            case "mean":
                return 0.5 * squared_errors.mean()
            case _:
                raise ValueError(f"The reduction must be either \"sum\" or \"mean\", but got \"{reduction}\"")
    
    
    def normalize_parameters(self,
                            node_embeddings: nn.ParameterList,
                            edge_embeddings: nn.Parameter
                            ) -> tuple[nn.ParameterList, nn.Parameter]:
        """
        Normalize parameters for the RESCAL model.
        
        According to the original paper, the node embeddings should be normalized.
        
        Arguments
        ---------
        
        **node_embeddings** *(torch.nn.ParameterList, dtype: torch.float)*
         : The node embedding as a ParameterList containing one Parameter per node type,
         : each of shape [node_count for the node type, embedding_dimensions],
         : or only one if there is no node type.
        
        **edge_embeddings** *(torch.nn.Parameter, dtype: torch.float)*
         : The edge embedding.
            : Note: not used by the RESCAL normalization; returned unchanged.
        
        Returns
        -------
        
        **node_embeddings** *(torch.nn.ParameterList, dtype: torch.float)*
         : The normalized node embedding object (row-wise L2 normalization in place).
        
        **edge_embeddings** *(torch.nn.Parameter, dtype: torch.float)*
         : The unchanged edge embedding object.
        
        """
        for embedding in node_embeddings:
            embedding.data = normalize(embedding.data, p = 2, dim = 1)
            
        return node_embeddings, edge_embeddings


    def get_embeddings(self) -> dict[str, Tensor]:
        """
        Return the decoder-specific embeddings of the current model,
        i.e. the RESCAL edge projection matrices.

        Returns
        -------
        
        **embeddings** *(Dict[str, Tensor])*
        : Dictionary with a single key "edge_embeddings_matrix",
        : value: tensor of shape [edge_count, embedding_dimensions, embedding_dimensions].
        
        """
        return {"edge_embeddings_matrix": self.edge_embeddings_matrix.data.view(-1, self.embedding_dimensions, self.embedding_dimensions)}
    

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
        
        **edge_embeddings_inferred** *(torch.Tensor, dtype: torch.float, shape: [batch_size, embedding_dimensions, embedding_dimensions])*
         : Edge projection matrices.
        
        **candidates** *(torch.Tensor)*
         : Candidate embeddings: shape [batch_size, node_count, embedding_dimensions]
         : when inferring nodes, [batch_size, edge_count, embedding_dimensions, embedding_dimensions]
         : when inferring edges.

        """
        batch_size = head_indices.shape[0]

        # Get head, tail and edge embeddings
        head_embeddings = node_embeddings[head_indices]
        tail_embeddings = node_embeddings[tail_indices]
        edge_embeddings_inferred = self.edge_embeddings_matrix.data[edge_indices].view(-1, self.embedding_dimensions, self.embedding_dimensions)

        if node_inference:
            # Prepare candidates for every node
            candidates = node_embeddings.unsqueeze(0).expand(batch_size, -1, -1)
        else:
            # Prepare candidates for every edge
            candidates = self.edge_embeddings_matrix.data.unsqueeze(0).expand(batch_size, -1, -1, -1)

        return head_embeddings, tail_embeddings, edge_embeddings_inferred, candidates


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

        Arguments
        ---------
        
        **head_embeddings** *(torch.Tensor, dtype: torch.float, shape: [batch_size, embedding_dimensions], keyword-only)*
        : Embeddings of the head nodes in the knowledge graph.
        
        **tail_embeddings** *(torch.Tensor, dtype: torch.float, shape: [batch_size, embedding_dimensions], keyword-only)*
        : Embeddings of the tail nodes in the knowledge graph.
        
        **edge_embeddings** *(torch.Tensor, dtype: torch.float, shape: [batch_size, embedding_dimensions], keyword-only)*
        : Embeddings of the edges in the knowledge graph.

        Raises
        ------
        
        **AssertionError #1**
        : When inferring heads, the tensor `tail_embeddings` must have 2 dimensions 
        and edge_embeddings must have 3 dimensions.
        
        **AssertionError #2**
        : When inferring tails, the tensor `head_embeddings` must have 2 dimensions 
        and edge_embeddings must have 3 dimensions.
        
        **AssertionError #3**
        : When inferring edges, the tensors `head_embeddings` and `tail_embeddings` must have 2 dimensions.
        
        **ValueError**
        : Raised if none of the embeddings have a shape adapted to be inferred.

        Returns
        -------
        **score** *(torch.Tensor, dtype: torch.float, shape: [batch_size, candidate_count])*
        : Tensor of score values.
        : First dimension: incomplete triplets tested
        : Second dimension: candidate indices
        : For example, if the function is called to infer the score of tails:
        : First dimension: (head_indices, edge_indices)
        : Second dimension: tail_indices
        
        Notes
        -----
        The tensor of edges have one more dimension because of the projection matrix used.
        
        """        
        batch_size = head_embeddings.shape[0]

        if len(head_embeddings.shape) == 3:
            assert (len(tail_embeddings.shape) == 2) and (len(edge_embeddings.shape) == 3), \
                "When inferring heads, the tensors `tail_embeddings` must have 2 dimensions and `edge_embeddings` must have 3 dimensions."

            tail_edge_embeddings = matmul(edge_embeddings, tail_embeddings.view(batch_size, self.embedding_dimensions, 1)).view(batch_size, self.embedding_dimensions)

            # Matrix product against the candidates (see `scoring_utils.candidate_dot`)
            return candidate_dot(tail_edge_embeddings, head_embeddings)
        
        elif len(tail_embeddings.shape) == 3:
            assert (len(head_embeddings.shape) == 2) and (len(edge_embeddings.shape) == 3), \
                "When inferring tails, the tensors `head_embeddings` must have 2 dimensions and `edge_embeddings` must have 3 dimensions."
            
            head_edge_embeddings = matmul(head_embeddings.view(batch_size, 1, self.embedding_dimensions), edge_embeddings).view(batch_size, self.embedding_dimensions)

            return candidate_dot(head_edge_embeddings, tail_embeddings)
        
        elif len(edge_embeddings.shape) == 4:
            assert (len(head_embeddings.shape) == 2) and (len(tail_embeddings.shape) == 2), \
                "When inferring edges, the tensors `head_embeddings` and `tail_embeddings` must have 2 dimensions."

            head_embeddings = head_embeddings.view(batch_size, 1, 1, self.embedding_dimensions)
            tail_embeddings = tail_embeddings.view(batch_size, 1, self.embedding_dimensions)
            head_edge_embeddings = matmul(head_embeddings, edge_embeddings).view(batch_size, self.edge_count, self.embedding_dimensions)
        
            return (head_edge_embeddings * tail_embeddings).sum(dim = 2)
        
        else:
            raise ValueError("None of the embeddings have a shape adapted to be inferred. Shapes must be: 3 for `head_embeddings` and `tail_embeddings`, and 4 for `edge_embeddings`.")
    
    
    
class DistMult(BilinearDecoder):
    def __init__(self,
                node_count: int,
                edge_count: int,
                embedding_dimensions: int):
        """
        Implementation of DisMult model detailed in the paper referenced below.

        This class inherits from the BilinearDecoder interface, whose interface methods it implements.

        References
        ----------
        
        * Bishan Yang, Wen-tau Yih, Xiaodong He, Jianfeng Gao, and Li Deng.
            
            `Embedding Entities and Relations for Learning and Inference in Knowledge Bases.`
            
            <https://arxiv.org/abs/1412.6575>
            
            arXiv: 1412.6575 [cs], December 2014.

        Arguments
        ---------
        
        **node_count** *(int)*
        : Number of nodes in the knowledge graph.
        
        **edge_count** *(int)*
        : Number of edges in the knowledge graph.
        
        **embedding_dimensions** *(int)*
        : Dimensions of embeddings.

        Attributes
        ----------
        
        **embedding_dimensions** *(int)*
        : Dimensions of embeddings.
        
        **node_count** *(int)*
        : Number of nodes in the knowledge graph.
        
        **edge_count** *(int)*
        : Number of edges in the knowledge graph.

        """
        super().__init__()

        self.embedding_dimensions = embedding_dimensions
        self.node_count = node_count
        self.edge_count = edge_count
        self.embedding_dimensions = embedding_dimensions
    
    
    def score(  self,
                *,
                head_embeddings: Tensor,
                tail_embeddings: Tensor,
                edge_embeddings: Tensor,
                **_
                ) -> Tensor:
        """
        Compute the score function for the triplets given as argument.
        
        See referenced paper for more details on the score: 
        <https://arxiv.org/abs/1412.6575>

        Arguments
        ---------
        
        **head_embeddings** *(torch.Tensor, dtype: torch.float, shape: [batch_size, embedding_dimensions], keyword-only)*
        : Embeddings of the head nodes in the knowledge graph.
        
        **tail_embeddings** *(torch.Tensor, dtype: torch.float, shape: [batch_size, embedding_dimensions], keyword-only)*
        : Embeddings of the tail nodes in the knowledge graph.
        
        **edge_embeddings** *(torch.Tensor, dtype: torch.float, shape: [batch_size, embedding_dimensions], keyword-only)*
        : Embeddings of the edges in the knowledge graph.

        Returns
        -------
        **batch_score** *(torch.Tensor, dtype: torch.float, shape: [batch_size])*
        : The score for each triplet given as a tensor by the decoder for the batch.
        
        Notes
        -----
        
        The batch can be the whole graph if it fits in memory.
        
        The head and tail embeddings are expected to be normalized between the
        encoder and the decoder step: this used to be done by this `score`
        method itself (row-wise L2 normalization), and is now gathered in the
        `Normalizer` module (see `kgate.normalizers`), selected through the
        configuration (`[model.normalizer]`) and applied by the Architect
        (see `Architect.scoring_function`).
        
        """
        return (head_embeddings * edge_embeddings * tail_embeddings).sum(dim = 1)
    
    
    def normalize_parameters(self,
                            node_embeddings: nn.ParameterList,
                            edge_embeddings: nn.Parameter
                            ) -> tuple[nn.ParameterList, nn.Parameter]:
        """
        Normalize parameters for the DistMult model.
        
        According to the original paper, the node embeddings should be normalized.
        
        Arguments
        ---------
        
        **node_embeddings** *(torch.nn.ParameterList, dtype: torch.float)*
        : The node embedding as a ParameterList containing one Parameter per node type,
        : each of shape [node_count for the node type, embedding_dimensions],
        : or only one if there is no node type.
        
        **edge_embeddings** *(torch.nn.Parameter, dtype: torch.float)*
        : The edge embedding.
        : Note: not used by the DistMult normalization; returned unchanged.
        
        Returns
        -------
        
        **node_embeddings** *(torch.nn.ParameterList, dtype: torch.float)*
        : The normalized node embedding object (row-wise L2 normalization in place).
        
        **edge_embeddings** *(torch.nn.Parameter, dtype: torch.float)*
        : The unchanged edge embedding object.
        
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
        
        **node_inference** *(bool, default to True, keyword-only)*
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
            candidates = edge_embeddings
        
        candidates = candidates.unsqueeze(0).expand(batch_size, -1, -1)
        
        return head_embeddings, tail_embeddings, edge_embeddings_inferred, candidates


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

        Arguments
        ---------
        
        **head_embeddings** *(torch.Tensor, dtype: torch.float, shape: [batch_size, embedding_dimensions], keyword-only)*
        : Embeddings of the head nodes in the knowledge graph.
        
        **tail_embeddings** *(torch.Tensor, dtype: torch.float, shape: [batch_size, embedding_dimensions], keyword-only)*
        : Embeddings of the tail nodes in the knowledge graph.
        
        **edge_embeddings** *(torch.Tensor, dtype: torch.float, shape: [batch_size, embedding_dimensions], keyword-only)*
        : Embeddings of the edges in the knowledge graph.
        
        Raises
        ------
        
        **AssertionError #1**
        : When inferring heads, the tensors tail_embeddings and edge_embeddings must have 2 dimensions.
        
        **AssertionError #2**
        : When inferring tails, the tensors head_embeddings and edge_embeddings must have 2 dimensions.
        
        **AssertionError #3**
        : When inferring edges, the tensors head_embeddings and tail_embeddings must have 2 dimensions.
        
        **ValueError**
        : If none of the embeddings have a shape adapted to be inferred.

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

        # Determine inference target and candidate count
        if len(head_embeddings.shape) == 3:
            inference_target = "heads"
            candidate_count = head_embeddings.shape[1]
        elif len(tail_embeddings.shape) == 3:
            inference_target = "tails"
            candidate_count = tail_embeddings.shape[1]
        elif len(edge_embeddings.shape) == 3:
            inference_target = "edges"
            candidate_count = edge_embeddings.shape[1]
        else:
            raise ValueError("None of the embeddings have a shape adapted to be inferred. Shapes must be of 3 for `head_embeddings`, `tail_embeddings` and `edge_embeddings`.")

        # DistMult is a dot product between the candidate and the element-wise product
        # of the two known parts of the triplet: score it with a matrix product (see
        # `scoring_utils.candidate_dot`) instead of materializing the
        # [batch_size, candidate_count, embedding_dimensions] product.
        if inference_target == "heads":
            assert (len(tail_embeddings.shape) == 2) and (len(edge_embeddings.shape) == 2), \
                "When inferring heads, the tensors `tail_embeddings` and `edge_embeddings` must have 2 dimensions."
            query = edge_embeddings * tail_embeddings
            candidates = head_embeddings
        elif inference_target == "tails":
            assert (len(head_embeddings.shape) == 2) and (len(edge_embeddings.shape) == 2), \
                "When inferring tails, the tensors `head_embeddings` and `edge_embeddings` must have 2 dimensions."
            query = head_embeddings * edge_embeddings
            candidates = tail_embeddings
        else:  # edges
            assert (len(head_embeddings.shape) == 2) and (len(tail_embeddings.shape) == 2), \
                "When inferring edges, the tensors `head_embeddings` and `tail_embeddings` must have 2 dimensions."
            query = head_embeddings * tail_embeddings
            candidates = edge_embeddings

        # Matrix product: only the [batch_size, candidate_count] output is allocated.
        return candidate_dot(query, candidates)



class ComplEx(BilinearDecoder):
    def __init__(self,
                embedding_dimensions: int):
        """
        Implementation of ComplEx model detailed in the paper referenced below.

        This class inherits from the BilinearDecoder interface, whose interface methods it implements.

        References
        ----------

        * Théo Trouillon, Johannes Welbl, Sebastian Riedel, Éric Gaussier, and Guillaume Bouchaud.

            `Complex Embeddings for Simple Link Prediction.`

            <https://arxiv.org/abs/1609.03160>

            In Proceedings of the 33rd International Conference on Machine Learning, 2016.

        Arguments
        ---------

        **embedding_dimensions** *(int)*
        : Dimensions of embeddings (real and imaginary parts combined;
        : each part has embedding_dimensions // embedding_spaces dimensions).

        Attributes
        ----------

        **embedding_dimensions** *(int)*
        : Dimensions of embeddings (real and imaginary parts combined).

        **embedding_spaces** *(int)*
        : Number of embedding spaces (the real and the imaginary one); always 2 for ComplEx.

        """
        super().__init__()

        self.embedding_dimensions = embedding_dimensions
        self.embedding_spaces = 2


    def score(  self,
                *,
                head_embeddings: Tensor,
                tail_embeddings: Tensor,
                edge_embeddings: Tensor,
                **_
                ) -> Tensor:
        """
        Compute the score function for the triplets given as argument.
        
        See referenced paper for more details on the score: 
        <https://arxiv.org/abs/1609.03160>

        Arguments
        ---------
        
        **head_embeddings** *(torch.Tensor, dtype: torch.float, shape: [batch_size, embedding_dimensions], keyword-only)*
        : The embeddings of the head nodes for the current batch.
        
        **tail_embeddings** *(torch.Tensor, dtype: torch.float, shape: [batch_size, embedding_dimensions], keyword-only)*
        : The embeddings of the tail nodes for the current batch.
        
        **edge_embeddings** *(torch.Tensor, dtype: torch.float, shape: [batch_size, embedding_dimensions], keyword-only)*
        : The embeddings of the edges for the current batch.

        Returns
        -------
        
        **batch_score** *(torch.Tensor, dtype: torch.float, shape: [batch_size])*
        : The score for each triplet given as a tensor by the decoder for the batch.
        
        Notes
        -----
        
        The batch can be the whole graph if it fits in memory.
        
        """
        real_head_embedddings, imaginary_head_embeddings = tensor_split(head_embeddings, 2, dim = 1)
        real_tail_embedddings, imaginary_tail_embeddings = tensor_split(tail_embeddings, 2, dim = 1)
        real_edge_embedddings, imaginary_edge_embeddings = tensor_split(edge_embeddings, 2, dim = 1)
        
        score = (
                real_head_embedddings
                * (real_edge_embedddings * real_tail_embedddings + imaginary_edge_embeddings * imaginary_tail_embeddings)
                +
                imaginary_head_embeddings
                * (real_edge_embedddings * imaginary_tail_embeddings - imaginary_edge_embeddings * real_tail_embedddings)
                ).sum(dim = 1)
        
        return score
    
    
    def inference_prepare_candidates(self,
                                    *,
                                    node_embeddings: Tensor,
                                    edge_embeddings: nn.Parameter,
                                    head_indices: Tensor,
                                    tail_indices: Tensor,
                                    edge_indices: Tensor,
                                    node_inference: bool = True
                                    ) -> tuple[
                                        tuple[Tensor, Tensor],
                                        tuple[Tensor, Tensor],
                                        tuple[Tensor, Tensor],
                                        tuple[Tensor, Tensor]]:
        """
        Link prediction evaluation helper function. Get node embeddings 
        and edge embeddings. The output will be fed to the 
        `inference_score` method.

        Arguments
        ---------
        
        **node_embeddings** *(torch.Tensor, dtype: torch.float, shape: [node_count, embedding_dimensions], keyword-only)*
        : Embeddings of all nodes, real and imaginary parts concatenated.
        
        **edge_embeddings** *(torch.nn.Parameter, dtype: torch.float, shape: [edge_count, embedding_dimensions], keyword-only)*
        : Embeddings of all edges, real and imaginary parts concatenated.
        
        **head_indices** *(torch.Tensor, dtype: torch.long, shape: [batch_size], keyword-only)*
        : The indices of the head nodes (from KG).
        
        **tail_indices** *(torch.Tensor, dtype: torch.long, shape: [batch_size], keyword-only)*
        : The indices of the tail nodes (from KG).
        
        **edge_indices** *(torch.Tensor, dtype: torch.long, shape: [batch_size], keyword-only)*
        : The indices of the edges (from KG).
        
        **node_inference** *(bool, default to True, keyword-only)*
        : If True, prepare candidate nodes; otherwise, prepare candidate edges.

        Returns
        -------
        
        **(real_head_embeddings, imaginary_head_embeddings)** *(tuple[Tensor, Tensor])*
        : Head node embeddings, both the real and the imaginary ones.
        
        **(real_tail_embeddings, imaginary_tail_embeddings)** *(tuple[Tensor, Tensor])*
        : Tail node embeddings, both the real and the imaginary ones.
        
        **(real_edge_embeddings, imaginary_edge_embeddings)** *(tuple[Tensor, Tensor])*
        : Edge embeddings, both the real and the imaginary ones.
        
        **(real_candidates, imaginary_candidates)** *(tuple[Tensor, Tensor])*
        : Candidate embeddings for nodes or edges, both the real and the imaginary ones.

        """
        batch_size = head_indices.shape[0]

        real_head_embeddings, imaginary_head_embeddings = tensor_split(node_embeddings[head_indices], 2, dim = 1)
        real_tail_embeddings, imaginary_tail_embeddings = tensor_split(node_embeddings[tail_indices], 2, dim = 1)
        real_edge_embeddings, imaginary_edge_embeddings = tensor_split(edge_embeddings[edge_indices], 2, dim = 1)

        if node_inference:
            real_candidates, imaginary_candidates = tensor_split(node_embeddings, 2, dim = 1)
        else:
            real_candidates, imaginary_candidates = tensor_split(edge_embeddings, 2, dim = 1)
        
        real_candidates = real_candidates.unsqueeze(0).expand(batch_size, -1, -1)
        imaginary_candidates = imaginary_candidates.unsqueeze(0).expand(batch_size, -1, -1)

        return  (real_head_embeddings, imaginary_head_embeddings), \
                (real_tail_embeddings, imaginary_tail_embeddings), \
                (real_edge_embeddings, imaginary_edge_embeddings), \
                (real_candidates, imaginary_candidates)
    
    
    def inference_score(self,
                        *,
                        head_embeddings: tuple[Tensor, Tensor],
                        tail_embeddings: tuple[Tensor, Tensor],
                        edge_embeddings: tuple[Tensor, Tensor]
                        ) -> Tensor:
        """
        Link prediction evaluation helper function. Compute the scores 
        of (head, candidate, edge) or (candidate, tail, edge) for any candidate.
        
        The arguments should match the ones of the output of `inference_prepare_candidates`.

        Arguments
        ---------
        
        **head_embeddings** *(tuple[torch.Tensor, torch.Tensor], dtype: torch.float, shape: [batch_size, embedding_dimensions], keyword-only)*
        : Embeddings of the head nodes in the knowledge graph. 
        : The first tensor corresponds to the real embeddings, the second one to the imaginary embeddings
        
        **tail_embeddings** *(tuple[torch.Tensor, torch.Tensor], dtype: torch.float, shape: [batch_size, embedding_dimensions], keyword-only)*
        : Embeddings of the tail nodes in the knowledge graph. 
        : The first tensor corresponds to the real embeddings, the second one to the imaginary embeddings
        
        **edge_embeddings** *(tuple[torch.Tensor, torch.Tensor], dtype: torch.float, shape: [batch_size, embedding_dimensions], keyword-only)*
        : Embeddings of the edges in the knowledge graph.
        : The first tensor corresponds to the real embeddings, the second one to the imaginary embeddings

        Raises
        ------
        **ValueError**
        : If none of the embeddings have a shape adapted to be inferred. Shapes must be of 3 for `head_embeddings`, `tail_embeddings` and `edge_embeddings`.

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
