from typing import Literal, Tuple, TYPE_CHECKING

from tqdm import tqdm

from torch import nn, Tensor
import torch
from torch.utils.data import DataLoader, Dataset

from .encoders import GNN
from .decoders import TranslationalDecoder, BilinearDecoder, ConvolutionalDecoder
from .knowledgegraph import KnowledgeGraph
from .utils import KnownTripletIndex

if TYPE_CHECKING:
    from .normalizers import Normalizer


Decoder = TranslationalDecoder | BilinearDecoder | ConvolutionalDecoder


class Inference_KG(Dataset):
    def __init__(self,
                first_tensor_index: Tensor,
                second_tensor_index: Tensor):
        """
        Subset of a KG used for inference.

        This class is a subclass of the PyTorch
        [`utils.data.Dataset`](https://docs.pytorch.org/tutorials/beginner/basics/data_tutorial.html)

        Arguments
        ---------

        **first_tensor_index** *(torch.Tensor)*
        : The first tensor with indices of the edges or nodes (from the knowledge graph).

        **second_tensor_index** *(torch.Tensor)*
        : The second tensor with indices of the edges or nodes (from the knowledge graph).

        Attributes
        ----------

        **first_tensor_index** *(torch.Tensor)*
        : The first tensor with indices of the edges or nodes (from the knowledge graph).

        **second_tensor_index** *(torch.Tensor)*
        : The second tensor with indices of the edges or nodes (from the knowledge graph).

        Raises
        ------

        **AssertionError**
        : Both index tensors must be of the same size.

        Notes
        -----

        Either both tensors are nodes, or they are node and edge.

        The `__getitem__` method allows to call an `Inference_KG` object with an index, giving back a tuple containing the corresponding values of both tensors.

        """
        assert first_tensor_index.size() == second_tensor_index.size(), "Both index tensors must be of the same size for inference."
        self.first_tensor_index = first_tensor_index
        self.second_tensor_index = second_tensor_index


    def __len__(self):
        return self.first_tensor_index.size(0)


    def __getitem__(self, index: int):
        return (self.first_tensor_index[index], self.second_tensor_index[index])



def flatten_node_embeddings(knowledge_graph: KnowledgeGraph,
                            node_embeddings: nn.ParameterList,
                            device: torch.device) -> Tensor:
    """
    Gather the per-node-type embedding tables into a single table indexed by global node index.

    Arguments
    ---------

    **knowledge_graph** *(KnowledgeGraph)*
    : The knowledge graph, giving the node type and local index of each node.

    **node_embeddings** *(nn.ParameterList)*
    : The node embeddings of each node type (position: node type index).

    **device** *(torch.device)*
    : The device of the returned tensor.

    Returns
    -------

    **node_embeddings** *(torch.Tensor, dtype: torch.float, shape: [node_count, embedding_dimensions])*
    """
    if len(node_embeddings) == 1:
        return node_embeddings[0].data.to(device)

    node_types = getattr(knowledge_graph, "node_types", None)
    global_to_local = getattr(knowledge_graph, "global_to_local_indices", None)
    if node_types is None or global_to_local is None:
        # No mapping available: assume the node types are stored in global order.
        return torch.cat([embeddings.data for embeddings in node_embeddings], dim = 0).to(device)

    node_types = node_types.to(device)
    global_to_local = global_to_local.to(device)
    flat = torch.zeros((knowledge_graph.node_count, node_embeddings[0].size(1)), device = device, dtype = torch.float)
    for node_type_index, embeddings in enumerate(node_embeddings):
        mask = node_types == node_type_index
        flat[mask] = embeddings.data.to(device = device, dtype = torch.float)[global_to_local[mask]]

    return flat



def generate_inference_embeddings(knowledge_graph: KnowledgeGraph,
                                  encoder: GNN | None,
                                  node_embeddings: nn.ParameterList,
                                  edge_embeddings: nn.Parameter,
                                  device: torch.device,
                                  *,
                                  normalizer: "Normalizer | None" = None,
                                  mixed_precision: bool = False) -> Tuple[Tensor, Tensor]:
    """
    Compute the node and edge embeddings fed to the decoder at inference time.

    With an encoder, the encoder runs once on the full graph: at inference time, every known
    triplet may be used for message passing. The normalizer applied between the encoder and
    the decoder during training is applied as well (without encoder, the embeddings were
    normalized in place during training).

    Arguments
    ---------

    **knowledge_graph** *(KnowledgeGraph)*
    : The knowledge graph structure.

    **encoder** *(GNN or None)*
    : The GNN encoder generating the embeddings, if any.

    **node_embeddings** *(nn.ParameterList)*
    : The node embeddings of each node type.

    **edge_embeddings** *(nn.Parameter)*
    : The edge embeddings.

    **device** *(torch.device)*
    : The device of the returned tensors.

    **normalizer** *(Normalizer, optional, keyword-only)*
    : The normalizer applied between the encoder and the decoder during training.
    : Only used with an encoder.

    **mixed_precision** *(bool, default to False, keyword-only)*
    : Run the encoder under bfloat16 autocast (CUDA only).

    Returns
    -------

    **node_embeddings** *(torch.Tensor, dtype: torch.float, shape: [node_count, node_embedding_dimensions])*
    : The node embeddings, indexed by global node index.

    **edge_embeddings** *(torch.Tensor, dtype: torch.float, shape: [edge_count, edge_embedding_dimensions])*
    : The edge embeddings.

    """
    edge_embeddings_out = edge_embeddings.data.to(device)

    if encoder is None:
        return flatten_node_embeddings(knowledge_graph, node_embeddings, device), edge_embeddings_out

    node_embeddings_out = knowledge_graph.encode_all_nodes(encoder,
                                                           mask = None,
                                                           mixed_precision = mixed_precision,
                                                           device = device)
    if normalizer is not None:
        if normalizer.nodes:
            node_embeddings_out = normalizer.training_normalization(node_embeddings_out)
        if normalizer.edges:
            edge_embeddings_out = normalizer.training_normalization(edge_embeddings_out)

    return node_embeddings_out, edge_embeddings_out



class _Inference:
    """
    Common pipeline of `NodeInference` and `EdgeInference`. Subclasses implement `_score_batch`.
    """
    def __init__(self, knowledge_graph: KnowledgeGraph):
        self.knowledge_graph = knowledge_graph


    def _score_batch(self,
                     decoder: Decoder,
                     first_index: Tensor,
                     second_index: Tensor,
                     node_embeddings: Tensor,
                     edge_embeddings: Tensor,
                     known_triplets: KnownTripletIndex,
                     sphere_embeddings: bool) -> Tensor:
        raise NotImplementedError


    def _run(self,
             first_indices: Tensor,
             second_indices: Tensor,
             *,
             candidate_count: int,
             top_k: int,
             batch_size: int,
             encoder: GNN | None,
             decoder: Decoder,
             node_embeddings: nn.ParameterList,
             edge_embeddings: nn.Parameter,
             sphere_embeddings: bool,
             normalizer: "Normalizer | None",
             mixed_precision: bool,
             verbose: bool) -> Tuple[Tensor, Tensor]:

        assert 0 < top_k <= candidate_count, f"top_k must be between 1 and the number of candidates ({candidate_count})."
        if sphere_embeddings:
            assert hasattr(decoder, "node_radii"), "sphere_embeddings requires a decoder with sphere embeddings (TransR or RotatE)."

        first_indices = torch.as_tensor(first_indices, dtype = torch.long)
        second_indices = torch.as_tensor(second_indices, dtype = torch.long)

        device = edge_embeddings.device
        query_count = len(first_indices)

        modules = [module for module in (encoder, decoder) if isinstance(module, nn.Module)]
        training_states = [module.training for module in modules]
        for module in modules:
            module.eval()

        try:
            with torch.no_grad():
                flat_node_embeddings, flat_edge_embeddings = generate_inference_embeddings(self.knowledge_graph,
                                                                                           encoder,
                                                                                           node_embeddings,
                                                                                           edge_embeddings,
                                                                                           device,
                                                                                           normalizer = normalizer,
                                                                                           mixed_precision = mixed_precision)

                # Projection decoders (TransH, TransR, TransD) cache the projection of every node:
                # the node embeddings may differ from the ones cached (e.g. encoder output).
                if hasattr(decoder, "evaluated_projections"):
                    decoder.evaluated_projections = False

                # Index of the known triplets used to filter the scores, built once for all batches
                known_triplets = KnownTripletIndex(self.knowledge_graph.graphindices, device = device)

                predictions = torch.empty((query_count, top_k), dtype = torch.long, device = device)
                scores = torch.empty((query_count, top_k), dtype = torch.float, device = device)

                dataloader = DataLoader(Inference_KG(first_indices, second_indices), batch_size = batch_size)

                for i, (first_batch, second_batch) in tqdm(enumerate(dataloader),
                                                           total = len(dataloader),
                                                           unit = "batch",
                                                           disable = (not verbose),
                                                           desc = "Inference"):
                    first_batch, second_batch = first_batch.to(device), second_batch.to(device)

                    batch_scores = self._score_batch(decoder,
                                                     first_batch,
                                                     second_batch,
                                                     flat_node_embeddings,
                                                     flat_edge_embeddings,
                                                     known_triplets,
                                                     sphere_embeddings).float()

                    batch_top_scores, batch_top_indices = batch_scores.topk(top_k, dim = 1)

                    start = i * batch_size
                    predictions[start: start + len(first_batch)] = batch_top_indices
                    scores[start: start + len(first_batch)] = batch_top_scores
        finally:
            for module, training in zip(modules, training_states):
                module.train(training)

        return predictions.cpu(), scores.cpu()



def _sphere_scores(decoder: Decoder,
                   distances: Tensor,
                   head_radius: Tensor,
                   tail_radius: Tensor) -> Tensor:
    """
    SpherE (Li et al. 2024) score of every candidate: `-max(d - r_head - r_tail, -alpha*r_head - beta*r_tail)`,
    with `d` the distance, i.e. the negated decoder score. Same formula as the decoders' `sphere_score`,
    broadcast over the candidates.
    """
    return -torch.maximum(distances - head_radius - tail_radius,
                          -decoder.alpha * head_radius - decoder.beta * tail_radius)



class EdgeInference(_Inference):
    def __init__(self, knowledge_graph: KnowledgeGraph):
        """
        Use trained embedding model to infer missing edges in triplets.

        Arguments
        ---------

        **knowledge_graph** *(KnowledgeGraph)*
        : Knowledge graph on which the inference will be done.

        Attributes
        ----------

        **knowledge_graph** *(KnowledgeGraph)*
        : Knowledge graph on which the inference will be done.

        """
        super().__init__(knowledge_graph)


    def _score_batch(self, decoder, head_indices, tail_indices, node_embeddings, edge_embeddings, known_triplets, sphere_embeddings):
        # The edge indices are unused when the candidates are the edges: placeholders of the batch size.
        head_embeddings, tail_embeddings, _, candidates = decoder.inference_prepare_candidates(head_indices = head_indices,
                                                                                               tail_indices = tail_indices,
                                                                                               edge_indices = torch.zeros_like(head_indices),
                                                                                               node_embeddings = node_embeddings,
                                                                                               edge_embeddings = edge_embeddings,
                                                                                               node_inference = False)
        scores = decoder.inference_score(head_embeddings = head_embeddings,
                                         tail_embeddings = tail_embeddings,
                                         edge_embeddings = candidates)

        if sphere_embeddings:
            # Known (true) edges are kept: set retrieval keeps them in the predicted set.
            head_radius = decoder.node_radii[head_indices, 0].unsqueeze(1)
            tail_radius = decoder.node_radii[tail_indices, 0].unsqueeze(1)
            return _sphere_scores(decoder, -scores, head_radius, tail_radius)

        return known_triplets.filter_(scores.clone(),
                                      missing = "edge",
                                      first_index = head_indices,
                                      second_index = tail_indices,
                                      true_index = None)


    def evaluate(self,
                head_indices: Tensor,
                tail_indices: Tensor,
                *,
                top_k: int,
                batch_size: int,
                encoder: GNN | None,
                decoder: Decoder,
                node_embeddings: nn.ParameterList,
                edge_embeddings: nn.Parameter,
                sphere_embeddings: bool = False,
                normalizer: "Normalizer | None" = None,
                mixed_precision: bool = False,
                verbose: bool = True,
                **_) -> Tuple[Tensor, Tensor]:
        """
        Use a trained embedding model to infer the missing edges of triplets:
        for each given (head, tail) pair, rank all edges and return the top_k
        best ones.

        Arguments
        ---------

        **head_indices** *(torch.Tensor)*
        : The indices of the head nodes (from the knowledge graph).

        **tail_indices** *(torch.Tensor)*
        : The indices of the tail nodes (from the knowledge graph).

        **top_k** *(int, keyword-only)*
        : Indicate the number of top predictions to return.

        **batch_size** *(int, keyword-only)*
        : Number of queries scored at once.

        **encoder** *(GNN or None, keyword-only)*
        : Encoder model to embed the nodes. If given, it runs once on the full graph.

        **decoder** *(BilinearDecoder or ConvolutionalDecoder or TranslationalDecoder, keyword-only)*
        : Decoder model scoring the candidates.

        **node_embeddings** *(nn.ParameterList, keyword-only)*
        : A list containing all embeddings for each node type.
        : position: node type index
        : values: tensors of shape (node_count, embedding_dimensions)

        **edge_embeddings** *(nn.Parameter, keyword-only)*
        : A tensor containing one embedding by edge type, of shape (edge_count, embedding_dimensions).

        **sphere_embeddings** *(bool, default to False, keyword-only)*
        : If `True`, the decoder uses sphere embeddings (SpherE, Li et al. 2024):
        : the score of each candidate edge is the overlap of the two node spheres,
        : `-max(d - r_head - r_tail, -alpha*r_head - beta*r_tail)`, the candidates
        : are ranked by that score, and known (true) candidates are not filtered
        : out (set retrieval keeps them in the predicted set).
        : The decoder must be TransR or RotatE (with `sphere_embeddings` enabled).

        **normalizer** *(Normalizer, optional, keyword-only)*
        : The normalizer applied between the encoder and the decoder during training.
        : Only used with an encoder.

        **mixed_precision** *(bool, default to False, keyword-only)*
        : Run the encoder pass under bfloat16 autocast (CUDA only).

        **verbose** *(bool, default to True, keyword-only)*
        : Indicate whether a progress bar should be displayed during inference.

        Returns
        -------

        **predictions** *(torch.Tensor, shape: [len(head_indices), top_k], dtype: torch.long)*
        : The top_k predicted edges for each (head, tail) pair of the input,
        : ranked from best to worst score.

        **scores** *(torch.Tensor, shape: [len(head_indices), top_k], dtype: torch.float)*
        : The scores of the predicted edges, with known (true) edges filtered out (-Inf).
        : If `sphere_embeddings` is True, these are SpherE scores and the known
        : edges are not filtered out.

        """
        return self._run(head_indices,
                         tail_indices,
                         candidate_count = self.knowledge_graph.edge_count,
                         top_k = top_k,
                         batch_size = batch_size,
                         encoder = encoder,
                         decoder = decoder,
                         node_embeddings = node_embeddings,
                         edge_embeddings = edge_embeddings,
                         sphere_embeddings = sphere_embeddings,
                         normalizer = normalizer,
                         mixed_precision = mixed_precision,
                         verbose = verbose)



class NodeInference(_Inference):
    def __init__(self, knowledge_graph: KnowledgeGraph):
        """
        Use trained embedding model to infer missing nodes in triplets.

        Arguments
        ---------

        **knowledge_graph** *(KnowledgeGraph)*
        : Knowledge graph on which the inference will be done.

        Attributes
        ----------

        **knowledge_graph** *(KnowledgeGraph)*
        : Knowledge graph on which the inference will be done.

        """
        super().__init__(knowledge_graph)
        self.missing_triplet_part: Literal["head", "tail"] = "tail"


    def _score_batch(self, decoder, known_nodes, known_edges, node_embeddings, edge_embeddings, known_triplets, sphere_embeddings):
        missing_head = self.missing_triplet_part == "head"

        # The known node is given as both head and tail: only the known side is used,
        # and every decoder needs index tensors of the batch size.
        head_embeddings, tail_embeddings, edge_embeddings_inferred, candidates = decoder.inference_prepare_candidates(head_indices = known_nodes,
                                                                                                                      tail_indices = known_nodes,
                                                                                                                      edge_indices = known_edges,
                                                                                                                      node_embeddings = node_embeddings,
                                                                                                                      edge_embeddings = edge_embeddings,
                                                                                                                      node_inference = True)
        if missing_head:
            scores = decoder.inference_score(head_embeddings = candidates,
                                             tail_embeddings = tail_embeddings,
                                             edge_embeddings = edge_embeddings_inferred)
        else:
            scores = decoder.inference_score(head_embeddings = head_embeddings,
                                             tail_embeddings = candidates,
                                             edge_embeddings = edge_embeddings_inferred)

        if sphere_embeddings:
            # Known (true) nodes are kept: set retrieval keeps them in the predicted set.
            known_radius = decoder.node_radii[known_nodes, 0].unsqueeze(1)
            candidate_radius = decoder.node_radii[:, 0].unsqueeze(0)
            if missing_head:
                return _sphere_scores(decoder, -scores, candidate_radius, known_radius)
            return _sphere_scores(decoder, -scores, known_radius, candidate_radius)

        return known_triplets.filter_(scores.clone(),
                                      missing = self.missing_triplet_part,
                                      first_index = known_nodes,
                                      second_index = known_edges,
                                      true_index = None)


    def evaluate(self,
                node_indices: Tensor,
                edge_indices: Tensor,
                *,
                top_k: int,
                missing_triplet_part: Literal["head", "tail"],
                batch_size: int,
                encoder: GNN | None,
                decoder: Decoder,
                node_embeddings: nn.ParameterList,
                edge_embeddings: nn.Parameter,
                sphere_embeddings: bool = False,
                normalizer: "Normalizer | None" = None,
                mixed_precision: bool = False,
                verbose: bool = True,
                **_) -> Tuple[Tensor, Tensor]:
        """
        Use a trained embedding model to infer the missing node of triplets:
        for each given (node, edge) pair, rank all nodes and return the top_k
        best ones.

        Arguments
        ---------

        **node_indices** *(torch.Tensor)*
        : The indices of the known nodes (from the knowledge graph): the tails if
        : `missing_triplet_part` is "head", the heads if it is "tail".

        **edge_indices** *(torch.Tensor)*
        : The indices of edges (from the knowledge graph).

        **top_k** *(int, keyword-only)*
        : Indicate the number of top predictions to return.

        **missing_triplet_part** *(Literal["head", "tail"], keyword-only)*
        : String indicating if the missing nodes are the heads or the tails.

        **batch_size** *(int, keyword-only)*
        : Number of queries scored at once.

        **encoder** *(GNN or None, keyword-only)*
        : Encoder model to embed the nodes. If given, it runs once on the full graph.

        **decoder** *(BilinearDecoder or ConvolutionalDecoder or TranslationalDecoder, keyword-only)*
        : Decoder model scoring the candidates.

        **node_embeddings** *(nn.ParameterList, keyword-only)*
        : A list containing all embeddings for each node type.
        : position: node type index
        : values: tensors of shape (node_count, embedding_dimensions)

        **edge_embeddings** *(nn.Parameter, keyword-only)*
        : A tensor containing one embedding by edge type,
        : of shape (edge_count, embedding_dimensions).

        **sphere_embeddings** *(bool, default to False, keyword-only)*
        : If `True`, the decoder uses sphere embeddings (SpherE, Li et al. 2024):
        : the score of each candidate node is the overlap of the sphere of the
        : known node and the sphere of the candidate,
        : `-max(d - r_head - r_tail, -alpha*r_head - beta*r_tail)`, the
        : candidates are ranked by that score, and known (true) candidates are not
        : filtered out (set retrieval keeps them in the predicted set).
        : The decoder must be TransR or RotatE (with `sphere_embeddings` enabled).

        **normalizer** *(Normalizer, optional, keyword-only)*
        : The normalizer applied between the encoder and the decoder during training.
        : Only used with an encoder.

        **mixed_precision** *(bool, default to False, keyword-only)*
        : Run the encoder pass under bfloat16 autocast (CUDA only).

        **verbose** *(bool, default to True, keyword-only)*
        : Indicate whether a progress bar should be displayed during inference.

        Returns
        -------

        **predictions** *(torch.Tensor, shape: [len(node_indices), top_k], dtype: torch.long)*
        : The top_k predicted nodes for each (node, edge) pair of the input,
        : ranked from best to worst score.

        **scores** *(torch.Tensor, shape: [len(node_indices), top_k], dtype: torch.float)*
        : The scores of the predicted nodes, with known (true) nodes filtered out (-Inf).
        : If `sphere_embeddings` is True, these are SpherE scores and the known
        : nodes are not filtered out.

        """
        assert missing_triplet_part in ("head", "tail"), f"missing_triplet_part must be 'head' or 'tail', got {missing_triplet_part!r}."
        self.missing_triplet_part = missing_triplet_part

        return self._run(node_indices,
                         edge_indices,
                         candidate_count = self.knowledge_graph.node_count,
                         top_k = top_k,
                         batch_size = batch_size,
                         encoder = encoder,
                         decoder = decoder,
                         node_embeddings = node_embeddings,
                         edge_embeddings = edge_embeddings,
                         sphere_embeddings = sphere_embeddings,
                         normalizer = normalizer,
                         mixed_precision = mixed_precision,
                         verbose = verbose)
