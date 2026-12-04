"""
Module initialization functions for the KGATE Architect.

This module contains the standalone initialization functions of the different
components of the Architect (decoder, loss, encoder, initializer, regularizer,
normalizer, optimizer, negative sampler, learning rate scheduler, evaluator).



@author: Benjamin Loire <benjamin.loire@univ-amu.fr>
"""
import logging
import warnings
from functools import partial
from pathlib import Path
from typing import Any, Callable, Literal, Tuple

import torch
import torch.nn as nn
import torch.optim as optim
from torch import Tensor

from .config import (
    Initializer_Configuration,
    Encoder_Configuration,
    Decoder_Configuration,
    Loss_Configuration,
    Regularizer_Configuration,
    Constraint_Configuration,
    Penalty_Configuration,
    Normalizer_Configuration,
    Optimizer_Configuration,
    Sampler_Configuration,
    Learning_Rate_Scheduler_Configuration,
    Evaluation_Configuration
)

from .decoders import (
    BilinearDecoder,
    ConvKB,
    ConvE,
    ConvolutionalDecoder,
    ComplEx,
    DistMult,
    RESCAL,
    RotatE,
    TransD,
    TransE,
    TransH,
    TranslationalDecoder,
    TransR,
    TorusE,
)
from .encoders import GATEncoder, GCNEncoder, RGCNEncoder
from .evaluators import LinkPredictionEvaluator, TripletClassificationEvaluator
from .initializers import FeatureInitializer, Initializer, Node2VecInitializer
from .knowledgegraph import KnowledgeGraph
from .loss import BinaryCrossEntropyLoss, KGE_Loss, LogisticLoss, MarginLoss, SelfAdversarialLoss
from .regularizers import CONSTRAINT_FUNCTIONS, Constraint, Penalty, Regularizer
from .normalizers import NORMALIZER_FUNCTIONS, Normalizer, decoder_embedding_parameters, resolve_parameter_targets
from .samplers import (
    BernoulliNegativeSampler,
    MixedNegativeSampler,
    NegativeSampler,
    PositionalNegativeSampler,
    UniformNegativeSampler,
)


def random_initializer(configuration: Initializer_Configuration) -> Initializer:
    """
    Create the random initializer described by the configuration: the random distribution (and its
    parameters) of the node embeddings, the edge embeddings and the decoder parameters.

    Arguments
    ---------
    **configuration** *(Initializer_Configuration)*
    : The initializer configuration.

    Returns
    -------
    **initializer** *(Initializer)*
    : The random initializer.
    """
    return Initializer(node_distribution = configuration.random_distribution,
                       node_parameters = configuration.distribution_parameters,
                       edge_distribution = configuration.edge_random_distribution,
                       edge_parameters = configuration.edge_distribution_parameters,
                       decoder_distribution = configuration.decoder_random_distribution,
                       decoder_parameters = configuration.decoder_distribution_parameters)


def initialize_initializer(configuration: Initializer_Configuration,
                           knowledge_graph: KnowledgeGraph = None,
                           node_embedding_dimensions: int = None,
                           checkpoints_directory: Path = None,
                           device: torch.device = None) -> Initializer:
    """
    Set the method used to generate initial embeddings
    
    Options are random initialization, which is equivalent to just a lookup embedding,
    user-supplied features that can be learnt with a deep encoder, and Node2Vec.

    Arguments
    ---------
    
    **configuration** *(Configuration)*
    : The Architect's configuration.
    
    **knowledge_graph** *(KnowledgeGraph)*
    : The Architect's knowledge graph (used for its edge list and train mask,
      for the Node2Vec initializer).
    
    **node_embedding_dimensions** *(int)*
    : The Architect's `node_embedding_dimensions`.
    
    **checkpoints_directory** *(Path)*
    : The Architect's `checkpoints_directory` (output directory of the
      Node2Vec initializer).
    
    **device** *(torch.device)*
    : The Architect's `device`.
    
    Returns
    -------
    
    **initializer** *(Initializer)*
    : The initialized initializer.
    
    """
    match configuration.name:
        case "Random":
            initializer = random_initializer(configuration)
        case "Feature":
            initializer = FeatureInitializer() #TODO
        case "Node2Vec":
            initializer = Node2VecInitializer(
                edge_indices = knowledge_graph.edge_list[:, knowledge_graph.train_mask],
                embedding_dimensions = node_embedding_dimensions,
                walk_length = configuration.walk_length,
                context_size = configuration.context_size,
                output_directory = checkpoints_directory,
                device = device
            )
        case _:
            raise NotImplementedError(f"The requested initializer {configuration.name} is not implemented.")
    
    # The other initializers fall back on the configured random distributions
    # (e.g. for the node types without features)
    initializer.distributions = random_initializer(configuration).distributions
    logging.info(f"Using the {configuration.name} initializer")
    return initializer


def initialize_encoder(configuration: Encoder_Configuration,
                       knowledge_graph: KnowledgeGraph,
                       encoder_node_embedding_dimensions: int,
                       encoder_name: Literal["GCN", "GAT", "RGCN", "Node2Vec", ""] = "",
                       gnn_layers: int = 0
                       ) -> GCNEncoder | GATEncoder | RGCNEncoder | None:
    """
    Create and initialize the encoder object according to the configuration or arguments.

    The encoder is created from PyG encoding layers. Currently, the implemented encoders 
    are a random initialization, **GCN** [1]_, **GAT** [2]_, **RGCN** [3]_. See the encoder class for a detailed
    explanation of the encoders.

    If both configuration and arguments are given, the arguments take priority.

    References
    ----------
    .. [1] <https://arxiv.org/pdf/1609.02907>. Kipf, Thomas and Max Welling. “Semi-Supervised Classification with Graph Convolutional Networks.” ArXiv abs/1609.02907 (2016): n. pag.
    .. [2] <https://arxiv.org/pdf/2105.14491>. Brody, Shaked et al. “How Attentive are Graph Attention Networks?” ArXiv abs/2105.14491 (2021): n. pag.

    Arguments
    ---------
    
    **configuration** *(Configuration)*
    : The Architect's configuration.
    
    **knowledge_graph** *(KnowledgeGraph)*
    : The Architect's knowledge graph (used for its triplet types).
    
    **encoder_node_embedding_dimensions** *(int)*
    : The Architect's `encoder_node_embedding_dimensions`.
    
    **encoder_name** *({"GCN", "GAT"}, default to "")*
    : Name of the encoder. If empty (the default), the `name` key of the
      configuration is used. Any other value is unsupported and leads to no
      encoder being created.
    
    **gnn_layers** *(int, optional, default to 0)*
    : Number of hidden layers for the encoder. Only used for deep learning encoders.

    Warns
    -----
    
    If the provided encoder name is not supported, it will default to a random initialization and warn the user.

    Returns
    -------
    **encoder** *(GCNEncoder or GATEncoder or None)*
     : The encoder object, or None if there is no encoder.
    
    """
    if encoder_name == "":
        encoder_name = configuration.name
    
    if gnn_layers == 0:
        gnn_layers = configuration.gnn_layers

    # Only the triplet types that occur in the graph: the negative samplers register every
    # (head type, edge, tail type) combination in `triplet_types` for corrupted triplets, and
    # an encoder created after them (e.g. in `Architect.load_best_model`) would otherwise not
    # match the one created for training.
    present_triplet_types = set(knowledge_graph.graphindices[3].unique().tolist()) if knowledge_graph.triplet_count > 0 else set()
    edge_types = [triplet_type for index, triplet_type in enumerate(knowledge_graph.triplet_types)
                  if index in present_triplet_types]

    device: torch.device | str = "cuda" if torch.cuda.is_available() else "cpu"

    # The fused encoders need the input dimensions: use the existing node embeddings if they are
    # already initialized, otherwise the encoder dimensions (as produced by the default initializer).
    input_dimensions = encoder_node_embedding_dimensions
    embeddings = getattr(knowledge_graph, "embeddings", None)
    if embeddings is not None and hasattr(embeddings, "node_embeddings") and len(embeddings.node_embeddings) > 0:
        input_dimensions = embeddings.node_embeddings[0].shape[1]
    group_by = configuration.group_by if configuration is not None else "triplet_type"

    match encoder_name:
        case "GCN": 
            encoder = GCNEncoder(edge_types, encoder_node_embedding_dimensions, gnn_layers, group_by = group_by,
                                 input_dimensions = input_dimensions, device = device)
        case "GAT":
            encoder = GATEncoder(edge_types, encoder_node_embedding_dimensions, gnn_layers, group_by = group_by,
                                 input_dimensions = input_dimensions, device = device)
        case "RGCN":
            encoder = RGCNEncoder(edge_types,
                                  encoder_node_embedding_dimensions,
                                  gnn_layers,
                                  num_bases = configuration.rgcn_num_bases if configuration is not None else None,
                                  input_dimensions = input_dimensions,
                                  device = device)
        case _:
            encoder = None
            logging.warning(f"Unrecognized encoder {encoder_name}, will not use any.")
    
    return encoder


def initialize_decoder(configuration: Decoder_Configuration,
                       knowledge_graph: KnowledgeGraph,
                       node_embedding_dimensions: int,
                       edge_embedding_dimensions: int,
                       device: torch.device,
                       decoder_name: str = "",
                       dissimilarity: Literal["L1", "L2", "torus_L1", "torus_L2", "torus_eL2", ""] = "",
                       filter_count: int = None,
                       normalizer_configuration: Normalizer_Configuration | None = None,
                       initializer_configuration: Initializer_Configuration | None = None
                       ) -> BilinearDecoder | ConvolutionalDecoder | TranslationalDecoder:
    """
    Create and initialize the decoder object according to the configuration or arguments.

    The decoders are adapted and inherit from torchKGE decoders to be able to handle heterogeneous data. 
    Not all torchKGE decoders are already implemented, but all of them and more will eventually be. Currently, 
    the available decoders are **TransE** [1]_, **TransH** [2]_, **TransR** [3]_, **TransD** [4]_, **TorusE** [5]_, 
    **RotatE** [6]_, **RESCAL** [7]_, **DistMult** [8]_, **ComplEx** [9]_ and **ConvKB** [10]_. See the description of decoder classes for details about 
    their implementation, or read their original papers.


    If both configuration and arguments are given, the arguments take priority.

    References
    ----------
    
    .. [1] Bordes, Antoine et al. “Translating Embeddings for Modeling Multi-relational Data.” Neural Information Processing Systems (2013).
    .. [2] Wang, Zhen et al. “Knowledge Graph Embedding by Translating on Hyperplanes.” AAAI Conference on Artificial Intelligence (2014).
    .. [3] Lin, Yankai et al. “Learning Entity and Relation Embeddings for Knowledge Graph Completion.” AAAI Conference on Artificial Intelligence (2015).
    .. [4] Ji, Guoliang et al. “Knowledge Graph Embedding via Dynamic Mapping Matrix.” Annual Meeting of the Association for Computational Linguistics (2015).
    .. [5] Ebisu, Takuma and Ryutaro Ichise. “TorusE: Knowledge Graph Embedding on a Lie Group.” AAAI Conference on Artificial Intelligence (2018).
    .. [6] Sun, Zhiqing et al. “RotatE: Knowledge Graph Embedding by Relational Rotation in Complex Space.” International Conference on Learning Representations (2019).
    .. [7] Nickel, Maximilian et al. “A Three-Way Model for Collective Learning on Multi-Relational Data.” International Conference on Machine Learning (2011).
    .. [8] Yang, Bishan et al. “Embedding Entities and Relations for Learning and Inference in Knowledge Bases.” International Conference on Learning Representations (2015).
    .. [9] Trouillon, Théo et al. “Complex Embeddings for Simple Link Prediction.” International Conference on Machine Learning (2016).
    .. [10] Nguyen, Dai Quoc et al. “A Novel Embedding Model for Knowledge Base Completion Based on Convolutional Neural Network.” North American Chapter of the Association for Computational Linguistics (2017).
    
    Arguments
    ----------
    
    **configuration** *(Configuration)*
    : The Architect's configuration.
    
    **knowledge_graph** *(KnowledgeGraph)*
    : The Architect's knowledge graph (used for its node and edge counts).
    
    **node_embedding_dimensions** *(int)*
    : The Architect's `node_embedding_dimensions`.
    
    **edge_embedding_dimensions** *(int)*
    : The Architect's `edge_embedding_dimensions`.
    
    **device** *(torch.device)*
    : The Architect's `device`.
    
    **decoder_name** *(str, optional)*
    : Name of the decoder.
    
    **dissimilarity** *({"L1", "L2", "torus_L1", "torus_L2", "torus_eL2"}, default to "")*
    : Type of the dissimilarity metric, only for translational decoders.
            
    **filter_count** *(int, default to None)*
    : Number of convolution filters, only for the ConvKB decoder.

    **normalizer_configuration** *(Normalizer_Configuration, optional)*
    : The normalizer configuration, only used by the TransR decoder: its training normalization
    : is applied to the projected node embeddings when it targets the nodes.

    **initializer_configuration** *(Initializer_Configuration, optional)*
    : The initializer configuration: its decoder random distribution initializes the parameters
    : created by the TransH, TransR, TransD and RESCAL decoders.

    Raises
    ------
    
    **NotImplementedError**
    : If the provided decoder name is not supported.

    Returns
    -------
    
    **decoder** *(BilinearDecoder or ConvolutionalDecoder or TranslationalDecoder)*
    : The decoder object, moved to the given device.
    
    """
    if decoder_name == "":
        decoder_name = configuration.name
    if dissimilarity == "":
        dissimilarity = configuration.dissimilarity
    if not filter_count:
        filter_count = configuration.filter_count
    # SpherE (Li et al. 2024) sphere-embedding parameters, only used by the
    # TransR and RotatE decoders (ignored by the others).
    sphere_embeddings = configuration.sphere_embeddings
    sphere_alpha = configuration.sphere_alpha
    sphere_beta = configuration.sphere_beta
    decoder_initializer = random_initializer(initializer_configuration) if initializer_configuration is not None else None

    # Translational models
    match decoder_name:
        case "TransE":
            decoder = TransE(dissimilarity_type = dissimilarity, squared_l2 = configuration.squared_l2)
        case "TransH":
            decoder = TransH(embedding_dimensions = node_embedding_dimensions,
                            node_count = knowledge_graph.node_count,
                            edge_count = knowledge_graph.edge_count,
                            device = device,
                            initializer = decoder_initializer,
                            squared_l2 = configuration.squared_l2)
        case "TransR":
            projection_normalization = None
            if (normalizer_configuration is not None
                and normalizer_configuration.training_normalization != "None"
                and "node" in resolve_parameter_targets(normalizer_configuration.training_parameters)):
                projection_normalization = NORMALIZER_FUNCTIONS[normalizer_configuration.training_normalization]
            decoder = TransR(node_embedding_dimensions = node_embedding_dimensions,
                            edge_embedding_dimensions = edge_embedding_dimensions, 
                            node_count = knowledge_graph.node_count, 
                            edge_count = knowledge_graph.edge_count,
                            device = device,
                            sphere_embeddings = sphere_embeddings,
                            alpha = sphere_alpha,
                            beta = sphere_beta,
                            dissimilarity_type = dissimilarity,
                            projection_normalization = projection_normalization,
                            initializer = decoder_initializer,
                            squared_l2 = configuration.squared_l2)
        case "TransD":
            decoder = TransD(node_embedding_dimensions = node_embedding_dimensions,
                            edge_embedding_dimensions = edge_embedding_dimensions, 
                            node_count = knowledge_graph.node_count, 
                            edge_count = knowledge_graph.edge_count,
                            device = device,
                            initializer = decoder_initializer,
                            squared_l2 = configuration.squared_l2)
        case "TorusE":
            decoder = TorusE(dissimilarity_type = dissimilarity)
        case "RotatE":
            decoder = RotatE(node_count = knowledge_graph.node_count,
                            edge_count = knowledge_graph.edge_count,
                            embedding_dimensions = node_embedding_dimensions,
                            device = device,
                            sphere_embeddings = sphere_embeddings,
                            alpha = sphere_alpha,
                            beta = sphere_beta)
        case "RESCAL":
            decoder = RESCAL(embedding_dimensions = node_embedding_dimensions,
                            node_count = knowledge_graph.node_count,
                            edge_count = knowledge_graph.edge_count,
                            device = device,
                            initializer = decoder_initializer)
        case "DistMult":
            decoder = DistMult(embedding_dimensions = node_embedding_dimensions,
                            node_count = knowledge_graph.node_count,
                            edge_count = knowledge_graph.edge_count)
        case "ComplEx":
            decoder = ComplEx(embedding_dimensions = node_embedding_dimensions)
        case "ConvKB":
            decoder = ConvKB(embedding_dimensions = node_embedding_dimensions, 
                            filter_count = filter_count, 
                            node_count = knowledge_graph.node_count, 
                            edge_count = knowledge_graph.edge_count)
        case "ConvE":
            decoder = ConvE(node_count = knowledge_graph.node_count,
                            edge_count = knowledge_graph.edge_count,
                            embedding_dimensions = node_embedding_dimensions,
                            filter_count = filter_count,
                            device = device)
        case _:
            raise NotImplementedError(f"The requested decoder {decoder_name} is not implemented.")

    return decoder.to(device)


def negative_triplets_per_triplet(configuration: Sampler_Configuration) -> int:
    """
    Number of negative triplets the configured negative sampler generates for each positive triplet.

    The Positional sampler always generates one, the Mixed sampler generates
    `negative_triplet_count` with both the Uniform and Bernoulli samplers plus one with the
    Positional sampler, and the other samplers generate `negative_triplet_count`.

    Arguments
    ---------
    **configuration** *(Sampler_Configuration)*
    : The negative sampler configuration.

    Returns
    -------
    **count** *(int)*
    : The number of negative triplets per positive triplet.
    """
    match configuration.name:
        case "Positional":
            return 1
        case "Mixed":
            return 2 * configuration.negative_triplet_count + 1
        case _:
            return configuration.negative_triplet_count


def initialize_loss(configuration: Loss_Configuration,
                    loss_name: str = "",
                    margin: float = -1,
                    reduction: str = "",
                    decoder: nn.Module | None = None,
                    negative_triplet_count: int = 1
                    ) -> KGE_Loss:
    """
    Creates and initializes the Loss object.

    KGATE's base loss is a composite loss that can have multiple terms. Once it is 
    initialized, additional loss functions can be added using the loss.add_term method.

    Arguments
    ---------
    **configuration** *(Configuration)*
    : The Architect's configuration.
    
    **loss_name** *(str)*
    : The name of the loss function. Currently supported losses are `Margin`, `BCE`, `Logistic`,
    : `Reconstruction` and `SelfAdversarial`. `Reconstruction` is the squared reconstruction
    : error of RESCAL, and is implemented by the decoder itself (see `RESCAL.reconstruction_loss`).

    **margin** *(float)*
    : For the margin loss, the value by which the positive scores must exceed the negative
    : scores. For the self-adversarial loss, the fixed margin gamma.

    **reduction** *(str)*
    : How the loss of each elements is aggregated into a single value.
    : Options are `mean` and `sum`.

    **decoder** *(torch.nn.Module, optional)*
    : The decoder, required by the losses it implements (`Reconstruction`).

    **negative_triplet_count** *(int, default to 1)*
    : Number of negative triplets the negative sampler generates for each positive triplet,
    : required by the `SelfAdversarial` loss (see `negative_triplets_per_triplet`).

    Raises
    ------

    **ValueError**
    : The `Reconstruction` loss is requested with a decoder that does not implement it.
    """
    if loss_name == "":
        loss_name = configuration.name
    if margin == -1:
        margin = configuration.margin
    if reduction == "":
        reduction = configuration.reduction

    loss = KGE_Loss()

    match loss_name:
        case "Margin":
            loss.add_term(MarginLoss(margin, reduction))
        case "BCE":
            loss.add_term(BinaryCrossEntropyLoss(reduction))
        case "Logistic":
            loss.add_term(LogisticLoss(reduction))
        case "Reconstruction":
            if decoder is None or not hasattr(decoder, "reconstruction_loss"):
                raise ValueError(f"The Reconstruction loss is implemented by the RESCAL decoder only, but got {type(decoder).__name__}.")
            loss.add_term(partial(decoder.reconstruction_loss, reduction = reduction))
        case "SelfAdversarial":
            loss.add_term(SelfAdversarialLoss(margin,
                                              configuration.adversarial_temperature,
                                              negative_triplet_count,
                                              reduction))
        case _:
            raise NotImplementedError(f"The requested loss {loss_name} is not implemented.")

    return loss


def initialize_regularizer(configuration: Regularizer_Configuration,
                           knowledge_graph: KnowledgeGraph,
                           decoder: nn.Module | None = None) -> Regularizer | None:
    """
    Initialize the regularizer according to the configuration: its constraint
    (`[model.regularizer.constraint]`) and its penalty (`[model.regularizer.penalty]`).

    Arguments
    ---------
    
    **configuration** *(Regularizer_Configuration)*
    : The regularizer configuration.
    
    **knowledge_graph** *(KnowledgeGraph)*
    : The Architect's knowledge graph (its node and edge embeddings are the
      parameters that can be constrained).

    **decoder** *(torch.nn.Module, optional)*
    : The decoder, whose embedding-like parameters are constrained with the `decoder` target
    : (see `kgate.normalizers.decoder_embedding_parameters`), and whose complex embeddings
    : (`embedding_spaces = 2`) are penalized on their moduli by the N3 penalty.
    
    Returns
    -------
    
    **regularizer** *(Regularizer or None)*
    : The initialized regularizer, or None if neither a constraint nor a penalty is configured
      (the default).
    
    Raises
    ------
    
    **KeyError**
    : If the configured constraint name is not a known function.
    """
    constraint = initialize_constraint(configuration.constraint, knowledge_graph, decoder)
    penalty = initialize_penalty(configuration.penalty, decoder)
    if constraint is None and penalty is None:
        logging.info("No regularizer configured. Skipping.")
        return None

    regularizer = Regularizer(constraint = constraint, penalty = penalty)
    logging.info(f"Regularizer initialized: {regularizer}")

    return regularizer


def initialize_constraint(configuration: Constraint_Configuration,
                          knowledge_graph: KnowledgeGraph,
                          decoder: nn.Module | None = None) -> Constraint | None:
    """
    Initialize the constraint of the regularizer, or None if `[model.regularizer.constraint] name` is "None".

    See `initialize_regularizer` for the arguments.
    """
    if configuration.name == "None":
        return None

    func = CONSTRAINT_FUNCTIONS[configuration.name]

    # Build the set of parameters to constrain, according to the configuration
    targets = resolve_parameter_targets(configuration.params)
    params: list[nn.Parameter] = []
    if "node" in targets:
        params.extend(knowledge_graph.node_embeddings)
    if "edge" in targets:
        params.append(knowledge_graph.edge_embeddings)
    if "decoder" in targets:
        decoder_parameters = decoder_embedding_parameters(decoder)
        # "all" includes the decoder parameters when there are some: only warn when they are explicitly requested
        if not decoder_parameters and "decoder" in str(configuration.params).split("+"):
            logging.warning(f"The constraint targets the decoder parameters, but the {type(decoder).__name__} decoder has none.")
        params.extend(decoder_parameters)

    return Constraint(params = params, func = func, frequency = configuration.frequency)


def initialize_penalty(configuration: Penalty_Configuration,
                       decoder: nn.Module | None = None) -> Penalty | None:
    """
    Initialize the penalty of the regularizer, or None if `[model.regularizer.penalty] name` is "None".

    See `initialize_regularizer` for the arguments.
    """
    if configuration.name == "None":
        return None

    return Penalty(name = configuration.name,
                   weight = configuration.weight,
                   targets = configuration.targets,
                   p = configuration.p,
                   reduction = configuration.reduction,
                   complex_embeddings = getattr(decoder, "embedding_spaces", 1) == 2)


def initialize_normalizer(configuration: Normalizer_Configuration,
                          knowledge_graph: KnowledgeGraph,
                          decoder: nn.Module | None = None) -> Normalizer | None:
    """
    Initialize the normalizer according to the configuration.


    Arguments
    ---------
    
    **configuration** *(Configuration)*
    : The Architect's configuration.
    
    **knowledge_graph** *(KnowledgeGraph)*
    : The Architect's knowledge graph (its node and edge embeddings are the
      embeddings that can be normalized).

    **decoder** *(torch.nn.Module, optional)*
    : The decoder, whose embedding-like parameters are normalized with the `decoder` target
    : (see `kgate.normalizers.decoder_embedding_parameters`).
    
    Returns
    -------
    
    **normalizer** *(Normalizer)*
    : The initialized normalizer.
    
    Raises
    ------
    
    **KeyError**
    : If the configured normalizer name is not a known function.
    
    """

    initial_normalization = (lambda x: x) if configuration.initial_normalization == "None" else NORMALIZER_FUNCTIONS[configuration.initial_normalization]
    training_normalization = (lambda x: x) if configuration.training_normalization == "None" else NORMALIZER_FUNCTIONS[configuration.training_normalization]

    normalizer = Normalizer(
            initial_normalization = initial_normalization,
            training_normalization = training_normalization,
            initial_targets = configuration.initial_parameters,
            training_targets = configuration.training_parameters,
            decoder_parameters = decoder_embedding_parameters(decoder)
            )
    logging.info(f"Normalizer initialized (initial: {configuration.initial_normalization} on {configuration.initial_parameters}, training: {configuration.training_normalization} on {configuration.training_parameters})")

    return normalizer


def initialize_optimizer(configuration: Optimizer_Configuration,
                         knowledge_graph: KnowledgeGraph,
                         *,
                         decoder: BilinearDecoder | ConvolutionalDecoder | TranslationalDecoder,
                         encoder: GCNEncoder | GATEncoder | None = None) -> optim.Optimizer:
    """
    Initialize the optimizer based on the configuration provided.
    
    Any `torch.optim` optimizer can be selected by name (e.g. Adam, SGD or 
    RMSprop). See torch.optim documentation for the optimizer parameters: 
    <https://docs.pytorch.org/docs/stable/optim.html>

    Arguments
    ---------
    
    **configuration** *(Configuration)*
    : The Architect's configuration.
    
    **knowledge_graph** *(KnowledgeGraph)*
    : The Architect's knowledge graph (its node and edge embeddings are
      optimized).
    
    **decoder** *(BilinearDecoder or ConvolutionalDecoder or TranslationalDecoder)*
    : The Architect's decoder (its parameters are optimized).
    
    **encoder** *(GCNEncoder or GATEncoder or None, optional, default to None)*
    : The Architect's encoder, if any (its parameters are optimized with
      zero weight decay).
    
    Raises
    ------
    
    **AttributeError**
    : If the configured optimizer name is not an attribute of `torch.optim`.

    Returns
    -------
    
    **optimizer** *(torch.optim.Optimizer)*
    : Initialized optimizer.
    
    """
    optimizer_name: str = configuration.name

    # Retrieve optimizer parameters, defaulting to an empty dictionnary if not specified
    optimizer_params: dict = configuration.parameters

    optimizer_class = getattr(optim, optimizer_name)

    base_parameters = [node_embedding for node_embedding in knowledge_graph.node_embeddings]
    base_parameters.append(knowledge_graph.edge_embeddings)
    base_parameters.extend(decoder.parameters())

    # `weight_decay` is a per-parameter-group argument for the supported
    # optimizers; everything else is passed globally. Apply the configured
    # weight decay to the node/edge/decoder parameters, but zero it out for the
    # encoder: decaying the encoder's per-relation message-path weights prunes
    # the only component that can carry graph structure, collapsing the GNN to
    # a shared near-affine map (see BUG 2 in fixes/gnn_encoder_degradation.txt).
    weight_decay = optimizer_params.get("weight_decay", 0.0)
    global_params = {key: value for key, value in optimizer_params.items() if key != "weight_decay"}

    param_groups = [{"params": base_parameters, "weight_decay": weight_decay}]
    if encoder is not None:
        param_groups.append({"params": list(encoder.parameters()), "weight_decay": 0.0})

    # Initialize the optimizer with given parameters
    optimizer: optim.Optimizer = optimizer_class(param_groups, **global_params)

    logging.info(f"Optimizer '{optimizer_name}' initialized with parameters: {optimizer_params} (encoder weight_decay=0)")

    return optimizer


def initialize_negative_sampler(configuration: Sampler_Configuration,
                                knowledge_graph: KnowledgeGraph) -> NegativeSampler:
    """
    Initialize the sampler according to the configuration.
    
    Supported samplers are Positional, Uniform, Bernoulli and Mixed. 
    They are adapted from torchKGE's samplers to be compatible with the 
    graphindices format.

    Arguments
    ---------
    
    **configuration** *(Configuration)*
    : The Architect's configuration.
    
    **knowledge_graph** *(KnowledgeGraph)*
    : The Architect's knowledge graph.
    
    Raises
    ------
    
    **NotImplementedError**
    : If the name of the sampler is not supported.

    Returns
    -------
    
    **negative_sampler** *(NegativeSampler)*
    : The initialized sampler.
    
    """
    negative_sampler_name: str = configuration.name
    negative_triplet_count: int = configuration.negative_triplet_count

    match negative_sampler_name:
        case "Positional":
            negative_sampler = PositionalNegativeSampler(knowledge_graph)
        case "Uniform":
            negative_sampler = UniformNegativeSampler(knowledge_graph, negative_triplet_count)
        case "Bernoulli":
            negative_sampler = BernoulliNegativeSampler(knowledge_graph, negative_triplet_count)
        case "Mixed":
            negative_sampler = MixedNegativeSampler(knowledge_graph, negative_triplet_count)
        case _:
            raise NotImplementedError(f"Sampler type '{negative_sampler_name}' is not supported. Please check the configuration.")
    
    return negative_sampler


def initialize_learning_rate_scheduler(configuration: Learning_Rate_Scheduler_Configuration,
                                       optimizer: optim.Optimizer
                                       ) -> optim.lr_scheduler.LRScheduler | None:
    """
    Initializes the learning rate scheduler based on the provided configuration.
    
    Arguments
    ---------
    
    **configuration** *(Configuration)*
    : The Architect's configuration.
    
    **optimizer** *(torch.optim.Optimizer)*
    : The Architect's optimizer, which the scheduler schedules.
    
    Raises
    ------
    
    **ValueError**
    : If the scheduler type is unsupported or required parameters are missing.
    
    Warns
    -----
    
    If no learning rate scheduler is specified in the configuration, none will be used.
    
    Returns
    -------
    
    **learning_rate_scheduler** *(torch.optim.lr_scheduler._LRScheduler or None)*
    : Instance of the specified scheduler or None if no scheduler is configured.
    
    """
    learning_rate_scheduler_name: str = configuration.name

    if learning_rate_scheduler_name == "":
        warnings.warn("No learning rate scheduler specified in the configuration, none will be used.")
        return None
    
    learning_rate_scheduler_params: dict = configuration.parameters

    learning_rate_scheduler_class = getattr(optim.lr_scheduler, learning_rate_scheduler_name)
    
    # Initialize the scheduler based on its type
    try:
        learning_rate_scheduler: optim.lr_scheduler.LRScheduler = learning_rate_scheduler_class(optimizer, **learning_rate_scheduler_params)
    except TypeError as e:
        raise ValueError(f"Error initializing '{learning_rate_scheduler_name}': {e}")
    
    logging.info(f"Scheduler '{learning_rate_scheduler_name}' initialized with parameters: {learning_rate_scheduler_params}")
    
    return learning_rate_scheduler


def initialize_evaluator(configuration: Evaluation_Configuration,
                         knowledge_graph: KnowledgeGraph,
                         node_embedding_dimensions: int,
                         architect: Any = None
                         ) -> Tuple[LinkPredictionEvaluator | TripletClassificationEvaluator, str]:
    """
    Set the task for which the model will be evaluated on using the validation set.
    
    Options are Link Prediction or Triplet Classification. 
    Link Prediction evaluate the ability of a model to predict correctly the head or tail of a triple given the other 
    node and edge. 
    Triplet Classification evaluate the ability of a model to discriminate between existing and 
    fake triplet in a KG.
    
    
    Arguments
    ---------
    
    **configuration** *(Configuration)*
    : The Architect's configuration.
    
    **knowledge_graph** *(KnowledgeGraph)*
    : The Architect's knowledge graph (used for its graph indices).
    
    **node_embedding_dimensions** *(int)*
    : The Architect's `node_embedding_dimensions`.
    
    **architect** *(Architect, optional, default to None)*
    : The Architect instance, only needed for the Triplet Classification
      objective (the evaluator it creates uses the Architect's `device` and
      `scoring_function`). Ignored for Link Prediction.
    
    Raises
    ------
    
    **ValueError**
    : If the objective is Triplet Classification but no Architect instance is
      provided.
    
    **NotImplementedError**
    : If the name of the task is not supported.
    
    Returns
    -------
    
    **evaluator** *(LinkPredictionEvaluator or TripletClassificationEvaluator)*
    : The initialized evaluator.
    
    """
    match configuration.objective:
        case "Link Prediction":
            evaluator = LinkPredictionEvaluator(graphindices = knowledge_graph.graphindices, embedding_dimensions = node_embedding_dimensions)
        case "Triplet Classification":
            if architect is not None:
                evaluator = TripletClassificationEvaluator(
                    knowledge_graph = knowledge_graph,
                    encoder = architect.encoder,
                    decoder = architect.decoder,
                    normalizer = architect.normalizer,
                    mixed_precision = getattr(architect, "mixed_precision", False),
                )
            else:
                evaluator = TripletClassificationEvaluator(
                    knowledge_graph = knowledge_graph,
                )
        case _:
            raise NotImplementedError(f"The requested evaluator {configuration.objective} is not implemented.")
    
    logging.info(f"Using {configuration.objective} evaluator.")
    
    return evaluator

