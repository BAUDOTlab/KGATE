# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [1.1.0] - 2026-12-04

A lot of changes came with this version, with a few breaking changes that changes mostly the name of the regularizer
functions. It is also much faster and revised to be closer to the original papers. 

### Added

- **Configuration presets**: sets of hyperparameters that reproduce published models, selected with
  the new top-level `presets` option (or `--preset` on the command line, which can be repeated).
  Presets only fill in the parameters that you have not set inline or in the configuration file.
  They are applied in order of increasing `preset_weight`:
  - base model presets (weight 1): `TransE`, `TransH`, `TransR`, `TransD`, `TorusE`, `RotatE`,
    `RESCAL`, `DistMult`, `ComplEx`, `ConvE`, `ConvKB`;
  - model-on-dataset presets (weight 5), e.g. `TransE_FB15k`, `TransE_WN18`, `RotatE_FB15k-237`,
    `ConvKB_WN18RR`. A short name such as `FB15k` resolves to the preset for the selected decoder;
  - library compatibility presets (weight 10): `TorchKGE`, `PyKEEN`, `PyG`, `AmpliGraph`, `DGL-KE`.

  A preset can also be the path to a user-defined TOML file. Parameters for a single decoder go in a
  `[decoder_specific.<decoder name>]` table. The new `auto_preset` option (default `true`,
  `--auto-preset` / `--no-auto-preset`) applies the base preset of the selected decoder
  automatically. `Configuration.presets` lists the presets that were applied, and the saved
  configuration records them.
- `Configuration.available_presets()`, `Configuration.load_preset()`,
  `Configuration.resolve_presets()` and `Configuration.merge_dictionaries()`.
- **Regularization penalties**: a new `[model.regularizer.penalty]` section adds a differentiable
  term to the loss. It is computed on the embeddings of the positive triplets of each batch (the
  encoder output when there is an encoder). Available penalties: `L2`, `N3` (Lacroix et al. 2018,
  computed on complex moduli for ComplEx and RotatE) and `Lp`. Options: `weight`, `params`
  (`node`, `edge` or `all`), `p` and `reduction`. On the command line: `--penalty`,
  `--penalty-weight`, `--penalize` and `--penalty-p`.
- `Penalty`, `Constraint` and `PENALTY_ORDERS` in `kgate.regularizers`. The `Regularizer` now holds
  an optional constraint and an optional penalty.
- `frequency` option in `[model.regularizer.constraint]` (`--constrain-every`): `step` applies the
  constraint after each optimizer step (projected gradient descent, like PyKEEN), `epoch` applies it
  at the end of each epoch (like TorchKGE).
- New constraint and normalization functions: `L1_max` and `L2_max` (projection onto the unit
  ball) and `unit_modulus` (complex coordinates of modulus 1).
- New `decoder` target for constraints and normalizers. It selects the embedding-like parameters of
  the decoder, which a decoder declares with an `embedding_parameters()` method (the TransH normal
  vectors and the TransD projection vectors). Targets can be combined with `+` (e.g.
  `node+decoder`), and `all` now covers node, edge and decoder parameters.
  `kgate.normalizers.resolve_parameter_targets()` and `decoder_embedding_parameters()` support this.
- New losses:
  - `Logistic`: the soft margin loss `log(1 + exp(-label * score))`, computed stably from the
    logits (as TorchKGE's `LogisticLoss` and PyKEEN's `SoftplusLoss`).
  - `Reconstruction`: the squared reconstruction error of RESCAL (Nickel et al. 2011),
    implemented by `RESCAL.reconstruction_loss`. Only available with the RESCAL decoder.
  - `SelfAdversarial`: the self-adversarial negative sampling loss of RotatE (Sun et al. 2019),
    with a new `adversarial_temperature` option (`--adversarial-temperature`).
- `squared_l2` option in `[model.decoder]` (`--squared-l2` / `--no-squared-l2`). It sets whether
  the L2 dissimilarity of TransE, TransH, TransR and TransD is squared (default, as in TorchKGE) or
  not (as in the TransE paper, PyKEEN and DGL-KE).
- Configurable random initialization. `[model.initializer] random_distribution` now supports
  `xavier_uniform`, `xavier_normal`, `truncated_xavier_normal`, `uniform`, `normal` and
  `unit_modulus_phases`, with keyword arguments in `distribution_parameters`. Edge embeddings and
  decoder parameters (TransH normal vectors, TransR projection matrices, TransD projection vectors,
  RESCAL edge matrices) can have their own distribution through `edge_random_distribution` /
  `edge_distribution_parameters` and `decoder_random_distribution` /
  `decoder_distribution_parameters`. `kgate.initializers.RANDOM_DISTRIBUTIONS` lists the
  distributions.
- The TransR decoder accepts the `L1` dissimilarity. A new `projection_normalization` argument
  normalizes the projected node embeddings; the Architect sets it to the training normalization when
  that normalization targets the nodes.
- `kgate.data_leakage.permute_edges()` permutes the tails of several edge types. Each edge type gets
  its own seed derived from `seed`, so the result does not depend on the order of the edge types.
- `permute_tails()` accepts the keyword-only arguments `mask`, `seed` and `max_attempts`.
- `modules.negative_triplets_per_triplet()` and `modules.random_initializer()`.
- `SUPPORTED_CONSTRAINTS` and `SUPPORTED_PENALTIES` in `kgate.constants`.
- The command-line summary shows the applied presets and the regularizer.
- Tests for presets, decoder presets, penalties, constraints and initializations, the new losses,
  inference and the node degree permutation.
- **RGCN encoder** (`name = "RGCN"` in `[model.encoder]`), built on PyTorch Geometric's `RGCNConv`
  with one weight matrix per relation, and optional basis decomposition through the new
  `rgcn_num_bases` option.
- `HeteroGNN` base class for custom encoders built from PyTorch Geometric heterogeneous layers
  (e.g. `HeteroConv`), which receive per-node-type features and per-triplet-type edge lists.
- `GNN.forward_homogeneous`, running all the convolutions of a layer on a single edge list.
- New `[model.encoder]` options:
  - `subgraph_sampling`: `k_hop` (default, exact k-hop neighborhood), `neighbor` (bounded per-hop
    fanout sampling, requires `pyg-lib`) or `full` (whole training graph at every batch).
  - `neighbor_fanout` (default 16): maximum number of neighbors sampled per node per hop with
    `subgraph_sampling = "neighbor"`.
  - `full_graph_threshold` (default 0.8): with `k_hop` sampling, the whole training graph is used as
    encoder input when the k-hop subgraph of the first batch covers at least this fraction of the
    nodes. Set to `false` to disable.
  - `group_by`: `triplet_type` (default, one convolution per triplet type) or `relation` (one
    convolution per relation shared by all its triplet types, with fewer parameters).
- `mixed_precision` option in `[training]`: runs the forward passes in bfloat16 on CUDA GPUs that
  support it. Parameters, optimizer states, scores and ranks stay in float32.
  `Architect.mixed_precision` and `Architect.autocast()` expose it.
- `KnowledgeGraph.sanity_check()`: read-only check of a knowledge graph's internal consistency
  (index mappings, `graphindices` references, triplet types, metadata, split masks). It can
  optionally raise on error.
- `KnowledgeGraph.encode_all_nodes()` and `KnowledgeGraph.get_full_graph_encoder_input()`.
- `KnownTripletIndex` in `kgate.utils`: a sorted index of the known triplets used to filter
  scores, built once and reused for every batch.
- `kgate.decoders.scoring_utils` (`candidate_dot`, `candidate_distance`, `shared_candidates`)
  for memory-efficient candidate scoring.
- `samplers.build_triplet_type_lookup()`, shared by all negative samplers.
- Tests for neighbor sampling, the knowledge graph sanity check, score filtering, candidate
  scoring, full-graph encoding and the new encoders.


### Changed

- **Breaking:** `auto_preset` is enabled by default, so the base preset of the selected decoder
  fills in every parameter that you do not set. For example, the default TransE decoder now trains
  with SGD, a summed margin loss, the uniform negative sampler, a non-squared L2 dissimilarity and up
  to 1000 epochs. To keep the previous defaults, set `auto_preset = false` or pass
  `--no-auto-preset`.
- **Breaking:** the regularizer configuration is split into `[model.regularizer.constraint]`
  (the former regularizer) and `[model.regularizer.penalty]`.
- **Breaking:** constraints are now applied after every optimizer step by default, instead of at
  the end of each epoch. To restore the previous behavior, set `frequency = "epoch"`.
- With an encoder, the training normalizer now also runs at the start of each epoch, but only on
  the decoder parameters. The node and edge embeddings are still normalized in the forward pass.
- Inference (`NodeInference`, `EdgeInference`) now uses the same pipeline as link prediction
  evaluation:
  - the encoder runs once on the full graph instead of once per batch;
  - the normalizer applied between the encoder and the decoder during training is applied too;
  - mixed precision is supported, and the encoder and decoder are put in evaluation mode during
    inference.
- The GCN and GAT encoders are now "fused": all the convolutions of a layer run at once on a
  single edge list, with scatter operations and grouped matrix products (using
  `pyg_lib.ops.segment_matmul` when `pyg-lib` is installed). The cost of a layer barely depends on
  the number of triplet types anymore. Checkpoints saved with the former per-triplet-type
  `HeteroConv` encoders are converted automatically when loaded.
- **Breaking:** custom encoders that rely on per-node-type inputs (`x_dict`, `edge_index` dict)
  must now inherit from `HeteroGNN` instead of `GNN`. `HGTEncoder` now inherits from `HeteroGNN`.
- During link prediction and triplet classification evaluation, the encoder runs once on the
  whole graph restricted to the **training** triplets, instead of batch by batch.
- Score filtering in evaluation and inference uses `KnownTripletIndex` (binary search) instead of
  a scan of every triplet for each query.
- The bilinear (RESCAL, DistMult, ComplEx) and convolutional decoders score candidates
  with a matrix product instead of materializing `[batch_size, candidate_count, dimensions]` tensors.
- Translational decoders score shared candidates with `torch.cdist` when their dissimilarity is a
  plain L1/L2 norm, and otherwise process the candidates in memory-bounded chunks.
- Negative samplers assign the triplet type of corrupted triplets with a vectorized,
  precomputed lookup table instead of a per-sample Python loop, and no longer modify the
  knowledge graph during training.
- The encoder only creates convolutions for the triplet types present in the graph, so an
  encoder created after the negative samplers (e.g. in `Architect.load_best_model`) matches the
  one used for training.
- Encoder graph structures are cached on the device and are not pickled with the knowledge graph.
- Updated the PrimeKG download URL to its DOI-based persistent identifier.
- Updated the encoder documentation, including the custom encoder example.

  **Breaking:** `generate_inference_embeddings()` has a new signature and now returns the node and
  edge embeddings.
- `Architect.infer()` returns `top_k` rows per query. Each row contains the known columns among
  `head`, `tail` and `edge`, then `Prediction` and `Score`.
- `permute_tails()` now only permutes the training triplets by default (all triplets, with a
  warning, if there is no training split). Tails are shuffled within each triplet type, so the
  schema is preserved. A permuted triplet never equals a non-permuted triplet (such as a validation
  or test triplet), and the function avoids self-loops and duplicates. In the random control
  (`preserve_node_degree = False`), tails are drawn among the nodes of the right type. The function
  raises `ValueError` for an unknown edge type and `RuntimeError` when no valid permutation is
  found, and it no longer modifies `triplet_types`.
- The margin can be a float (`--margin` now accepts a float). It is also used as the gamma of the
  `SelfAdversarial` loss.
- The TransH projections used at inference are vectorized (one edge at a time instead of one node
  at a time).
- `MixedNegativeSampler.corrupt_batch()` defaults to the sampler's own `negative_triplet_count`.
- The grid search never samples the `presets` key.
- The command line resolves the effective configuration with `Configuration.parse`, so presets
  are taken into account in validation and in the summary.
- `TransR.normalize_parameters()` was removed. Use a constraint or the normalizer instead.

### Deprecated

- The flat `[model.regularizer]` keys `name`, `params` and `frequency`. They are moved to
  `[model.regularizer.constraint]` automatically, with a warning.
- The `--regularizer`, `--regularize` and `--regularize-every` command-line options. Use
  `--constraint`, `--constrain` and `--constrain-every` instead.
- `SUPPORTED_REGULARIZERS`, `REGULARIZER_FUNCTIONS`, `Architect.apply_regularizer()`, and
  `Regularizer_Configuration.name`, `params`, `frequency` and `register_name`. They remain as
  aliases of the constraint equivalents.

### Fixed

- The RESCAL edge matrices were detached when scoring, so they were never trained.
- ConvE failed with a division by zero whenever it chose the 2D reshape of the embeddings
  automatically (`first_embedding_shape = 0`), because of a misspelled variable.
- `TransH.normalize_parameters()` replaced the `normal_vector` parameter with a plain tensor, which
  dropped it from the optimizer. It also did not invalidate the cached projections.
- The TransH projections used at inference did not normalize the normal vectors as the scoring
  function does.
- The TransR projections used at inference were not normalized as during training.
- Candidate scoring of the projection decoders (TransH, TransR, TransD) reshaped the heads and tails
  with the wrong dimension and ignored the per-edge projections of each candidate chunk.
- With several node types, inference without an encoder concatenated the node embedding tables
  instead of indexing them by global node index.
- Edge inference in `Architect.infer()` mapped the predicted indices to node names instead of edge
  names.
- Constraint functions were applied to the parameters instead of their `.data`.
- `permute_tails()` could permute validation and test triplets, could leak them into the training
  set, added triplet types to the knowledge graph, and left stale caches of the graph structure.
- Typo in the configuration template (`ConsineAnnealingWarmRestarts`).
- The TransE preset cited "Brodes et al." instead of Bordes et al.
- Learning rate scheduler parameters (`[lr_scheduler.params]`) from the configuration were
  ignored.
- Evaluated triplets leaked into the encoder's message passing during evaluation.
- The normalizer applied between the encoder and the decoder during training was not applied
  during evaluation.
- Filtered ranks were computed with a batch-wide filter: a candidate was removed if it was a true
  answer for *any* query of the batch, rather than for the query itself.
- `BernoulliNegativeSampler` only returned the first block of samples on typed knowledge
  graphs when `negative_triplet_count > 1`.
- Node embeddings were initialized with the decoder dimensions instead of the encoder dimensions.

## [1.0.0] - 2026-10-13

First stable release.

[Unreleased]: https://github.com/BAUDOTlab/KGATE/compare/v1.1.0...HEAD
[1.1.0]: https://github.com/BAUDOTlab/KGATE/compare/v1.0.0...v1.1.0
[1.0.0]: https://github.com/BAUDOTlab/KGATE/releases/tag/v1.0.0
