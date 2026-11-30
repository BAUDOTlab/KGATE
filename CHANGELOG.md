# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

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

### Fixed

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

[Unreleased]: https://github.com/BAUDOTlab/KGATE/compare/v1.0.0...HEAD
[1.0.0]: https://github.com/BAUDOTlab/KGATE/releases/tag/v1.0.0
