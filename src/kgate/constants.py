# Separators that can be used to load a CSV file
SUPPORTED_SEPARATORS = [",","\t",";"]

# Builtin KGATE initializers
SUPPORTED_INITIALIZERS = [
    "Random",
    "Feature",
    "Node2Vec"
]

# Builtin KGATE encoders
SUPPORTED_ENCODERS = [
    "None",
    "GCN",
    "GAT",
    "RGCN"
]

# Builtin KGATE decoders
SUPPORTED_DECODERS = [
    "TransE",
    "TransH",
    "TransR",
    "TransD",
    "TorusE",
    "RotatE",
    "RESCAL",
    "DistMult",
    "ComplEx",
    "ConvKB",
    "ConvE"
]

SUPPORTED_LOSSES = [
    "Margin",
    "BCE"
]

# Builtin KGATE regularizer functions (see `kgate.regularizers.REGULARIZER_FUNCTIONS`)
SUPPORTED_REGULARIZERS = [
    "L1",
    "L2"
]

# Which parameters a regularizer can be applied to (see `kgate.modules.initialize_regularizer`)
SUPPORTED_REGULARIZER_PARAMS = [
    "node",
    "edge",
    "all"
]

# Builtin KGATE normalizer functions (see `kgate.normalizers.NORMALIZER_FUNCTIONS`)
SUPPORTED_NORMALIZERS = [
    "L1",
    "L2"
]

# Which embeddings a normalizer can be applied to (see `kgate.modules.initialize_normalizer`)
SUPPORTED_NORMALIZER_PARAMS = [
    "node",
    "edge",
    "all"
]

# Builtin KGATE negative samplers
SUPPORTED_SAMPLERS = [
    "Positional",
    "Uniform",
    "Bernoulli",
    "Mixed"
]
