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
    "BCE",
    "Logistic",
    "Reconstruction",
    "SelfAdversarial"
]

# Builtin KGATE constraint functions (see `kgate.regularizers.CONSTRAINT_FUNCTIONS`)
SUPPORTED_CONSTRAINTS = [
    "L1",
    "L2",
    "L1_max",
    "L2_max",
    "unit_modulus"
]

# Former name of SUPPORTED_CONSTRAINTS, kept for compatibility
SUPPORTED_REGULARIZERS = SUPPORTED_CONSTRAINTS

# Builtin KGATE penalties (see `kgate.regularizers.PENALTY_ORDERS`)
SUPPORTED_PENALTIES = [
    "L2",
    "N3",
    "Lp"
]

# Which parameters a constraint or penalty can be applied to (see `kgate.modules.initialize_regularizer`)
# Targets can be combined with "+" (e.g. "node+decoder"); "all" is node, edge and decoder
# (see `kgate.normalizers.resolve_parameter_targets`)
SUPPORTED_REGULARIZER_PARAMS = [
    "node",
    "edge",
    "all",
    "decoder"
]

# Builtin KGATE normalizer functions (see `kgate.normalizers.NORMALIZER_FUNCTIONS`)
SUPPORTED_NORMALIZERS = [
    "L1",
    "L2",
    "L1_max",
    "L2_max",
    "unit_modulus"
]

# Which embeddings a normalizer can be applied to (see `kgate.modules.initialize_normalizer`)
SUPPORTED_NORMALIZER_PARAMS = [
    "node",
    "edge",
    "all",
    "decoder"
]

# Builtin KGATE negative samplers
SUPPORTED_SAMPLERS = [
    "Positional",
    "Uniform",
    "Bernoulli",
    "Mixed"
]
