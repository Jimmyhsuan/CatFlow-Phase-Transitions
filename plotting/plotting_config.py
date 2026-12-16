"""Selection only. Inference writes under data/generated. Empty tuples mean all."""
MODELS = ('ising', 'potts')
MODEL_TAGS = ()
VERSIONS = ()
FIT_SIZES = ()            # empty selects available L <= training L
RUN_FIXED_L = True
RUN_DM = True
ISING_BOOTSTRAPS = 500
