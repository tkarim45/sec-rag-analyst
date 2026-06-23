import os

# Force the torch-only path in transformers. Without this, an environment that also has
# Keras 3 / TensorFlow installed makes transformers try its TF backend and crash on import
# (tf_keras / Keras-3 incompatibility) when sentence-transformers loads.
os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("TRANSFORMERS_NO_ADVISORY_WARNINGS", "1")
