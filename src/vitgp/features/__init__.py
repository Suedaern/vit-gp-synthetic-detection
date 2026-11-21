"""Frozen ViT feature extraction (PHASE 3).

* ``checkpoint`` pinned checkpoint download and provenance (file hashes vs. upstream)
* ``model``      frozen encoder, checkpoint processor verification, CLS representation
* ``cache``      sharded, resumable, hash-verified embedding cache (train / restricted test)
* ``commands``   ``vitgp features ...`` CLI handlers

PyTorch and Transformers are imported lazily so that the rest of the package
works without them.
"""
