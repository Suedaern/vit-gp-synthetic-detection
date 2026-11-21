"""CIFAKE data engineering (PHASE 2).

Responsibilities are split across modules:

* ``layout``      project paths for raw data and derived artifacts
* ``archive``     safe zip inspection and extraction
* ``acquire``     Kaggle API / manual archive acquisition and its manifest
* ``discovery``   dataset-root discovery and file enumeration
* ``images``      per-image decoding, hashing, perceptual hash, statistics
* ``validation``  mechanical split-integrity validation
* ``index``       deterministic train index (test index only via ``restricted``)
* ``restricted``  guarded access to the official test index, with an access ledger
* ``neardup``     exact Hamming-distance search over 64-bit perceptual hashes
* ``audit``       training-only exploratory audit
* ``integrity``   predefined, count-only train/test overlap check
* ``folds``       stratified K-fold assignment over the training split
* ``manifest``    versioned, hash-verified artifact manifests
* ``commands``    CLI handlers (``vitgp data ...``)
"""
