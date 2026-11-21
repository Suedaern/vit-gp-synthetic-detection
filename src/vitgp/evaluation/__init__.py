"""Training-only evaluation framework (PHASE 4).

* ``metrics``    centralised binary metrics (positive class FAKE = 1)
* ``models``     baseline model registry (MLP, Random Forest, Linear SVM, RBF SVM pilot)
* ``search``     version-controlled search spaces and reproducible candidates
* ``splits``     outer folds (Protocol A / C) and inner folds from outer training partitions
* ``nested``     nested cross-validation core (selection separated from estimation)
* ``experiment`` experiment configuration, unit planning, resumable result store
* ``worker``     isolated subprocess executing one evaluation unit
* ``commands``   ``vitgp eval ...`` CLI

The official test split is never accessed by this package (enforced by a source-scan test).
The same interfaces are intended for the GP classifier in PHASE 5.
"""
