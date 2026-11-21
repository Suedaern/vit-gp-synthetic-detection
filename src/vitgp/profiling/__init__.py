"""Resource profiling (PHASE 4).

* ``ProcessTreeMonitor`` samples the RSS of a process and all its descendants.
* ``thread_configuration`` records BLAS/OpenMP pools and thread environment variables.
* ``ResourceMonitor`` (in ``vitgp.utils.resources``) measures the current process.

Measurement definitions and limitations are documented in ``docs/evaluation.md``.
"""

from vitgp.profiling.monitor import ProcessTreeMonitor, thread_configuration

__all__ = ["ProcessTreeMonitor", "thread_configuration"]
