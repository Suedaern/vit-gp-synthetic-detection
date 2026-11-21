"""Domain-specific exception hierarchy.

All errors raised deliberately by vitgp derive from :class:`VitgpError`, so the
CLI can map them to actionable messages and exit codes without catching
unrelated programming errors.
"""


class VitgpError(Exception):
    """Base class for all deliberate vitgp errors."""


class ConfigError(VitgpError):
    """Configuration file missing, malformed, or failing schema validation."""


class IntegrityError(VitgpError):
    """An artifact is missing, corrupted, or does not match its recorded digest."""


class RunStateError(VitgpError):
    """An operation is not allowed in the current run lifecycle state."""


class ResourceError(VitgpError):
    """Requested resources exceed configured limits or available hardware."""


class DataError(VitgpError):
    """Dataset acquisition, layout or artifact problem."""


class UnsafeArchiveError(DataError):
    """An archive contains entries that cannot be extracted safely."""


class AcquisitionError(DataError):
    """Dataset acquisition cannot proceed (missing credentials, tool, disk space, conflict)."""


class ValidationFailedError(DataError):
    """Dataset validation found fatal problems."""


class TestDataAccessError(VitgpError):
    """The official test partition was requested outside an approved purpose."""

    __test__ = False  # tell pytest this is not a test class
