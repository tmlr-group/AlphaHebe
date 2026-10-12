"""Recoverable artifact proposal validation failures."""


class CandidateValidationError(ValueError):
    """A proposed mutation is invalid; the trusted parent remains usable.

    This excludes storage, execution and unresolved-dispatch failures, which must
    propagate rather than be treated as feedback for another proposal.
    """
