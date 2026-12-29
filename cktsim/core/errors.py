"""Errors a user can act on; the message is shown as it is."""


class SimulationError(ValueError):
    pass


class Cancelled(Exception):
    """The user stopped the run."""
