class EpisodeOverError(Exception):
    pass


class RobotError(Exception):
    pass


class NotExecutedError(RobotError):
    """Nothing moved; cells know it as NotExecuted."""


class NotFoundError(Exception):
    """Cells know it as NotFound."""


class FinishSignal(Exception):  # noqa: N818 - a control-flow signal, not an error
    """Stops the rest of a cell after finish()."""
