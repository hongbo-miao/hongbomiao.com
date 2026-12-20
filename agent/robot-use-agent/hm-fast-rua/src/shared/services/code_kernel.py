"""Runs the model's `python` cells in a persistent session. In-process `exec`: NOT a sandbox."""

import ast
import contextlib
import io
import math
import traceback
from typing import Any

import numpy as np
from shared.services.robot import Robot
from shared.types.cell_result import CellResult
from shared.types.errors import (
    EpisodeOverError,
    FinishSignal,
    NotExecutedError,
    NotFoundError,
    RobotError,
)
from shared.types.robot_results import Picture


class CodeKernel:
    def __init__(self, robot: Robot) -> None:
        self.robot = robot
        self.finished: dict[str, str] | None = None
        self.namespace: dict[str, Any] = {
            "robot": robot,
            "np": np,
            "math": math,
            "finish": self.finish_from_cell,
            "RobotError": RobotError,
            "NotExecuted": NotExecutedError,
            "NotFound": NotFoundError,
        }

    def finish(self, status: str, summary: str) -> None:
        self.finished = {"status": status, "summary": summary}

    def finish_from_cell(self, status: str, summary: str) -> None:
        self.finish(status, summary)
        raise FinishSignal

    def run(self, code: str) -> CellResult:
        self.robot.pictures.clear()
        stdout = io.StringIO()
        with contextlib.redirect_stdout(stdout):
            try:
                value = self._execute(code)
                # Like a notebook, show a final expression's value.
                if value is not None and not isinstance(value, Picture):
                    print(value if isinstance(value, str) else repr(value))  # noqa: T201
            except (EpisodeOverError, FinishSignal):
                pass  # the episode loop adds the ending text
            except Exception as error:  # noqa: BLE001 - every error goes back to the model as text
                print(_format_error(error))  # noqa: T201
        pictures = [
            pair for picture in self.robot.pictures for pair in picture.attached
        ]
        return CellResult(stdout.getvalue().strip("\n") or "(no output)", pictures)

    def _execute(self, code: str) -> object:
        """Run the cell and return the value of its last line if that is an expression."""
        tree = ast.parse(code)
        last = tree.body[-1] if tree.body else None
        if isinstance(last, ast.Expr):
            tree.body.pop()
        exec(compile(tree, "<cell>", "exec"), self.namespace)  # noqa: S102 - running the model's cell is the point
        if not isinstance(last, ast.Expr):
            return None
        expression = compile(ast.Expression(last.value), "<cell>", "eval")
        return eval(expression, self.namespace)  # noqa: S307


def _format_error(error: Exception) -> str:
    names = {NotExecutedError: "NotExecuted", NotFoundError: "NotFound"}
    if isinstance(error, (RobotError, NotFoundError, ValueError)):
        return f"{names.get(type(error), type(error).__name__)}: {error}"
    cell_lines = [
        frame.lineno
        for frame in traceback.extract_tb(error.__traceback__)
        if frame.filename == "<cell>"
    ]
    where = f" (cell line {cell_lines[-1]})" if cell_lines else ""
    return f"{type(error).__name__}{where}: {error}"
