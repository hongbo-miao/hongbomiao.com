import threading
import time
from types import TracebackType
from typing import Self

from shared.services.board import Board
from shared.types.frame import Frame


class ScreenStream:
    """Capture the screen in the background and keep only the newest frame, so old frames never queue up."""

    def __init__(self, board: Board, frames_per_second: int) -> None:
        self._board = board
        self._frame_interval_s = 1 / frames_per_second
        self._latest_frame: Frame | None = None
        self._has_new_frame = threading.Condition()
        self._is_stopped = threading.Event()
        self._thread = threading.Thread(target=self._capture, daemon=True)

    def __enter__(self) -> Self:
        self._thread.start()
        return self

    def __exit__(
        self,
        exception_type: type[BaseException] | None,
        exception: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self._is_stopped.set()
        self._thread.join()

    def _capture(self) -> None:
        next_capture_at = time.perf_counter()
        while not self._is_stopped.is_set():
            captured_at = time.perf_counter()
            frame = Frame(image=self._board.draw(), captured_at=captured_at)
            with self._has_new_frame:
                self._latest_frame = frame
                self._has_new_frame.notify_all()
            next_capture_at = max(
                next_capture_at + self._frame_interval_s,
                time.perf_counter(),
            )
            self._is_stopped.wait(next_capture_at - time.perf_counter())

    def wait_for_frame_after(self, moment: float) -> Frame:
        with self._has_new_frame:
            while self._latest_frame is None or self._latest_frame.captured_at < moment:
                self._has_new_frame.wait()
            return self._latest_frame
