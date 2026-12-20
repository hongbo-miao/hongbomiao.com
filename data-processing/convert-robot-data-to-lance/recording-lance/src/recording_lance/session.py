"""
The conversion flow every converter shares.

A converter only reads its format and reports what it finds through a SessionContext.
Session IDs, episode IDs, skipping existing sessions, and writing the session row last
all happen here, so every format follows the same rules.
"""

import logging
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from recording_lance.schemas import make_episode_id
from recording_lance.writer import (
    Episode,
    RecordingLanceWriter,
    Session,
    Signal,
    VideoWriter,
)

logger = logging.getLogger(__name__)

# Formats without episode boundaries (MCAP, RRD) store each file as this one episode
SINGLE_EPISODE_INDEX = 0


@dataclass(frozen=True)
class SessionDetails:
    """What a converter learned about the session while reading it."""

    recording_id: str | None = None
    platform_type: str | None = None
    frame_rate_hz: float | None = None
    start_timestamp_ns: int | None = None
    end_timestamp_ns: int | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


class SessionContext:
    """Write one session's episodes, signals, samples and videos."""

    def __init__(self, writer: RecordingLanceWriter, session_id: str) -> None:
        self._writer = writer
        self.session_id = session_id
        self._episodes: set[int] = set()
        self._signals: set[str] = set()
        self._cameras: set[str] = set()

    @property
    def episode_count(self) -> int:
        return len(self._episodes)

    @property
    def signal_count(self) -> int:
        return len(self._signals)

    @property
    def camera_count(self) -> int:
        return len(self._cameras)

    def episode_id(self, episode_index: int) -> str:
        return make_episode_id(self.session_id, episode_index)

    def write_episode(
        self,
        episode_index: int,
        task: str | None = None,
        start_timestamp_ns: int | None = None,
        end_timestamp_ns: int | None = None,
        frame_count: int | None = None,
    ) -> None:
        self._episodes.add(episode_index)
        self._writer.write_episode(
            Episode(
                episode_id=self.episode_id(episode_index),
                session_id=self.session_id,
                episode_index=episode_index,
                task=task,
                start_timestamp_ns=start_timestamp_ns,
                end_timestamp_ns=end_timestamp_ns,
                frame_count=frame_count,
            ),
        )

    def write_signal(
        self,
        signal: str,
        source_message_type: str | None = None,
        value_names: list[str] | None = None,
    ) -> None:
        self._signals.add(signal)
        self._writer.write_signal(
            Signal(
                session_id=self.session_id,
                signal=signal,
                source_message_type=source_message_type,
                value_names=value_names,
            ),
        )

    def write_timeseries(
        self,
        episode_index: int,
        signal: str,
        timestamp_ns: Sequence[int] | np.ndarray,
        values: Sequence[Sequence[float]] | np.ndarray,
        source_frame_index: Sequence[int] | np.ndarray | None = None,
    ) -> None:
        self._writer.write_timeseries(
            self.session_id,
            self.episode_id(episode_index),
            signal,
            timestamp_ns,
            values,
            source_frame_index=source_frame_index,
        )

    def open_video(self, episode_index: int, camera: str) -> VideoWriter:
        self._cameras.add(camera)
        return self._writer.open_video(
            self.session_id,
            self.episode_id(episode_index),
            camera,
        )


def default_session_id(input_path: Path) -> str:
    """Use a directory's name or a file's name without its extension."""
    return input_path.name if input_path.is_dir() else input_path.stem


def convert_session(
    writer: RecordingLanceWriter,
    source_format: str,
    input_path: Path,
    read: Callable[[SessionContext], SessionDetails],
    session_id: str | None = None,
    origin: str | None = None,
    platform_id: str | None = None,
) -> str | None:
    """
    Convert one input into one session.

    Returns the session ID, or None when the session already exists and was skipped.
    """
    session_id = session_id or default_session_id(input_path)
    if writer.has_session(session_id):
        logger.warning(
            f"Session {session_id} already exists in {writer.output_dir}, skipping",
        )
        return None

    writer.remove_incomplete_session(session_id)
    context = SessionContext(writer, session_id)
    details = read(context)
    # The session row goes last, so a session only exists once all its data is written
    writer.write_session(
        Session(
            session_id=session_id,
            source_format=source_format,
            source_uri=str(input_path.resolve()),
            origin=origin,
            platform_id=platform_id,
            platform_type=details.platform_type,
            recording_id=details.recording_id,
            frame_rate_hz=details.frame_rate_hz,
            start_timestamp_ns=details.start_timestamp_ns,
            end_timestamp_ns=details.end_timestamp_ns,
            metadata=details.metadata,
        ),
    )
    writer.flush()
    logger.info(
        f"Converted {input_path} into session {session_id}: "
        f"{context.episode_count} episodes, {context.signal_count} signals, "
        f"{context.camera_count} cameras",
    )
    return session_id
