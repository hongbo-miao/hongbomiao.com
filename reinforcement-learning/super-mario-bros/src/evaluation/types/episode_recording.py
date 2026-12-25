from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class EpisodeRecording:
    frames: list[np.ndarray]
    distance: int
    is_cleared: bool
