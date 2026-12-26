from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class SegmentationDataset:
    images: np.ndarray  # (count, height, width, 3), 0 to 255
    labels: np.ndarray  # (count, height, width), a SemanticClass per pixel
