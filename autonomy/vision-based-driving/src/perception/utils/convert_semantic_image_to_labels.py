import numpy as np
from metadrive.constants import Semantics
from perception.types.semantic_class import SemanticClass

CLASS_COLORS = {
    SemanticClass.ROAD: [Semantics.ROAD.color, Semantics.CROSSWALK.color],
    SemanticClass.LANE_LINE: [Semantics.LANE_LINE.color],
    SemanticClass.VEHICLE: [
        Semantics.CAR.color,
        Semantics.TRUCK.color,
        Semantics.BUS.color,
    ],
}


def convert_semantic_image_to_labels(semantic_image: np.ndarray) -> np.ndarray:
    """Turn the simulator's color-coded image into one class number per pixel."""
    labels = np.full(semantic_image.shape[:2], SemanticClass.BACKGROUND, dtype=np.uint8)
    for semantic_class, colors in CLASS_COLORS.items():
        for color in colors:
            labels[(semantic_image == color).all(axis=-1)] = semantic_class
    return labels
