import torch
from perception.types.semantic_class import SemanticClass


def calculate_intersection_over_union(
    predictions: torch.Tensor,
    labels: torch.Tensor,
) -> list[float]:
    """
    Compare the predicted area of each class with its true area.

    1 is a perfect match. A class that is in neither one also counts as 1.
    """
    scores = []
    for semantic_class in SemanticClass:
        is_predicted = predictions == semantic_class
        is_true = labels == semantic_class
        union = (is_predicted | is_true).sum().item()
        intersection = (is_predicted & is_true).sum().item()
        scores.append(intersection / union if union else 1.0)
    return scores
