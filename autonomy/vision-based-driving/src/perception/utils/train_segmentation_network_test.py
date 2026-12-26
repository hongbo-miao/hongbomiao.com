import numpy as np
import torch
from perception.types.segmentation_dataset import SegmentationDataset
from perception.types.semantic_class import SemanticClass
from perception.types.training_config import TrainingConfig
from perception.utils.train_segmentation_network import (
    evaluate_segmentation_network,
    train_segmentation_network,
)


def create_striped_dataset(seed: int) -> SegmentationDataset:
    """Create gray roads with one white line at a random place."""
    random_generator = np.random.default_rng(seed)
    images = np.full((32, 16, 32, 3), 90, dtype=np.uint8)
    labels = np.full((32, 16, 32), SemanticClass.ROAD, dtype=np.uint8)
    for index, column in enumerate(random_generator.integers(0, 29, size=32)):
        images[index, :, column : column + 3] = 255
        labels[index, :, column : column + 3] = SemanticClass.LANE_LINE
    return SegmentationDataset(images=images, labels=labels)


class TestTrainSegmentationNetwork:
    def test_learns_to_find_a_line(self) -> None:
        config = TrainingConfig(epoch_count=10, batch_size=8)
        device = torch.device("cpu")
        validation_dataset = create_striped_dataset(seed=1)

        network = train_segmentation_network(
            create_striped_dataset(seed=0),
            validation_dataset,
            config,
            device,
        )
        scores = evaluate_segmentation_network(
            network,
            validation_dataset,
            config,
            device,
        )

        assert scores[SemanticClass.LANE_LINE] > 0.9
