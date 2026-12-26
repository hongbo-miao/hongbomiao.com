import logging

import torch
from perception.networks.segmentation_network import SegmentationNetwork
from perception.types.segmentation_dataset import SegmentationDataset
from perception.types.semantic_class import SemanticClass
from perception.types.training_config import TrainingConfig
from perception.utils.calculate_intersection_over_union import (
    calculate_intersection_over_union,
)
from torch import nn

logger = logging.getLogger(__name__)


def train_segmentation_network(
    training_dataset: SegmentationDataset,
    validation_dataset: SegmentationDataset,
    config: TrainingConfig,
    device: torch.device,
) -> SegmentationNetwork:
    """Teach the network to name the class of each pixel."""
    torch.manual_seed(config.seed)
    images = torch.from_numpy(training_dataset.images).permute(0, 3, 1, 2)
    labels = torch.from_numpy(training_dataset.labels).long()
    network = SegmentationNetwork().to(device)
    optimizer = torch.optim.AdamW(
        network.parameters(),
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
    )
    batch_count = len(images) // config.batch_size
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=config.learning_rate,
        total_steps=config.epoch_count * batch_count,
    )
    loss_function = nn.CrossEntropyLoss(
        torch.tensor(config.class_weights, device=device),
    )

    for epoch in range(config.epoch_count):
        network.train()
        total_loss = 0.0
        indexes = torch.randperm(len(images))[: batch_count * config.batch_size]
        for batch_indexes in indexes.split(config.batch_size):
            batch_images, batch_labels = augment_batch(
                images[batch_indexes].to(device).float() / 255,
                labels[batch_indexes].to(device),
            )
            loss = loss_function(network(batch_images), batch_labels)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            scheduler.step()
            total_loss += loss.item()
        scores = evaluate_segmentation_network(
            network,
            validation_dataset,
            config,
            device,
        )
        score_text = ", ".join(
            f"{semantic_class.name.lower()} {score:.3f}"
            for semantic_class, score in zip(SemanticClass, scores, strict=True)
        )
        logger.info(
            f"Epoch {epoch + 1}/{config.epoch_count}: loss {total_loss / batch_count:.4f}, "
            f"IoU {score_text}",
        )
    return network


def augment_batch(
    images: torch.Tensor,
    labels: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Mirror half of the batches and change the brightness of each image."""
    if torch.rand(1).item() < 0.5:
        images = images.flip(-1)
        labels = labels.flip(-1)
    brightness = torch.empty(len(images), 1, 1, 1, device=images.device).uniform_(
        0.7,
        1.3,
    )
    return (images * brightness).clamp(0, 1), labels


@torch.inference_mode()
def evaluate_segmentation_network(
    network: SegmentationNetwork,
    dataset: SegmentationDataset,
    config: TrainingConfig,
    device: torch.device,
) -> list[float]:
    network.eval()
    predictions = [
        network(images.to(device).permute(0, 3, 1, 2).float() / 255).argmax(dim=1).cpu()
        for images in torch.from_numpy(dataset.images).split(config.batch_size)
    ]
    return calculate_intersection_over_union(
        torch.cat(predictions),
        torch.from_numpy(dataset.labels),
    )
