from pathlib import Path

import torch
from perception.networks.segmentation_network import SegmentationNetwork
from perception.utils.get_device import get_device


def load_segmentation_network(network_path: Path) -> SegmentationNetwork:
    device = get_device()
    network = SegmentationNetwork().to(device)
    network.load_state_dict(
        torch.load(network_path, map_location=device, weights_only=True),
    )
    return network.eval()
