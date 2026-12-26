import numpy as np
import torch
from perception.networks.segmentation_network import SegmentationNetwork


@torch.inference_mode()
def segment_image(network: SegmentationNetwork, image: np.ndarray) -> np.ndarray:
    """Return one class number per pixel."""
    device = next(network.parameters()).device
    images = torch.from_numpy(image).to(device).permute(2, 0, 1)[None].float() / 255
    return network(images)[0].argmax(dim=0).byte().cpu().numpy()
