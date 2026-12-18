from collections.abc import Iterable
from pathlib import Path

import av
import numpy as np
import onnxruntime
from huggingface_hub import hf_hub_download
from PIL import Image

MODEL_REPOSITORY_ID = "onnx-community/dinov2-small"
MODEL_REVISION = "8b1f705a3a7f6f062f6bdd21986c1583d3ef105d"
EMBEDDING_DIMENSION = 384
IMAGE_SIZE = 224
RESIZE_SHORTER_SIDE = 256
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
BATCH_SIZE = 32


def preprocess(image: Image.Image) -> np.ndarray:
    """Resize, center crop and normalize like the DINOv2 image processor; returns (3, 224, 224)."""
    width, height = image.size
    scale = RESIZE_SHORTER_SIDE / min(width, height)
    image = image.convert("RGB").resize(
        (round(width * scale), round(height * scale)),
        Image.Resampling.BICUBIC,
    )
    left = (image.width - IMAGE_SIZE) // 2
    top = (image.height - IMAGE_SIZE) // 2
    image = image.crop((left, top, left + IMAGE_SIZE, top + IMAGE_SIZE))
    pixels = np.asarray(image, dtype=np.float32) / 255.0
    return ((pixels - IMAGENET_MEAN) / IMAGENET_STD).transpose(2, 0, 1)


def decode_frames_at(
    video_path: Path,
    times_s: Iterable[float],
) -> dict[float, Image.Image]:
    """Decode the frame shown at each requested time (seconds from the start of the file)."""
    wanted = sorted(set(times_s))
    found: dict[float, Image.Image] = {}
    if not wanted:
        return found
    with av.open(str(video_path)) as container:
        stream = container.streams.video[0]
        position = 0
        previous = None
        for frame in container.decode(stream):
            # A frame is shown from its own time until the next frame's time
            while position < len(wanted) and frame.time > wanted[position] + 1e-6:
                found[wanted[position]] = (previous or frame).to_image()
                position += 1
            if position == len(wanted):
                break
            previous = frame
        while position < len(wanted) and previous is not None:
            found[wanted[position]] = previous.to_image()
            position += 1
    return found


class Embedder:
    def __init__(self) -> None:
        model_path = hf_hub_download(
            MODEL_REPOSITORY_ID,
            "onnx/model.onnx",
            revision=MODEL_REVISION,
        )
        self.session = onnxruntime.InferenceSession(
            model_path,
            providers=["CPUExecutionProvider"],
        )
        self.input_name = self.session.get_inputs()[0].name

    def embed(self, images: list[Image.Image]) -> np.ndarray:
        """Return L2-normalized CLS embeddings, shape (len(images), 384)."""
        batches = []
        for start in range(0, len(images), BATCH_SIZE):
            pixels = np.stack(
                [preprocess(image) for image in images[start : start + BATCH_SIZE]],
            )
            hidden = self.session.run(None, {self.input_name: pixels})[0]
            batches.append(hidden[:, 0, :])
        if not batches:
            return np.zeros((0, EMBEDDING_DIMENSION), dtype=np.float32)
        return normalize(np.concatenate(batches).astype(np.float32))


def normalize(vectors: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(vectors, axis=-1, keepdims=True)
    return vectors / np.maximum(norms, 1e-12)
