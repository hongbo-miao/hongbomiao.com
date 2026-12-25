import logging
import os
import time
from collections.abc import Callable
from functools import partial
from pathlib import Path

import torch
from compression import zstd
from huggingface_hub import hf_hub_download
from safetensors import safe_open
from safetensors.torch import load_file, save_file
from zipnn import ZipNN
from zipnn.util_safetensors import (
    build_compressed_tensor_info,
    get_compressed_tensors_metadata,
    set_compressed_tensors_metadata,
)

logger = logging.getLogger(__name__)

# The weights are BF16, 269 MB
MODEL_ID = "HuggingFaceTB/SmolLM2-135M"
ZSTD_LEVELS = range(1, 23)
SUPPORTED_DTYPES = (torch.bfloat16, torch.float16, torch.float32)


def compress_with_zipnn(weights_path: Path, compressed_path: Path) -> None:
    tensors = load_file(weights_path)
    compressed_tensor_infos = {}
    for name, tensor in tensors.items():
        if tensor.dtype not in SUPPORTED_DTYPES:
            continue
        # ZipNN overwrites its input, so give it a copy
        compressed = ZipNN(input_format="torch").compress(tensor.clone())
        if len(compressed) < tensor.nbytes:
            compressed_tensor_infos[name] = build_compressed_tensor_info(tensor)
            tensors[name] = torch.frombuffer(bytearray(compressed), dtype=torch.uint8)

    # ZipNN skips its own metadata when this starts empty, and the file cannot be restored
    metadata = {"format": "pt"}
    set_compressed_tensors_metadata(compressed_tensor_infos, metadata)
    save_file(tensors, compressed_path, metadata)


def restore_with_zipnn(compressed_path: Path, restored_path: Path) -> None:
    with safe_open(compressed_path, framework="pt") as file:
        compressed_tensor_infos = get_compressed_tensors_metadata(file.metadata())
    tensors = load_file(compressed_path)
    for name in compressed_tensor_infos:
        tensors[name] = ZipNN(input_format="torch").decompress(tensors[name].numpy())
    save_file(tensors, restored_path, {"format": "pt"})


def compress_with_zstd(weights_path: Path, compressed_path: Path, level: int) -> None:
    options = {
        int(zstd.CompressionParameter.compression_level): level,
        int(zstd.CompressionParameter.nb_workers): os.cpu_count() or 1,
    }
    compressed_path.write_bytes(
        zstd.compress(weights_path.read_bytes(), options=options),
    )


def restore_with_zstd(compressed_path: Path, restored_path: Path) -> None:
    restored_path.write_bytes(zstd.decompress(compressed_path.read_bytes()))


def are_weights_identical(weights_path: Path, restored_path: Path) -> bool:
    original = load_file(weights_path)
    restored = load_file(restored_path)
    # Compare raw bytes, because NaN is not equal to itself and -0.0 is equal to 0.0
    return original.keys() == restored.keys() and all(
        tensor.dtype == restored[name].dtype
        and tensor.shape == restored[name].shape
        and torch.equal(
            tensor.reshape(-1).view(torch.uint8),
            restored[name].reshape(-1).view(torch.uint8),
        )
        for name, tensor in original.items()
    )


def measure_seconds(function: Callable[[Path, Path], None], *paths: Path) -> float:
    start_time = time.perf_counter()
    function(*paths)
    return time.perf_counter() - start_time


def main() -> None:
    output_path = Path("output")
    output_path.mkdir(parents=True, exist_ok=True)
    weights_path = Path(hf_hub_download(MODEL_ID, "model.safetensors"))
    original_size = weights_path.stat().st_size
    logger.info(f"{MODEL_ID}: {original_size / 1e6:.1f} MB")

    compressed_path = output_path / "compressed"
    restored_path = output_path / "restored.safetensors"
    zstd_methods = [
        (
            f"zstd level {level}",
            partial(compress_with_zstd, level=level),
            restore_with_zstd,
        )
        for level in ZSTD_LEVELS
    ]
    for name, compress, restore in [
        ("ZipNN", compress_with_zipnn, restore_with_zipnn),
        *zstd_methods,
    ]:
        compress_seconds = measure_seconds(compress, weights_path, compressed_path)
        restore_seconds = measure_seconds(restore, compressed_path, restored_path)
        compressed_size = compressed_path.stat().st_size
        logger.info(
            f"{name}: {compressed_size / 1e6:.1f} MB "
            f"({1 - compressed_size / original_size:.1%} smaller), "
            f"compress {compress_seconds:.2f} s, restore {restore_seconds:.2f} s, "
            f"identical: {are_weights_identical(weights_path, restored_path)}",
        )


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(message)s",
    )
    main()
