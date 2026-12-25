from dataclasses import dataclass


@dataclass(frozen=True)
class CompressionResult:
    size_mb: float
    ratio: float
    compress_mb_per_s: float
    decompress_mb_per_s: float
