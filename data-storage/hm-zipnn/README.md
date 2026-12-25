# ZipNN

Compresses real model weights with [ZipNN](https://github.com/zipnn/zipnn), restores them byte for byte, and compares it with [Zstandard (zstd)](https://github.com/facebook/zstd) at every level from 1 to 22.

## Results

- **ZipNN saves the most space.** It shrinks 269.1 MB to 179.4 MB, 33.3% smaller. No zstd level comes close: the best, level 18, saves 24.3% and takes about 44 times as long to compress.
- **ZipNN restores the fastest**, at least 3 times as fast as any zstd level. Only zstd levels 1 to 3 compress faster.
- **The highest zstd levels are not the smallest.** Level 22 takes almost 7 minutes and saves 22.9%, less than level 18.
- **For long-term backups, zstd is the safer choice.** ZipNN 0.5.4 crashes on import on Arm Linux, and does not work with PyTorch 2.16.

| | Size | Saved | Compress | Restore |
| --- | --- | --- | --- | --- |
| No compression | 269.1 MB | | | |
| **ZipNN** | **179.4 MB** | **33.3%** | 0.96 s | **0.18 s** |
| zstd, level 1 | 210.5 MB | 21.8% | 0.39 s | 0.59 s |
| zstd, level 2 | 210.5 MB | 21.8% | 0.41 s | 0.57 s |
| zstd, level 3 (default) | 210.5 MB | 21.8% | 0.48 s | 0.56 s |
| zstd, level 4 | 210.7 MB | 21.7% | 1.04 s | 0.59 s |
| zstd, level 5 | 210.1 MB | 21.9% | 1.37 s | 0.62 s |
| zstd, level 6 | 210.1 MB | 21.9% | 1.30 s | 0.62 s |
| zstd, level 7 | 209.5 MB | 22.1% | 1.80 s | 0.65 s |
| zstd, level 8 | 209.5 MB | 22.1% | 1.79 s | 0.65 s |
| zstd, level 9 | 208.5 MB | 22.5% | 1.88 s | 0.73 s |
| zstd, level 10 | 206.6 MB | 23.2% | 4.02 s | 0.88 s |
| zstd, level 11 | 206.5 MB | 23.2% | 4.33 s | 0.90 s |
| zstd, level 12 | 206.2 MB | 23.3% | 6.11 s | 0.80 s |
| zstd, level 13 | 207.0 MB | 23.1% | 16.38 s | 0.81 s |
| zstd, level 14 | 206.7 MB | 23.2% | 14.17 s | 0.80 s |
| zstd, level 15 | 206.2 MB | 23.4% | 14.57 s | 0.91 s |
| zstd, level 16 | 210.4 MB | 21.8% | 23.85 s | 0.60 s |
| zstd, level 17 | 205.3 MB | 23.7% | 40.31 s | 0.78 s |
| zstd, level 18 | 203.7 MB | 24.3% | 42.45 s | 1.26 s |
| zstd, level 19 | 203.8 MB | 24.3% | 51.63 s | 1.15 s |
| zstd, level 20 | 203.8 MB | 24.2% | 147.43 s | 0.98 s |
| zstd, level 21 | 207.4 MB | 22.9% | 305.88 s | 0.85 s |
| zstd, level 22 | 207.4 MB | 22.9% | 398.01 s | 0.86 s |

## Setup

- **Data:** the weights of [SmolLM2-135M](https://huggingface.co/HuggingFaceTB/SmolLM2-135M), in BF16.
- **Hardware:** 4 Intel Xeon vCPUs (x86, exact model not reported), 16 GB of memory, no GPU, Ubuntu 24.04.
- **Measurement:** one run per row, including reading and writing files, with ZipNN 0.5.4 and zstd 1.6.0. ZipNN has no compression levels.
- **Limits:** this is one small model on one machine, so other models and machines will differ.

## Run

```sh
just install-dependencies
just dev
```

`just dev` runs ZipNN and zstd levels 1 to 22, and takes about 20 minutes.
