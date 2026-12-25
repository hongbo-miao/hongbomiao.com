# ZipNN

Compresses real model weights with [ZipNN](https://github.com/zipnn/zipnn), restores them byte for byte, and compares it with [Zstandard (zstd)](https://github.com/facebook/zstd).

## Results

- **ZipNN saves the most space.** It shrinks 269.1 MB to 179.4 MB, 33.3% smaller. The best zstd level tested, 19, saves 24.3% and takes about 55 times as long to compress.
- **ZipNN restores the fastest**, about 3 times as fast as zstd. Only zstd levels 1 and 3 compress faster.
- **Higher zstd levels barely help.** Level 19 saves 2.5 points more than level 3, and takes about 110 times as long.
- **For long-term backups, zstd is the safer choice.** ZipNN 0.5.4 crashes on import on Arm Linux, and does not work with PyTorch 2.16.

| | Size | Saved | Compress | Restore |
| --- | --- | --- | --- | --- |
| No compression | 269.1 MB | | | |
| zstd, level 1 | 210.5 MB | 21.8% | 0.39 s | 0.57 s |
| zstd, level 3 (default) | 210.5 MB | 21.8% | 0.43 s | 0.56 s |
| zstd, level 9 | 208.5 MB | 22.5% | 1.52 s | 0.69 s |
| zstd, level 19 | 203.8 MB | 24.3% | 47.74 s | 1.13 s |
| **ZipNN** | **179.4 MB** | **33.3%** | 0.85 s | **0.18 s** |

## Setup

- **Data:** the weights of [SmolLM2-135M](https://huggingface.co/HuggingFaceTB/SmolLM2-135M), in BF16.
- **Hardware:** cloud virtual machine with 4 Intel Xeon vCPUs (x86, exact model not reported), 16 GB of memory and no GPU, running Ubuntu 24.04.
- **Measurement:** best of 3 runs, including reading and writing files. Compression at level 19 ran once.
- **Limits:** this is one small model on one machine, so other models and machines will differ.

## Run

```sh
just install-dependencies
just dev
```

`just dev` compares ZipNN with zstd at level 3.
