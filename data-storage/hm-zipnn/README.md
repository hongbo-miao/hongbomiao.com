# ZipNN Weight Compression

## Results

ZipNN made the weights of [SmolLM2-135M](https://huggingface.co/HuggingFaceTB/SmolLM2-135M) 33.3% smaller. The best zstd level tested, 19, saved 24.3% and took about 55 times as long to compress. Every restored file had byte-identical weights.

| | Size | Saved | Compress | Restore |
| --- | --- | --- | --- | --- |
| No compression | 269.1 MB | | | |
| zstd, level 1 | 210.5 MB | 21.8% | 0.39 s | 0.57 s |
| zstd, level 3 (default) | 210.5 MB | 21.8% | 0.43 s | 0.56 s |
| zstd, level 9 | 208.5 MB | 22.5% | 1.52 s | 0.69 s |
| zstd, level 19 | 203.8 MB | 24.3% | 47.74 s | 1.13 s |
| **ZipNN** | **179.4 MB** | **33.3%** | 0.85 s | **0.18 s** |

- **ZipNN is smaller and restores faster.** Only zstd levels 1 and 3 compress faster.
- **Higher zstd levels barely help.** Level 19 saves 2.5 points more than level 3, and takes about 110 times as long.
- **For long-term backups, zstd is the safer choice.** ZipNN 0.5.4 crashes on import on Arm Linux, and does not work with PyTorch 2.16.

## Setup

One BF16 model on a 4-core x86 Linux machine, so other models and machines will differ. Times include reading and writing files, and are the best of 3 runs, except compression at level 19, which ran once.

```sh
just install-dependencies
just dev
```

This compares ZipNN with zstd at level 3.
