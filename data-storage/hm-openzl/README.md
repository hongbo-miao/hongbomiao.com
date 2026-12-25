# OpenZL

Compresses a star catalog with [OpenZL](https://github.com/meta/openzl), restores it byte for byte, and compares it with [Zstandard (zstd)](https://github.com/facebook/zstd) at every level.

## Results

| Star catalog | No compression | zstd -3 (default) | zstd -22 | OpenZL -1 | OpenZL -6 (default) | OpenZL -7 |
| --- | --- | --- | --- | --- | --- | --- |
| Size | 7.25 MB | 5.53 MB | 5.00 MB | 4.08 MB | 3.99 MB | **2.36 MB** |
| Ratio | x1.00 | x1.31 | x1.45 | x1.78 | x1.82 | **x3.08** |
| Compression speed | - | 181 MB/s | 3 MB/s | **240 MB/s** | 97 MB/s | 35 MB/s |
| Decompression speed | - | **841 MB/s** | 774 MB/s | 779 MB/s | 796 MB/s | 745 MB/s |

The number after each name is the compression level: zstd's default (3) and highest (22), and OpenZL's lowest (1), default (6) and highest (7). Bold marks the best value in each row.

- **OpenZL -7 makes the smallest output**, less than half the size of zstd's, but it compresses slowest of the OpenZL levels.
- **OpenZL -1 is the fast option.** It compresses faster than zstd -3 and still makes a smaller output.
- **Layout explains only a little of the gap.** OpenZL gets each field separately, while zstd here gets the original records. With separate fields, zstd reaches up to x1.59.
- **OpenZL -7 is not always the smallest.** On 1,000,000 phone accelerometer records from [WISDM](https://archive.ics.uci.edu/dataset/507/wisdm+smartphone+and+smartwatch+activity+and+biometrics+dataset), a separate check that isn't in this code, level 7 reached x2.71 and level 6 reached x2.94. zstd reached x1.52 at level 3 and x1.66 at level 22.

## All Levels

### OpenZL

| Level | Size | Ratio | Compression speed | Decompression speed |
| --- | --- | --- | --- | --- |
| 1 | 4.08 MB | x1.78 | 240 MB/s | 779 MB/s |
| 2 | 4.07 MB | x1.78 | 200 MB/s | 807 MB/s |
| 3 | 4.07 MB | x1.78 | 191 MB/s | 835 MB/s |
| 4 | 3.99 MB | x1.82 | 107 MB/s | 788 MB/s |
| 5 | 3.99 MB | x1.82 | 104 MB/s | 775 MB/s |
| 6 (default) | 3.99 MB | x1.82 | 97 MB/s | 796 MB/s |
| 7 | 2.36 MB | x3.08 | 35 MB/s | 745 MB/s |

OpenZL accepts higher numbers, but its own levels stop at 7.

### zstd, Original Records

| Level | Size | Ratio | Compression speed | Decompression speed |
| --- | --- | --- | --- | --- |
| 1 | 6.25 MB | x1.16 | 395 MB/s | 943 MB/s |
| 2 | 5.80 MB | x1.25 | 319 MB/s | 903 MB/s |
| 3 (default) | 5.53 MB | x1.31 | 181 MB/s | 841 MB/s |
| 4 | 5.40 MB | x1.34 | 114 MB/s | 832 MB/s |
| 5 | 5.31 MB | x1.37 | 91 MB/s | 971 MB/s |
| 6 | 5.27 MB | x1.38 | 77 MB/s | 989 MB/s |
| 7 | 5.23 MB | x1.39 | 65 MB/s | 948 MB/s |
| 8 | 5.24 MB | x1.38 | 57 MB/s | 956 MB/s |
| 9 | 5.22 MB | x1.39 | 48 MB/s | 858 MB/s |
| 10 | 5.20 MB | x1.39 | 36 MB/s | 813 MB/s |
| 11 | 5.20 MB | x1.39 | 27 MB/s | 803 MB/s |
| 12 | 5.20 MB | x1.39 | 20 MB/s | 802 MB/s |
| 13 | 5.21 MB | x1.39 | 6 MB/s | 762 MB/s |
| 14 | 5.21 MB | x1.39 | 5 MB/s | 777 MB/s |
| 15 | 5.20 MB | x1.39 | 4 MB/s | 756 MB/s |
| 16 | 5.06 MB | x1.43 | 3 MB/s | 761 MB/s |
| 17 | 5.05 MB | x1.44 | 3 MB/s | 741 MB/s |
| 18 | 5.00 MB | x1.45 | 3 MB/s | 854 MB/s |
| 19 | 5.00 MB | x1.45 | 2 MB/s | 767 MB/s |
| 20 | 5.00 MB | x1.45 | 3 MB/s | 732 MB/s |
| 21 | 5.00 MB | x1.45 | 3 MB/s | 707 MB/s |
| 22 | 5.00 MB | x1.45 | 3 MB/s | 774 MB/s |

### zstd, Separate Fields

| Level | Size | Ratio | Compression speed | Decompression speed |
| --- | --- | --- | --- | --- |
| 1 | 5.25 MB | x1.38 | 420 MB/s | 802 MB/s |
| 2 | 5.09 MB | x1.42 | 382 MB/s | 779 MB/s |
| 3 (default) | 4.96 MB | x1.46 | 272 MB/s | 746 MB/s |
| 4 | 4.94 MB | x1.47 | 219 MB/s | 730 MB/s |
| 5 | 4.97 MB | x1.46 | 198 MB/s | 779 MB/s |
| 6 | 4.96 MB | x1.46 | 148 MB/s | 793 MB/s |
| 7 | 4.95 MB | x1.47 | 119 MB/s | 822 MB/s |
| 8 | 4.97 MB | x1.46 | 92 MB/s | 814 MB/s |
| 9 | 4.97 MB | x1.46 | 92 MB/s | 827 MB/s |
| 10 | 4.96 MB | x1.46 | 65 MB/s | 830 MB/s |
| 11 | 4.95 MB | x1.46 | 48 MB/s | 832 MB/s |
| 12 | 4.95 MB | x1.46 | 45 MB/s | 835 MB/s |
| 13 | 4.95 MB | x1.47 | 10 MB/s | 817 MB/s |
| 14 | 4.94 MB | x1.47 | 10 MB/s | 815 MB/s |
| 15 | 4.94 MB | x1.47 | 9 MB/s | 821 MB/s |
| 16 | 4.86 MB | x1.49 | 6 MB/s | 803 MB/s |
| 17 | 4.82 MB | x1.51 | 6 MB/s | 776 MB/s |
| 18 | 4.56 MB | x1.59 | 4 MB/s | 681 MB/s |
| 19 | 4.56 MB | x1.59 | 4 MB/s | 678 MB/s |
| 20 | 4.56 MB | x1.59 | 4 MB/s | 682 MB/s |
| 21 | 4.56 MB | x1.59 | 4 MB/s | 677 MB/s |
| 22 | 4.56 MB | x1.59 | 4 MB/s | 671 MB/s |

## Setup

- **Data:** the [SAO star catalog](https://sun.aei.polsl.pl/~sdeor/index.php?page=silesia) from the Silesia corpus, which OpenZL's authors also use. It has 258,997 stars of 28 bytes, with position, spectral type, brightness and motion.
- **Hardware:** cloud virtual machine with 4 Intel Xeon vCPUs (the exact model is hidden), 8 MB L2 cache, 16 GB RAM, Ubuntu 24.04. Compression uses one thread.
- **Measurement:** best of 3 runs with Python 3.15.3, OpenZL 0.3.0 and zstd 1.6.0. Speeds include splitting and rebuilding the records, and every run checks that the restored bytes match.
- **Limits:** other data will give different ratios. Small speed differences are noise.

## Run

```sh
just install-dependencies
just download-data
just dev
```

`just dev` runs every level and takes about 2 minutes.
