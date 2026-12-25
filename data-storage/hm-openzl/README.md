# OpenZL

Compresses numeric telemetry with [OpenZL](https://github.com/meta/openzl), restores it byte for byte, and compares it with [Zstandard (zstd)](https://github.com/facebook/zstd) at every level.

## Results

| Telemetry | No compression | zstd -3 (default) | zstd -22 | OpenZL -1 | OpenZL -6 (default) | OpenZL -7 |
| --- | --- | --- | --- | --- | --- | --- |
| Size | 21.00 MB | 10.91 MB | 9.85 MB | 5.09 MB | 5.22 MB | **3.54 MB** |
| Ratio | x1.00 | x1.92 | x2.13 | x4.12 | x4.03 | **x5.92** |
| Compression speed | - | **219 MB/s** | 3 MB/s | 172 MB/s | 59 MB/s | 66 MB/s |
| Decompression speed | - | **956 MB/s** | 665 MB/s | 596 MB/s | 595 MB/s | 934 MB/s |

The number after each name is the compression level: zstd's default (3) and highest (22), and OpenZL's lowest (1), default (6) and highest (7). Bold marks the best value in each row.

- **OpenZL -7 makes the smallest output**, about a third of the size of zstd's.
- **OpenZL -1 is the fast option.** It compresses nearly as fast as zstd -3, with less than half the size. It also beats OpenZL's default, -6, on both size and compression speed.
- **Layout explains part of the gap.** OpenZL gets each field separately, while zstd here gets the original records. With separate fields, zstd reaches up to x2.99, still half of OpenZL -7's ratio.

## Real Data

Synthetic data favors OpenZL -7, so the same code was also run on two public datasets. These runs are not part of `just dev`.

| Ratio | zstd -3 (default) | zstd -22 | OpenZL -1 | OpenZL -6 (default) | OpenZL -7 |
| --- | --- | --- | --- | --- | --- |
| Synthetic telemetry (21.00 MB) | x1.92 | x2.13 | x4.12 | x4.03 | **x5.92** |
| [WISDM](https://archive.ics.uci.edu/dataset/507/wisdm+smartphone+and+smartwatch+activity+and+biometrics+dataset) phone accelerometer, first 1,000,000 records (23.00 MB) | x1.52 | x1.66 | x2.69 | **x2.94** | x2.71 |
| [SAO](https://sun.aei.polsl.pl/~sdeor/index.php?page=silesia) star catalog (7.25 MB) | x1.31 | x1.45 | x1.78 | x1.82 | **x3.08** |

- **OpenZL is smaller than zstd on all three**, but its lead is smaller on the two real datasets.
- **OpenZL -7 is not always the smallest.** On the WISDM data, the default level 6 beats it.

## All Levels

### OpenZL

| Level | Size | Ratio | Compression speed | Decompression speed |
| --- | --- | --- | --- | --- |
| 1 | 5.09 MB | x4.12 | 172 MB/s | 596 MB/s |
| 2 | 5.10 MB | x4.12 | 150 MB/s | 625 MB/s |
| 3 | 5.17 MB | x4.06 | 145 MB/s | 648 MB/s |
| 4 | 5.23 MB | x4.01 | 63 MB/s | 580 MB/s |
| 5 | 5.22 MB | x4.02 | 59 MB/s | 581 MB/s |
| 6 (default) | 5.22 MB | x4.03 | 59 MB/s | 595 MB/s |
| 7 | 3.54 MB | x5.92 | 66 MB/s | 934 MB/s |

OpenZL accepts higher numbers, but its own levels stop at 7. Trying 8 to 22 saved at most another 0.02 MB.

Level 7's jump in ratio and decompression speed comes from this data. Each value is close to the one before it, which level 7 exploits and lower levels mostly do not. With the same records in random order, the jump disappears: x1.74 at level 1 and x1.77 at level 7, with level 7 decompressing slower. Speeds include rebuilding the original records.

### zstd, Original Records

| Level | Size | Ratio | Compression speed | Decompression speed |
| --- | --- | --- | --- | --- |
| 1 | 11.38 MB | x1.84 | 361 MB/s | 852 MB/s |
| 2 | 10.81 MB | x1.94 | 357 MB/s | 937 MB/s |
| 3 (default) | 10.91 MB | x1.92 | 219 MB/s | 956 MB/s |
| 4 | 10.93 MB | x1.92 | 150 MB/s | 929 MB/s |
| 5 | 10.89 MB | x1.93 | 121 MB/s | 925 MB/s |
| 6 | 10.41 MB | x2.02 | 92 MB/s | 827 MB/s |
| 7 | 10.42 MB | x2.02 | 78 MB/s | 841 MB/s |
| 8 | 10.35 MB | x2.03 | 62 MB/s | 845 MB/s |
| 9 | 10.37 MB | x2.02 | 57 MB/s | 807 MB/s |
| 10 | 10.39 MB | x2.02 | 41 MB/s | 773 MB/s |
| 11 | 10.40 MB | x2.02 | 29 MB/s | 767 MB/s |
| 12 | 10.40 MB | x2.02 | 29 MB/s | 770 MB/s |
| 13 | 10.38 MB | x2.02 | 8 MB/s | 772 MB/s |
| 14 | 10.39 MB | x2.02 | 8 MB/s | 768 MB/s |
| 15 | 10.39 MB | x2.02 | 7 MB/s | 739 MB/s |
| 16 | 10.25 MB | x2.05 | 4 MB/s | 671 MB/s |
| 17 | 10.25 MB | x2.05 | 4 MB/s | 667 MB/s |
| 18 | 9.85 MB | x2.13 | 3 MB/s | 683 MB/s |
| 19 | 9.85 MB | x2.13 | 3 MB/s | 669 MB/s |
| 20 | 9.85 MB | x2.13 | 3 MB/s | 678 MB/s |
| 21 | 9.85 MB | x2.13 | 3 MB/s | 671 MB/s |
| 22 | 9.85 MB | x2.13 | 3 MB/s | 665 MB/s |

### zstd, Separate Fields

| Level | Size | Ratio | Compression speed | Decompression speed |
| --- | --- | --- | --- | --- |
| 1 | 9.95 MB | x2.11 | 390 MB/s | 806 MB/s |
| 2 | 8.95 MB | x2.35 | 363 MB/s | 715 MB/s |
| 3 (default) | 8.48 MB | x2.48 | 228 MB/s | 727 MB/s |
| 4 | 8.04 MB | x2.61 | 159 MB/s | 666 MB/s |
| 5 | 7.74 MB | x2.71 | 133 MB/s | 690 MB/s |
| 6 | 7.69 MB | x2.73 | 100 MB/s | 692 MB/s |
| 7 | 7.50 MB | x2.80 | 90 MB/s | 704 MB/s |
| 8 | 7.50 MB | x2.80 | 69 MB/s | 703 MB/s |
| 9 | 7.42 MB | x2.83 | 60 MB/s | 685 MB/s |
| 10 | 7.37 MB | x2.85 | 44 MB/s | 664 MB/s |
| 11 | 7.38 MB | x2.85 | 32 MB/s | 676 MB/s |
| 12 | 7.37 MB | x2.85 | 28 MB/s | 663 MB/s |
| 13 | 7.37 MB | x2.85 | 9 MB/s | 655 MB/s |
| 14 | 7.37 MB | x2.85 | 9 MB/s | 628 MB/s |
| 15 | 7.36 MB | x2.85 | 7 MB/s | 666 MB/s |
| 16 | 7.16 MB | x2.93 | 4 MB/s | 619 MB/s |
| 17 | 7.11 MB | x2.95 | 4 MB/s | 619 MB/s |
| 18 | 7.03 MB | x2.99 | 3 MB/s | 595 MB/s |
| 19 | 7.09 MB | x2.96 | 3 MB/s | 553 MB/s |
| 20 | 7.09 MB | x2.96 | 3 MB/s | 593 MB/s |
| 21 | 7.09 MB | x2.96 | 3 MB/s | 560 MB/s |
| 22 | 7.09 MB | x2.96 | 3 MB/s | 583 MB/s |

## Setup

- **Data:** 1,000,000 synthetic records with a timestamp, 3 acceleration axes, pressure, temperature and status.
- **Hardware:** cloud virtual machine with 4 Intel Xeon vCPUs (the exact model is hidden), 8 MB L2 cache, 16 GB RAM, Ubuntu 24.04. Compression uses one thread.
- **Measurement:** best of 3 runs with Python 3.15.3, OpenZL 0.3.0 and zstd 1.6.0.
- **Limits:** the data is smooth and synthetic, so real telemetry will give different ratios. Small speed differences are noise.

## Run

```sh
just install-dependencies
just dev
```

`just dev` runs every level and takes about 6 minutes.
