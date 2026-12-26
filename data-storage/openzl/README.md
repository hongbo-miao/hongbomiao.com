# OpenZL

Trains [OpenZL](https://github.com/meta/openzl) on a star catalog, compresses it, and compares the result with [Zstandard (zstd)](https://github.com/facebook/zstd) at every level. It uses only the two command-line tools.

## Results

| Star catalog | No compression | zstd level 3 (default) | zstd level 22 | OpenZL level 6 (default) | OpenZL level 7 | OpenZL trained |
| --- | --- | --- | --- | --- | --- | --- |
| Size | 5.60 MB | 4.26 MB | 3.86 MB | 3.08 MB | 1.91 MB | **1.80 MB** |
| Ratio | x1.00 | x1.31 | x1.45 | x1.82 | x2.93 | **x3.11** |
| Compression speed | - | **187 MB/s** | 3 MB/s | 94 MB/s | 37 MB/s | 90 MB/s |
| Decompression speed | - | 851 MB/s | 917 MB/s | **1106 MB/s** | 884 MB/s | 1017 MB/s |

Bold marks the best value in each row.

- **Trained OpenZL makes the smallest output**, less than half the size of zstd's best. It also compresses more than twice as fast as OpenZL level 7.
- **Without training, OpenZL still beats zstd on size.** Level 1 is the fast option: x1.78 at 251 MB/s, faster than zstd's default.
- **The training sample matters.** A recipe trained on only the first 50,000 stars reached x3.13 on those stars but x2.33 on the rest. The catalog is sorted by position, so the first stars don't represent all of it.

## How It Works

1. **Describe:** [`star.sddl`](star.sddl) lists the fields of one star.
2. **Train:** `zli train` tries many recipes on sample stars and saves the best one. This is needed only once for similar data.
3. **Compress:** `zli compress` uses that recipe on the other stars.
4. **Decompress:** `zli decompress` needs only the compressed file, not the recipe.

## All Levels

### OpenZL

| Level | Size | Ratio | Compression speed | Decompression speed |
| --- | --- | --- | --- | --- |
| Trained | 1.80 MB | x3.11 | 90 MB/s | 1017 MB/s |
| 1 | 3.15 MB | x1.78 | 251 MB/s | 1118 MB/s |
| 2 | 3.14 MB | x1.78 | 201 MB/s | 1138 MB/s |
| 3 | 3.14 MB | x1.78 | 199 MB/s | 1192 MB/s |
| 4 | 3.08 MB | x1.82 | 103 MB/s | 1079 MB/s |
| 5 | 3.08 MB | x1.82 | 102 MB/s | 1090 MB/s |
| 6 (default) | 3.08 MB | x1.82 | 94 MB/s | 1106 MB/s |
| 7 | 1.91 MB | x2.93 | 37 MB/s | 884 MB/s |

### zstd

| Level | Size | Ratio | Compression speed | Decompression speed |
| --- | --- | --- | --- | --- |
| 1 | 4.82 MB | x1.16 | 434 MB/s | 999 MB/s |
| 2 | 4.47 MB | x1.25 | 342 MB/s | 912 MB/s |
| 3 (default) | 4.26 MB | x1.31 | 187 MB/s | 851 MB/s |
| 4 | 4.16 MB | x1.34 | 123 MB/s | 859 MB/s |
| 5 | 4.09 MB | x1.37 | 95 MB/s | 1003 MB/s |
| 6 | 4.07 MB | x1.38 | 79 MB/s | 1019 MB/s |
| 7 | 4.04 MB | x1.39 | 67 MB/s | 1022 MB/s |
| 8 | 4.04 MB | x1.39 | 57 MB/s | 1012 MB/s |
| 9 | 4.03 MB | x1.39 | 47 MB/s | 992 MB/s |
| 10 | 4.02 MB | x1.39 | 38 MB/s | 976 MB/s |
| 11 | 4.02 MB | x1.39 | 28 MB/s | 969 MB/s |
| 12 | 4.02 MB | x1.39 | 22 MB/s | 950 MB/s |
| 13 | 4.03 MB | x1.39 | 6 MB/s | 935 MB/s |
| 14 | 4.03 MB | x1.39 | 5 MB/s | 935 MB/s |
| 15 | 4.02 MB | x1.39 | 4 MB/s | 927 MB/s |
| 16 | 3.91 MB | x1.43 | 3 MB/s | 842 MB/s |
| 17 | 3.90 MB | x1.44 | 3 MB/s | 862 MB/s |
| 18 | 3.86 MB | x1.45 | 3 MB/s | 1007 MB/s |
| 19 | 3.86 MB | x1.45 | 3 MB/s | 934 MB/s |
| 20 | 3.86 MB | x1.45 | 3 MB/s | 929 MB/s |
| 21 | 3.86 MB | x1.45 | 3 MB/s | 917 MB/s |
| 22 | 3.86 MB | x1.45 | 3 MB/s | 917 MB/s |

## Setup

- **Data:** the [SAO star catalog](https://sun.aei.polsl.pl/~sdeor/index.php?page=silesia), 258,997 stars of 28 bytes. OpenZL trains on 58,997 stars spread across the catalog. All results are for the other 200,000 stars.
- **Hardware:** 4 Intel Xeon vCPUs, 8 MB L2 cache, 16 GB RAM, Ubuntu 24.04. Compression uses one thread.
- **Measurement:** the benchmarks built into the OpenZL 0.3.0 and zstd 1.5.7 command-line tools.
- **Limits:** other data will give different ratios. Small speed differences are noise.

## Run

```sh
just install-dependencies
just download-data
just dev
```

`just dev` trains, compresses, checks the restored file and compares every level. It takes about 6 minutes, mostly training.
