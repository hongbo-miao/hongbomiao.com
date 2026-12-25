# OpenZL

Compresses numeric telemetry with [OpenZL](https://github.com/meta/openzl), restores it byte for byte, and compares it with [Zstandard (zstd)](https://github.com/facebook/zstd) at every level.

## Results

- **OpenZL level 7 is the best balance.** It shrinks 21.00 MB to 3.54 MB, half the size of zstd's best result (7.03 MB, columns, level 18), and compresses about 20 times faster than that zstd level.
- **OpenZL's big jump is at level 7**, its top level, where it starts finding the best steps for numeric data by itself.
- **OpenZL level 1 suits speed.** It is about 3 times as fast as the default, level 6, and its output is slightly smaller.
- **Layout matters for zstd too.** Storing each field separately cuts zstd's output by 13% to 31%, with no OpenZL involved.
- **zstd is still faster at low levels.** Level 1 compresses about twice as fast as OpenZL level 1, but its output is about twice as large.

Without compression, the data is **21.00 MB (1.00x)**. Sizes are in MB with the compression ratio in parentheses. Speed is compress / decompress in MB/s.

### OpenZL, levels 1 to 7

| Level | Size in MB (ratio) | Speed |
| --- | --- | --- |
| 1 | 5.09 (4.12x) | 172 / 596 |
| 2 | 5.10 (4.12x) | 150 / 625 |
| 3 | 5.17 (4.06x) | 145 / 648 |
| 4 | 5.23 (4.01x) | 63 / 580 |
| 5 | 5.22 (4.02x) | 59 / 581 |
| 6 (default) | 5.22 (4.03x) | 59 / 595 |
| **7** | **3.54 (5.92x)** | 66 / 934 |

OpenZL accepts higher numbers, but its own levels stop at 7. Trying 8 to 22 saved at most another 0.02 MB.

### zstd, levels 1 to 22

"Records" keeps the original layout. "Columns" stores all values of one field, then the next field, which is closer to what OpenZL gets.

| Level | Records: size in MB (ratio) | Speed | Columns: size in MB (ratio) | Speed |
| --- | --- | --- | --- | --- |
| 1 | 11.38 (1.84x) | 361 / 852 | 9.95 (2.11x) | 390 / 806 |
| 2 | 10.81 (1.94x) | 357 / 937 | 8.95 (2.35x) | 363 / 715 |
| 3 (default) | 10.91 (1.92x) | 219 / 956 | 8.48 (2.48x) | 228 / 727 |
| 4 | 10.93 (1.92x) | 150 / 929 | 8.04 (2.61x) | 159 / 666 |
| 5 | 10.89 (1.93x) | 121 / 925 | 7.74 (2.71x) | 133 / 690 |
| 6 | 10.41 (2.02x) | 92 / 827 | 7.69 (2.73x) | 100 / 692 |
| 7 | 10.42 (2.02x) | 78 / 841 | 7.50 (2.80x) | 90 / 704 |
| 8 | 10.35 (2.03x) | 62 / 845 | 7.50 (2.80x) | 69 / 703 |
| 9 | 10.37 (2.02x) | 57 / 807 | 7.42 (2.83x) | 60 / 685 |
| 10 | 10.39 (2.02x) | 41 / 773 | 7.37 (2.85x) | 44 / 664 |
| 11 | 10.40 (2.02x) | 29 / 767 | 7.38 (2.85x) | 32 / 676 |
| 12 | 10.40 (2.02x) | 29 / 770 | 7.37 (2.85x) | 28 / 663 |
| 13 | 10.38 (2.02x) | 8 / 772 | 7.37 (2.85x) | 9 / 655 |
| 14 | 10.39 (2.02x) | 8 / 768 | 7.37 (2.85x) | 9 / 628 |
| 15 | 10.39 (2.02x) | 7 / 739 | 7.36 (2.85x) | 7 / 666 |
| 16 | 10.25 (2.05x) | 4 / 671 | 7.16 (2.93x) | 4 / 619 |
| 17 | 10.25 (2.05x) | 4 / 667 | 7.11 (2.95x) | 4 / 619 |
| 18 | 9.85 (2.13x) | 3 / 683 | 7.03 (2.99x) | 3 / 595 |
| 19 | 9.85 (2.13x) | 3 / 669 | 7.09 (2.96x) | 3 / 553 |
| 20 | 9.85 (2.13x) | 3 / 678 | 7.09 (2.96x) | 3 / 593 |
| 21 | 9.85 (2.13x) | 3 / 671 | 7.09 (2.96x) | 3 / 560 |
| 22 | 9.85 (2.13x) | 3 / 665 | 7.09 (2.96x) | 3 / 583 |

## Setup

- **Data:** 1,000,000 synthetic records with a timestamp, 3 acceleration axes, pressure, temperature and status.
- **Hardware:** cloud virtual machine with 4 Intel Xeon vCPUs (the exact model is hidden), 8 MB L2 cache, 16 GB RAM, Ubuntu 24.04. Compression uses one thread.
- **Measurement:** best of 3 runs with Python 3.15.3, OpenZL 0.3.0 and zstd 1.6.0.
- **Limits:** the data is smooth and synthetic, so real telemetry will give different ratios. Small speed differences are noise.

## Run

```sh
just install-dependencies
just dev
just compare-levels
```

`just compare-levels` takes about 6 minutes.
