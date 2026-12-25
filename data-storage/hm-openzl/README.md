# OpenZL

Compresses numeric telemetry with [OpenZL](https://github.com/meta/openzl), restores it byte for byte, and compares it with [Zstandard (zstd)](https://github.com/facebook/zstd) at every level from 1 to 22.

## Results

- **OpenZL level 7 is the best balance.** It shrinks 21.00 MB to 3.54 MB, half the size of zstd's best result (7.03 MB, columns, level 18), and compresses about 20 times faster than that zstd level.
- **OpenZL jumps at level 7, then stays flat.** Levels 8 to 22 save at most another 0.02 MB and get slower.
- **OpenZL level 1 suits speed.** It is about 3 times as fast as the default, level 6, and its output is slightly smaller.
- **Layout matters for zstd too.** Storing each field separately cuts zstd's output by 13% to 31%, with no OpenZL involved.
- **zstd is still faster at low levels.** Level 1 compresses about twice as fast as OpenZL level 1, but its output is about twice as large.

Without compression, the data is **21.00 MB (1.00x)**. Sizes are in MB with the compression ratio in parentheses. Speed is compress / decompress in MB/s.

| Level | zstd, records: MB | Speed | zstd, columns: MB | Speed | OpenZL: MB | Speed |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 11.38 (1.84x) | 361 / 852 | 9.95 (2.11x) | 390 / 806 | 5.09 (4.12x) | 172 / 596 |
| 2 | 10.81 (1.94x) | 357 / 937 | 8.95 (2.35x) | 363 / 715 | 5.10 (4.12x) | 150 / 625 |
| 3 (zstd default) | 10.91 (1.92x) | 219 / 956 | 8.48 (2.48x) | 228 / 727 | 5.17 (4.06x) | 145 / 648 |
| 4 | 10.93 (1.92x) | 150 / 929 | 8.04 (2.61x) | 159 / 666 | 5.23 (4.01x) | 63 / 580 |
| 5 | 10.89 (1.93x) | 121 / 925 | 7.74 (2.71x) | 133 / 690 | 5.22 (4.02x) | 59 / 581 |
| 6 (OpenZL default) | 10.41 (2.02x) | 92 / 827 | 7.69 (2.73x) | 100 / 692 | 5.22 (4.03x) | 59 / 595 |
| **7** | 10.42 (2.02x) | 78 / 841 | 7.50 (2.80x) | 90 / 704 | **3.54 (5.92x)** | 66 / 934 |
| 8 | 10.35 (2.03x) | 62 / 845 | 7.50 (2.80x) | 69 / 703 | 3.54 (5.93x) | 65 / 951 |
| 9 | 10.37 (2.02x) | 57 / 807 | 7.42 (2.83x) | 60 / 685 | 3.54 (5.93x) | 65 / 928 |
| 10 | 10.39 (2.02x) | 41 / 773 | 7.37 (2.85x) | 44 / 664 | 3.54 (5.93x) | 63 / 937 |
| 11 | 10.40 (2.02x) | 29 / 767 | 7.38 (2.85x) | 32 / 676 | 3.54 (5.94x) | 59 / 936 |
| 12 | 10.40 (2.02x) | 29 / 770 | 7.37 (2.85x) | 28 / 663 | 3.54 (5.94x) | 59 / 908 |
| 13 | 10.38 (2.02x) | 8 / 772 | 7.37 (2.85x) | 9 / 655 | 3.54 (5.94x) | 45 / 944 |
| 14 | 10.39 (2.02x) | 8 / 768 | 7.37 (2.85x) | 9 / 628 | 3.53 (5.94x) | 40 / 916 |
| 15 | 10.39 (2.02x) | 7 / 739 | 7.36 (2.85x) | 7 / 666 | 3.53 (5.94x) | 40 / 921 |
| 16 | 10.25 (2.05x) | 4 / 671 | 7.16 (2.93x) | 4 / 619 | 3.52 (5.97x) | 34 / 935 |
| 17 | 10.25 (2.05x) | 4 / 667 | 7.11 (2.95x) | 4 / 619 | 3.52 (5.97x) | 31 / 911 |
| 18 | 9.85 (2.13x) | 3 / 683 | 7.03 (2.99x) | 3 / 595 | 3.52 (5.97x) | 25 / 900 |
| 19 | 9.85 (2.13x) | 3 / 669 | 7.09 (2.96x) | 3 / 553 | 3.52 (5.97x) | 24 / 889 |
| 20 | 9.85 (2.13x) | 3 / 678 | 7.09 (2.96x) | 3 / 593 | 3.52 (5.97x) | 23 / 893 |
| 21 | 9.85 (2.13x) | 3 / 671 | 7.09 (2.96x) | 3 / 560 | 3.52 (5.97x) | 22 / 826 |
| 22 | 9.85 (2.13x) | 3 / 665 | 7.09 (2.96x) | 3 / 583 | 3.52 (5.97x) | 25 / 881 |

- **zstd, records:** the original layout, one record after another.
- **zstd, columns:** all values of one field, then the next field.
- **OpenZL:** each field as a typed column, using the generic graph.

## Setup

- **Data:** 1,000,000 synthetic records with a timestamp, 3 acceleration axes, pressure, temperature and status.
- **Measurement:** best of 3 runs on an x86 Linux cloud machine, with OpenZL 0.3.0 and zstd 1.6.0.
- **Limits:** the data is smooth and synthetic, so real telemetry will give different ratios. Small speed differences are noise.

## Run

```sh
just install-dependencies
just dev
just compare-levels
```

`just compare-levels` takes about 7 minutes.
