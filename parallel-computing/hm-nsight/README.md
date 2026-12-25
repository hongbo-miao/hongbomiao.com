# Nsight Systems and Nsight Compute

- **Nsight Systems** (`nsys`) shows where the time goes in the whole program.
- **Nsight Compute** (`ncu`) shows why one kernel is slow.

[main.cu](src/main.cu) does two jobs, each in a slow and a fast way:

- Copy 256 MiB to the GPU from pageable memory, then from pinned memory.
- Transpose a matrix with `transposeNaive`, which writes to scattered addresses, then with `transposeTiled`, which rearranges each tile in shared memory first.

## Run

On your Mac, create an RTX PRO 6000 VM with the [Nebius CLI](https://docs.nebius.com/cli). It bills until you delete it.

```shell
just create-vm
just upload
just ssh
```

On the VM:

```shell
sudo snap install just --classic
cd ~/hm-nsight
just profile-systems
just profile-compute
```

Back on your Mac:

```shell
just download-reports
just delete-vm
```

Open `reports/timeline.nsys-rep` in [Nsight Systems](https://developer.nvidia.com/nsight-systems) and `reports/kernels.ncu-rep` in [Nsight Compute](https://developer.nvidia.com/nsight-compute).

## Results

Nsight Systems, from `just profile-systems`:

| Step | Slow | Fast |
| --- | --- | --- |
| Copy (pageable, pinned) | 28.1 ms | 4.9 ms |
| Transpose kernel (naive, tiled) | 0.79 ms | 0.45 ms |

- The copies cost far more than the kernels, so they are the first thing to fix.
- Allocating the pinned memory (`cudaHostAlloc`) took 209 ms, so it pays off only when the buffer is reused.

Nsight Compute, from `just profile-compute`:

| Share of peak | Naive | Tiled |
| --- | --- | --- |
| L2 Cache Throughput | 72% | 22% |
| DRAM Throughput | 34% | 69% |

- The highest share is the bottleneck: L2 for the naive kernel, DRAM for the tiled one.
- Memory moves in 32-byte sectors. Each naive write uses only 4 bytes of a sector, which overloads L2.
