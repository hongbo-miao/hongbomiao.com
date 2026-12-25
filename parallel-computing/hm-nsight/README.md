# Nsight Systems and Nsight Compute

- **Nsight Systems** (`nsys`) shows where the time goes in the whole program.
- **Nsight Compute** (`ncu`) shows why one kernel is slow.

[main.cu](src/main.cu) does two jobs, each in a slow and a fast way:

- Copy 256 MiB to the GPU from pageable memory, then from pinned memory.
- Transpose a matrix with `transposeNaive`, which writes to scattered addresses, then with `transposeTiled`, which rearranges each tile in shared memory first.

## Run

On your Mac, create an RTX PRO 6000 VM with the [Nebius CLI](https://docs.nebius.com/cli).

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

## Read the Nsight Systems report

Start here. The named ranges, in order, with one `#` for about 1 ms:

```text
copy pageable    28.1 ms  ############################
copy pinned       4.9 ms  #####
transpose naive   1.0 ms  #
transpose tiled   0.5 ms  #
```

**The copies are the problem, not the kernels.** Even an instant kernel would save only about 1 ms.

`just profile-systems` also prints how long each kernel ran on the GPU, and how long the CPU spent in each CUDA call:

```text
transposeNaive      789057 ns
transposeTiled      449185 ns

cudaHostAlloc    208711307 ns   <- allocates the pinned memory
cudaMemcpy        32950060 ns   <- both copies
```

**Pinned memory copies about 6 times faster, but costs 209 ms to allocate.** Allocate it once and reuse it.

### Pageable and pinned memory

The difference is whether the operating system may move the memory:

- **Pageable** memory is normal memory, from `malloc`, `new` or `std::vector`. The operating system can move it within RAM or out to disk.
- **Pinned** memory, from `cudaMallocHost`, stays at the same place in RAM until it is freed.

The GPU reads RAM by physical address, so it can copy directly only from memory that stays put. Pageable data needs an extra step:

```text
pageable:  your data -> driver's pinned buffer -> GPU
pinned:    your data -> GPU
```

Use pinned memory for buffers you copy again and again, such as training batches or video frames. Do not pin everything: it is slow to allocate, and the operating system cannot reclaim that RAM for other programs.

## Read the Nsight Compute report

Use this once you know which kernel is slow. Compare the shares of peak:

```text
                          Naive    Tiled
L2 Cache Throughput %     71.81    22.25
DRAM Throughput %         33.80    69.06
Compute Throughput %       6.65    19.05
Duration us              905.44   442.91
```

**The highest share is the bottleneck.** The naive kernel is limited by the L2 cache, so the GPU memory (DRAM) sits half idle. The tiled kernel is limited by DRAM, which is expected for code that only moves data.

Next, search `reports/compute-details.txt` for `OPT`. That is advice from `ncu`, and for the naive kernel it names the cause:

```text
OPT   Est. Speedup: 77.56%
      This kernel has uncoalesced global accesses resulting in a total of
      58720256 excessive sectors (78% of the total 75497472 sectors).
```

**78% of the memory traffic is waste.** Memory moves in 32-byte sectors, and each naive write uses only 4 bytes of one. This is the line to fix:

```cpp
output[x * kSize + y] = input[y * kSize + x];  // neighboring x are kSize floats apart
```

Take timings from `nsys`. `ncu` runs are slower (905 us instead of 789 us) because measuring changes how the kernel runs.

## Use it on your own code

Wrap each step in `nvtxRangePushA("name")` and `nvtxRangePop()` so you can find it in the report, then look for:

| Tool | You see | It means | Try |
| --- | --- | --- | --- |
| `nsys` | Long copies | Data transfer dominates | Reuse pinned memory, copy less, keep data on the GPU |
| `nsys` | Gaps between kernels | The GPU waits for the CPU | Prepare data earlier, remove extra synchronization |
| `nsys` | Many tiny kernels | Launch overhead adds up | Merge kernels or process bigger batches |
| `ncu` | High L2, low DRAM | Scattered memory access | Access neighboring addresses together |
| `ncu` | High DRAM | Memory bandwidth is the limit | Read and write less data |
| `ncu` | High Compute | Arithmetic is the limit | Do less math or use lower precision |
| `ncu` | Everything low | Too little parallel work, or threads are waiting | Check Occupancy and Warp State Statistics |

Both tools explain slow code. For crashes or wrong results, use `compute-sanitizer` or `cuda-gdb`.
