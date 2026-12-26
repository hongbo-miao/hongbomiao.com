# Nsight Systems and Nsight Compute

Is your GPU program slow? These two tools show you why.

- **Nsight Systems** (`nsys`) is a stopwatch for the whole program. It shows which step is slow.
- **Nsight Compute** (`ncu`) is a microscope for one step on the GPU. It shows why that step is slow.

Use the stopwatch first, then the microscope.

## The big idea

Think of the GPU as a very fast factory:

- **Copy**: a truck brings data from the computer to the factory.
- **Kernel**: the factory does the work. A kernel is a function that runs on the GPU.

## The experiment

[main.cu](src/main.cu) asks two separate questions:

1. **Copy**: is it faster to send 256 MiB to the GPU from pageable memory or from pinned memory?
2. **Kernel**: is it faster to transpose a matrix (turn its rows into columns) the naive way or the tiled way?

Each question has two options. The program tries all four, one after another, so you can compare them:

```mermaid
flowchart TD
  pageable["Copy option A: pageable"] --> input["input (on the GPU)"]
  pinned["Copy option B: pinned"] --> input
  input --> naive["Kernel option A: naive"]
  input --> tiled["Kernel option B: tiled"]
  naive --> output["output (on the GPU)"]
  tiled --> output
```

- Both copies send the same numbers to the same place, so the second one replaces the first.
- Both transposes read the same input and should give the same output.
- The copy you choose does not change how fast the transpose runs. You can mix them any way you like.

The program has no timer of its own. The profilers measure each step, and you compare the results. A real program would keep only the fast way of each.

## The code

CUDA is C++ with a few extra words for the GPU. A normal program has one worker doing one thing at a time. A GPU has a huge team of workers, called **threads**, all running the same function at once.

Here each thread moves one number:

```cpp
__global__ void transposeNaive(float* output, const float* input) {
  int x = blockIdx.x * kTile + threadIdx.x;     // which column is mine?
  int y = blockIdx.y * kTile + threadIdx.y;     // which row is mine?
  output[x * kSize + y] = input[y * kSize + x];  // move my number
}
```

| Code | Meaning |
| --- | --- |
| `__global__` | This function is a kernel, so it runs on the GPU |
| `threadIdx`, `blockIdx` | The thread's own number, and the number of its team |
| `cudaMalloc` | Get memory on the GPU |
| `cudaMemcpy` | Copy data to the GPU (the truck) |
| `transposeNaive<<<grid, block>>>(...)` | Start the kernel with this many teams, and this many threads in each |
| `cudaDeviceSynchronize` | Wait until the GPU is done |

This is the **naive** way: the simple, obvious one. `transposeTiled` is the **tiled** way: it cuts the matrix into small squares, like tiles on a floor. Each team takes one square, sorts its numbers in a small, fast memory that the team shares (`__shared__`), then writes them out.

## Run it

You need a Linux computer with an NVIDIA GPU, your own or in the cloud. Install the [CUDA Toolkit](https://developer.nvidia.com/cuda-downloads), which includes both tools.

In this folder, run:

```shell
just profile-systems
just profile-compute
```

The reports are saved in `reports/`. Your numbers will differ from the ones below, because every GPU is different.

## Report 1: which step is slow?

`just profile-systems` times each step. A longer bar means more time:

```text
copy pageable    28.1 ms  ############################
copy pinned       4.9 ms  #####
transpose naive   1.0 ms  #
transpose tiled   0.5 ms  #
```

**Look for the longest bar.** Here it is a copy. The truck takes 28 ms, and the factory needs only 1 ms. A faster factory would not help much, so fix the truck first.

Here is the whole run in the Nsight Systems app. Time goes from left to right:

![Nsight Systems with the timeline on top and the time of each named step in the Events View below](https://github.com/user-attachments/assets/ea9d7013-93a5-4c7a-80fb-512b3ed24c14)

Read it in this order:

1. **The table at the bottom** has the answer. Look at **Duration**: `copy pageable` takes 28 ms, far more than the others. To get this table, right-click the **NVTX** row and choose **Show in Events View**.
2. **NVTX** shows when those four steps ran. They are squeezed together on the right, because most of the run is getting ready.
3. **CUDA HW**, near the top, is what the GPU did at that moment. The wide green block is the pageable copy, and the thin one after it is the pinned copy. The tiny blue marks are the two kernels.
4. **CUDA API** is what the program asked for. The long green `cudaHostAlloc` is the program getting pinned memory.

You can skip the rest for now. **Profiler overhead** is the tool's own work, and the other **Threads** rows are the CPU.

### Why is pinned memory faster?

- **Pageable memory** is normal memory. The computer may move it around at any time.
- **Pinned memory** is locked in place. It never moves.

The truck can only pick up data that stays in one place. Pageable data must first be carried to a safe pickup spot:

```text
pageable:  your data -> pickup spot -> GPU
pinned:    your data -> GPU
```

So why not pin everything? Locking memory is slow. It took 209 ms here. Do it once, then use the same memory many times.

## Report 2: why is a kernel slow?

`just profile-compute` looks inside each kernel. Each number shows how busy one part of the GPU is. 0% is doing nothing, and 100% is as fast as it can go:

```text
                            Naive     Tiled
L2 cache (small, fast)        72%       22%
DRAM (big, slower)            34%       69%
Compute (the math)             7%       19%

Time (smaller is better)  0.79 ms   0.45 ms
```

**A big percentage is not good or bad.** Only the time tells you which kernel is better. The percentages tell you why:

- **The biggest number is the busiest part.** The rest of the GPU has to wait for it.
- **Then ask: is it busy with useful work?** In the naive kernel, L2 is busy moving mostly empty boxes, which is waste. In the tiled kernel, DRAM is busy moving full boxes, which is the real job.

Here is the same report in the Nsight Compute app:

![Nsight Compute showing transposeNaive, transposeTiled and tips on how to make transposeNaive faster](https://github.com/user-attachments/assets/5f17bf30-b73f-407a-905b-f8d00402c843)

Read it in this order:

1. **Duration** is the time each kernel took. `transposeNaive` takes about twice as long.
2. **Compute Throughput** and **Memory Throughput** show what kept the kernel busy. Memory is much higher for both, so moving data is the slow part, not the math.
3. **The tips under the table** say what to fix, with the biggest win first. **Est. Speedup** is the most you could gain, not a promise.

The times differ a little from the ones above, which come from `nsys`. Trust `nsys` for time.

But why is L2 so busy? The first tip under the table says why. In the text report, `reports/compute-details.txt`, search for `OPT` to find it:

```text
58720256 excessive sectors (78% of the total 75497472 sectors)
```

A **sector** is a box that holds 8 numbers. The GPU always moves whole boxes:

```text
naive:  [1 . . . . . . .]  one number in each box it writes
tiled:  [1 2 3 4 5 6 7 8]  full boxes
```

The naive kernel sends mostly empty boxes, so 78% of its boxes are not needed. The tiled kernel sorts first, then sends full boxes. It finishes in about half the time.

### Which line of code is it?

Open `reports/kernels.ncu-rep` in the [Nsight Compute](https://developer.nvidia.com/nsight-compute) app and go to the **Source** page. It shows the numbers next to each line of code. Here the slow line is:

```cpp
output[x * kSize + y] = input[y * kSize + x];
```

This works because the program is built with `-lineinfo`, which tells `ncu` which line each GPU instruction came from.

You can also open `reports/timeline.nsys-rep` in the [Nsight Systems](https://developer.nvidia.com/nsight-systems) app to see the steps on a timeline.

## Use it on your own code

Give each step a name, so you can find it in the report:

```cpp
#include <nvtx3/nvToolsExt.h>

nvtxRangePushA("load data");
loadData();
nvtxRangePop();
```

Build it with `-lineinfo`, then start your program through each profiler:

```shell
nsys profile --trace=cuda,nvtx --output=timeline ./my-program
ncu --set=full --export=kernels ./my-program
```

Use `nsys` first to find the slow step. Use `ncu` only if that step is a kernel. If `ncu` says it has no permission, run it with `sudo`.

Then match what the report shows to the code that causes it.

### In the `nsys` timeline

Right-click the **NVTX** row and choose **Show in Events View** to see how long each named step took. Start with the longest one.

Then look at the **CUDA HW** row, which is the GPU. Each block is a copy or a kernel, and a wider block took longer.

**A wide copy block.** `copy pageable` in this project looks like this.

```cpp
cudaMemcpy(input, pageable.data(), bytes, cudaMemcpyHostToDevice);  // slow
cudaMemcpy(input, pinned, bytes, cudaMemcpyHostToDevice);           // fast
```

**Empty space between kernels.** The GPU has nothing to do while the CPU is busy. Get the next data ready while the GPU is still working.

```cpp
kernelA<<<grid, block>>>(data);
cudaDeviceSynchronize();
loadData();                      // the GPU waits here
kernelB<<<grid, block>>>(data);
```

**Lots of very thin kernel blocks.** Starting a kernel takes time too. Start one kernel for all the items instead.

```cpp
for (int i = 0; i < 10000; ++i) {
  kernel<<<1, 32>>>(&items[i]);  // 10000 tiny jobs
}
```

### In the `ncu` report

Open the **Details** page, find **GPU Speed Of Light Throughput** at the top, and look for the biggest percentage.

**L2 Cache Throughput is the biggest.** Often the kernel jumps around in memory. `transposeNaive` looks like this.

```cpp
output[x * kSize + y] = ...;  // slow: neighboring threads write far apart
output[y * kSize + x] = ...;  // fast: neighboring threads write side by side
```

**DRAM Throughput is the biggest.** The kernel moves a lot of data, like `transposeTiled`. Read and write less, or use smaller number types.

**Compute (SM) Throughput is the biggest.** The kernel does a lot of math. Do less of it, or use `float` instead of `double`.

Change one thing, then measure again. That is how you know it worked.

These tools find slow code. If your program crashes or gives wrong answers, use `compute-sanitizer` or `cuda-gdb`.
