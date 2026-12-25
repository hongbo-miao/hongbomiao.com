#include <cuda_runtime.h>
#include <nvtx3/nvToolsExt.h>

#include <algorithm>
#include <vector>

constexpr int kSize = 8192;
constexpr int kTile = 32;

// Each warp writes 32 addresses kSize floats apart, so writes are not coalesced.
__global__ void transposeNaive(float* output, const float* input) {
  int x = blockIdx.x * kTile + threadIdx.x;
  int y = blockIdx.y * kTile + threadIdx.y;
  output[x * kSize + y] = input[y * kSize + x];
}

// Staging a tile in shared memory makes both reads and writes coalesced.
__global__ void transposeTiled(float* output, const float* input) {
  __shared__ float tile[kTile][kTile + 1];  // +1 avoids shared memory bank conflicts
  int x = blockIdx.x * kTile + threadIdx.x;
  int y = blockIdx.y * kTile + threadIdx.y;
  tile[threadIdx.y][threadIdx.x] = input[y * kSize + x];
  __syncthreads();
  x = blockIdx.y * kTile + threadIdx.x;
  y = blockIdx.x * kTile + threadIdx.y;
  output[y * kSize + x] = tile[threadIdx.x][threadIdx.y];
}

int main() {
  size_t bytes = sizeof(float) * kSize * kSize;
  std::vector<float> pageable(kSize * kSize, 1.0f);
  float* pinned;
  float* input;
  float* output;
  cudaMallocHost(&pinned, bytes);
  cudaMalloc(&input, bytes);
  cudaMalloc(&output, bytes);
  std::copy(pageable.begin(), pageable.end(), pinned);

  nvtxRangePushA("copy pageable");
  cudaMemcpy(input, pageable.data(), bytes, cudaMemcpyHostToDevice);
  nvtxRangePop();

  nvtxRangePushA("copy pinned");
  cudaMemcpy(input, pinned, bytes, cudaMemcpyHostToDevice);
  nvtxRangePop();

  dim3 grid(kSize / kTile, kSize / kTile);
  dim3 block(kTile, kTile);

  nvtxRangePushA("transpose naive");
  transposeNaive<<<grid, block>>>(output, input);
  cudaDeviceSynchronize();
  nvtxRangePop();

  nvtxRangePushA("transpose tiled");
  transposeTiled<<<grid, block>>>(output, input);
  cudaDeviceSynchronize();
  nvtxRangePop();

  cudaFree(input);
  cudaFree(output);
  cudaFreeHost(pinned);
}
