#pragma once

#include <cuda_runtime.h>
#include "../cuda_utils.cuh"

template<typename T, bool HasBeta, int TILE>
__global__ void smem_tiling_gemm(uint M, uint N, uint K, float alpha, const T* __restrict__ A, 
                                const T* __restrict__ B, float beta, T* __restrict__ C) {
  
  __shared__ T As[TILE][TILE];
  __shared__ T Bs[TILE][TILE];

  const uint row = blockIdx.y * TILE + threadIdx.y;
  const uint col = blockIdx.x * TILE + threadIdx.x;

  float acc = 0.0f;
  const uint num_phases = ceil_div<uint>(K, TILE);

  for (uint ph = 0; ph < num_phases; ++ph) {
    const uint a_col = ph * TILE + threadIdx.x;
    const uint b_row = ph * TILE + threadIdx.y;

    As[threadIdx.y][threadIdx.x] = (row < M && a_col < K) ? A[row * K + a_col] : static_cast<T>(0);
    Bs[threadIdx.y][threadIdx.x] = (b_row < K && col < N) ? B[b_row * N + col] : static_cast<T>(0);

    __syncthreads();

    #pragma unroll
    for (uint k = 0; k < TILE; ++k) {
      acc += As[threadIdx.y][k] * Bs[k][threadIdx.x];
    }

    __syncthreads();
  }

  if (row < M && col < N) {
    if constexpr (HasBeta) {
      C[row * N + col] = alpha * acc + beta * C[row * N + col];
    } else {
      C[row * N + col] = alpha * acc;
    }
  }
}

template<typename T, int TILE = 32>
void launch_smem_tiling_gemm(uint M, uint N, uint K, float alpha, const T* A, const T* B, float beta, T* C) {
  dim3 gridDim(ceil_div<uint>(N, TILE), ceil_div<uint>(M, TILE), 1);
  dim3 blockDim(TILE, TILE, 1);

  if (beta == 0) {
    smem_tiling_gemm<T, false, TILE><<<gridDim, blockDim>>>(M, N, K, alpha, A, B, beta, C);
  } else {
    smem_tiling_gemm<T, true, TILE><<<gridDim, blockDim>>>(M, N, K, alpha, A, B, beta, C);
  }
}