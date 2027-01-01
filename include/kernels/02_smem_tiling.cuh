/**
 * @file 02_smem_tiling.cuh
 * @author lsuafonso
 * @brief SMem Tiling gemm kernel
 * @version 1.0
 * @date 2026-12-29
 */

#pragma once

#include <cstddef>
#include <cuda_runtime.h>
#include "../cuda_utils.cuh"

/**
 * @brief SMem Tiling GEMM.
 * @tparam T float type.
 * @tparam HasBeta Whether beta is non-zero (evaluated at compile time).
 * @tparam TILE The Width of Tile.
 * @param M The rows of the A matrix.
 * @param N The cols of the B matrix.
 * @param K The cols of the A matrix and rows of B matrix.
 * @param alpha The factor for A x B.
 * @param A The A matrix (M x K).
 * @param B The B matrix (K x N).
 * @param beta The factor for the previous value of C.
 * @param C The output matrix C (M x N).
 */
template<typename T, bool HasBeta, int TILE>
__global__ void smem_tiling_gemm(uint M, uint N, uint K, float alpha, const T* __restrict__ A, 
                                const T* __restrict__ B, float beta, T* __restrict__ C) {
  
  __shared__ T As[TILE][TILE]; // Tile Block from A
  __shared__ T Bs[TILE][TILE]; // Tile Block from B

  const uint row = blockIdx.y * TILE + threadIdx.y;
  const uint col = blockIdx.x * TILE + threadIdx.x;

  float acc = 0.0f;
  const uint num_phases = ceil_div<uint>(K, TILE);

  for (uint ph = 0; ph < num_phases; ++ph) {
    const uint a_col = ph * TILE + threadIdx.x;
    const uint b_row = ph * TILE + threadIdx.y;

    As[threadIdx.y][threadIdx.x] = (row < M && a_col < K) ? A[static_cast<size_t>(row) * K + a_col] : from_float<T>(0.0f);
    Bs[threadIdx.y][threadIdx.x] = (b_row < K && col < N) ? B[static_cast<size_t>(b_row) * N + col] : from_float<T>(0.0f);

    __syncthreads();

    #pragma unroll
    for (uint k = 0; k < TILE; ++k) {
      acc += to_float(As[threadIdx.y][k]) * to_float(Bs[k][threadIdx.x]);
    }

    __syncthreads();
  }

  if (row < M && col < N) {
    const size_t c_idx = static_cast<size_t>(row) * N + col;
    if constexpr (HasBeta) {
      C[c_idx] = from_float<T>(alpha * acc + beta * to_float(C[c_idx]));
    } else {
      C[c_idx] = from_float<T>(alpha * acc);
    }
  }
}

/**
 * @brief Host function that calculates grids and blocks dimensions and launches
 *        the SMem Tiling GEMM kernel, dispatching on whether beta is non-zero.
 * @tparam T float type.
 * @tparam TILE The Width of Tile.
 * @param M The rows of the A matrix.
 * @param N The cols of the B matrix.
 * @param K The cols of the A matrix and rows of B matrix.
 * @param alpha The factor for A x B.
 * @param A The A matrix (M x K).
 * @param B The B matrix (K x N).
 * @param beta The factor for the previous value of C.
 * @param C The output matrix C (M x N).
 */
template<typename T, int TILE = 32>
void launch_smem_tiling_gemm(uint M, uint N, uint K, float alpha, const T* A, const T* B, float beta, T* C) {
  dim3 gridDim(ceil_div<uint>(N, TILE), ceil_div<uint>(M, TILE), 1);
  dim3 blockDim(TILE, TILE, 1);

  if (beta == 0.0f) {
    smem_tiling_gemm<T, false, TILE><<<gridDim, blockDim>>>(M, N, K, alpha, A, B, beta, C);
  } else {
    smem_tiling_gemm<T, true, TILE><<<gridDim, blockDim>>>(M, N, K, alpha, A, B, beta, C);
  }
}