/**
 * @file 01_naive.cuh
 * @author lsuafonso
 * @brief Naive gemm kernel
 * @version 1.0
 * @date 2026-12-24
 */

#pragma once

#include <cstddef>
#include <cuda_runtime.h>
#include "../cuda_utils.cuh"

/**
 * @brief Naive gemm kernel.
 * @tparam T float type.
 * @tparam HasBeta Whether beta is non-zero (evaluated at compile time).
 * @param M The rows of the A matrix.
 * @param N The cols of the B matrix.
 * @param K The cols of the A matrix and rows of B matrix.
 * @param alpha The factor for A x B.
 * @param A The A matrix (M x K).
 * @param B The B matrix (K x N).
 * @param beta The factor for the previous value of C.
 * @param C The output matrix C (M x N).
 */
template<typename T, bool HasBeta>
__global__ void naive_gemm(uint M, uint N, uint K, float alpha, const T* __restrict__ A,
                     const T* __restrict__ B, float beta, T* __restrict__ C) {

  const uint col = blockIdx.x * blockDim.x + threadIdx.x;
  const uint row = blockIdx.y * blockDim.y + threadIdx.y;

  if (row < M && col < N) {
    float tmp = 0.0f;
    for (uint k = 0; k < K; ++k) {
      tmp += to_float(A[static_cast<size_t>(row) * K + k]) * to_float(B[static_cast<size_t>(k) * N + col]);
    }

    const size_t c_idx = static_cast<size_t>(row) * N + col;
    if constexpr (HasBeta) {
      C[c_idx] = from_float<T>(alpha * tmp + beta * to_float(C[c_idx]));
    } else {
      C[c_idx] = from_float<T>(alpha * tmp);
    }
  }
}

/**
 * @brief Host function that calculates grids and blocks dimensions and launches
 *        the naive GEMM kernel, dispatching on whether beta is non-zero.
 * @tparam T float type.
 * @param M The rows of the A matrix.
 * @param N The cols of the B matrix.
 * @param K The cols of the A matrix and rows of B matrix.
 * @param alpha The factor for A x B.
 * @param A The A matrix (M x K).
 * @param B The B matrix (K x N).
 * @param beta The factor for the previous value of C.
 * @param C The output matrix C (M x N).
 */
template<typename T>
void launch_naive_gemm(uint M, uint N, uint K, float alpha, const T* A, const T* B, float beta, T* C) {
  dim3 gridDim(ceil_div<uint>(N, 32), ceil_div<uint>(M, 32), 1);
  dim3 blockDim(32, 32, 1);

  if (beta == 0.0f) {
    naive_gemm<T, false><<<gridDim, blockDim>>>(M, N, K, alpha, A, B, beta, C);
  } else {
    naive_gemm<T, true><<<gridDim, blockDim>>>(M, N, K, alpha, A, B, beta, C);
  }
}