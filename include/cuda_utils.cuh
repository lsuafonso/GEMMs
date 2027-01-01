/**
 * @file cuda_utils.cuh
 * @author lsuafonso
 * @brief Utils for cuda kernels
 * @version 1.0
 * @date 2026-12-24
 */

#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstdio>
#include <cassert>
#include <cstdlib>
#include <type_traits>

/**
 * @brief Macro that checks if the cuda call got an error.
 * @param call CUDA runtime expression returning cudaError_t.
 */
#define CUDA_CHECK(call)                                                       \
  do {                                                                         \
    cudaError_t err = (call);                                                  \
    if (err != cudaSuccess) {                                                  \
      fprintf(stderr, "CUDA error in %s:%d -> %s\n", __FILE__, __LINE__,       \
              cudaGetErrorString(err));                                        \
      exit(EXIT_FAILURE);                                                      \
    }                                                                          \
  } while (0)

/**
 * @brief Calculates the ceiling of integer division (a / b) on host or device.
 * @tparam T Integral type.
 * @param a Dividend (must be >= 0).
 * @param b Divisor (must be > 0).
 * @return Ceiling of a divided by b.
 */
template<typename T>
__host__ __device__ constexpr T ceil_div(T a, T b) {
  static_assert(std::is_integral<T>::value, "ceil_div requires an integral type");
  assert(a >= 0 && "ceil_div dividend must be non-negative");
  assert(b > 0 && "ceil_div divisor must be positive");
  return a == 0 ? 0 : (a - 1) / b + 1;
}

/**
 * @brief Converts T float type to fp32 using static_cast.
 * @tparam T float type.
 * @param x The input in type T.
 * @return The fp32 after casting the type T.
 */
template<typename T>
__host__ __device__ __forceinline__ float to_float(T x) {
  return static_cast<float>(x);
}

/**
 * @brief Converts bf16 to fp32 using cuda intrinsics.
 * @tparam None to intend the compiler to use the __nv_bfloat16 as type.
 * @param x The input in bf16.
 * @return The fp32 after the conversion from bf16.
 */
template<>
__host__ __device__ __forceinline__ float to_float<__nv_bfloat16>(__nv_bfloat16 x) {
  return __bfloat162float(x);
}

/**
 * @brief Converts fp32 to T float type using static_cast.
 * @tparam T float type.
 * @param x The fp32 input.
 * @return The T float type after the conversion from fp32.
 */
template<typename T>
__host__ __device__ __forceinline__ T from_float(float x) {
  return static_cast<T>(x);
}

/**
 * @brief Converts fp32 to bf16 using cuda intrinsics.
 * @tparam None to intend the compiler to use the __nv_bfloat16 as type.
 * @param x The fp32 input.
 * @return The bf16 after the conversion from fp32.
 */
template<>
__host__ __device__ __forceinline__ __nv_bfloat16 from_float<__nv_bfloat16>(float x) {
  return __float2bfloat16(x);
}

