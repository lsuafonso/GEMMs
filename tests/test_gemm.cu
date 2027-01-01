/**
- @file test_gemm.cu
- @author lsuafonso
- @brief Suite of tests using GTest
- @version 1.0
- @date 2027-01-01
 */

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <gtest/gtest.h>
#include <iomanip>
#include <iostream>
#include <ostream>
#include <random>
#include <sstream>
#include <type_traits>
#include <vector>

#include "../include/cuda_utils.cuh"
#include "../include/kernels/01_naive.cuh"
#include "../include/kernels/02_smem_tiling.cuh"

template<typename T>
bool check_close(float actual, float expected, float fp32_tol) {
  if constexpr (std::is_same_v<T, __nv_bfloat16>) {
    constexpr float atol = 2.0e-2f;
    constexpr float rtol = 2.0e-2f;
    return std::fabs(actual - expected) <= atol + rtol * std::fabs(expected);
  } else {
    return std::fabs(actual - expected) <= fp32_tol;
  }
}

struct GemmCase {
  const char* name;
  uint M, N, K;
  float alpha;
  float beta;
  float tol;
};

// Prevents GTest from printing raw bytes for GemmCase
inline std::ostream& operator<<(std::ostream& os, const GemmCase& tc) {
  return os << tc.name << " [" << tc.M << "x" << tc.N << "x" << tc.K
            << ", alpha=" << tc.alpha << ", beta=" << tc.beta
            << ", tol=" << tc.tol << "]";
}

template<typename T>
using KernelFn = void (*)(uint, uint, uint, float, const T*, const T*, float, T*);

template<typename T>
static void check_against_cublas(KernelFn<T> kernel, const GemmCase& tc) {
  if constexpr (std::is_same_v<T, __nv_bfloat16>) {
    int device = 0;
    CUDA_CHECK(cudaGetDevice(&device));
    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, device));
    if (prop.major < 8) {
      GTEST_SKIP() << "BF16 cuBLAS (cublasGemmEx CUDA_R_16BF) requiere Compute "
                      "Capability >= 8.0 (actual: "
                   << prop.major << "." << prop.minor << ")";
    }
  }

  const size_t size_A = static_cast<size_t>(tc.M) * tc.K;
  const size_t size_B = static_cast<size_t>(tc.K) * tc.N;
  const size_t size_C = static_cast<size_t>(tc.M) * tc.N;

  std::mt19937 rng(123);
  std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

  std::vector<T> h_A(size_A), h_B(size_B), h_C_init(size_C);
  std::vector<T> h_C_ref(size_C), h_C_out(size_C);

  for (T& v : h_A) v = from_float<T>(dist(rng));
  for (T& v : h_B) v = from_float<T>(dist(rng));
  for (T& v : h_C_init) v = from_float<T>(dist(rng));

  T *d_A = nullptr, *d_B = nullptr, *d_C = nullptr;
  CUDA_CHECK(cudaMalloc(&d_A, size_A * sizeof(T)));
  CUDA_CHECK(cudaMalloc(&d_B, size_B * sizeof(T)));
  CUDA_CHECK(cudaMalloc(&d_C, size_C * sizeof(T)));

  CUDA_CHECK(cudaMemcpy(d_A, h_A.data(), size_A * sizeof(T),
                        cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_B, h_B.data(), size_B * sizeof(T),
                        cudaMemcpyHostToDevice));

  // cuBLAS reference (starting from h_C_init)
  CUDA_CHECK(cudaMemcpy(d_C, h_C_init.data(), size_C * sizeof(T),
                        cudaMemcpyHostToDevice));
  cublasHandle_t handle;
  ASSERT_EQ(cublasCreate(&handle), CUBLAS_STATUS_SUCCESS);

  if constexpr (std::is_same_v<T, __nv_bfloat16>) {
    ASSERT_EQ(cublasGemmEx(handle, CUBLAS_OP_N, CUBLAS_OP_N,
                           static_cast<int>(tc.N), static_cast<int>(tc.M),
                           static_cast<int>(tc.K), &tc.alpha, d_B,
                           CUDA_R_16BF, static_cast<int>(tc.N), d_A,
                           CUDA_R_16BF, static_cast<int>(tc.K), &tc.beta, d_C,
                           CUDA_R_16BF, static_cast<int>(tc.N),
                           CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT),
              CUBLAS_STATUS_SUCCESS);
  } else {
    ASSERT_EQ(cublasSgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N,
                          static_cast<int>(tc.N), static_cast<int>(tc.M),
                          static_cast<int>(tc.K), &tc.alpha, d_B,
                          static_cast<int>(tc.N), d_A, static_cast<int>(tc.K),
                          &tc.beta, d_C, static_cast<int>(tc.N)),
              CUBLAS_STATUS_SUCCESS);
  }

  CUDA_CHECK(cudaMemcpy(h_C_ref.data(), d_C, size_C * sizeof(T),
                        cudaMemcpyDeviceToHost));
  cublasDestroy(handle);

  CUDA_CHECK(cudaMemcpy(d_C, h_C_init.data(), size_C * sizeof(T),
                        cudaMemcpyHostToDevice));
  kernel(tc.M, tc.N, tc.K, tc.alpha, d_A, d_B, tc.beta, d_C);
  CUDA_CHECK(cudaGetLastError());
  CUDA_CHECK(cudaDeviceSynchronize());
  CUDA_CHECK(cudaMemcpy(h_C_out.data(), d_C, size_C * sizeof(T),
                        cudaMemcpyDeviceToHost));

  float max_err = 0.0f;
  size_t max_idx = 0;
  size_t mismatches = 0;

  for (size_t i = 0; i < size_C; ++i) {
    const float ref = to_float(h_C_ref[i]);
    const float out = to_float(h_C_out[i]);
    const float err = std::fabs(ref - out);
    if (!check_close<T>(out, ref, tc.tol)) {
      ++mismatches;
    }
    if (err > max_err) {
      max_err = err;
      max_idx = i;
    }
  }

  const size_t worst_row = max_idx / tc.N;
  const size_t worst_col = max_idx % tc.N;
  const float ref_val = to_float(h_C_ref[max_idx]);
  const float out_val = to_float(h_C_out[max_idx]);

  CUDA_CHECK(cudaFree(d_A));
  CUDA_CHECK(cudaFree(d_B));
  CUDA_CHECK(cudaFree(d_C));

  // Record max_err in GTest report
  std::ostringstream err_prop;
  err_prop << std::scientific << std::setprecision(3) << max_err;
  ::testing::Test::RecordProperty("max_err", err_prop.str());

  // Print max_err on a single line even when the test passes
  std::cout << "[   INFO   ] " << tc.name << " (" << tc.M << "x" << tc.N << "x"
            << tc.K << ") -> max_err=" << err_prop.str();
  if constexpr (std::is_same_v<T, __nv_bfloat16>) {
    std::cout << " / atol=2.0e-02, rtol=2.0e-02\n";
  } else {
    std::cout << " / tol=" << std::scientific << std::setprecision(1) << tc.tol
              << std::defaultfloat << "\n";
  }

  // Compact summary on failure
  std::ostringstream oss;
  oss << std::scientific << std::setprecision(3)
      << "\n  Case       : " << tc.name << " (" << tc.M << "x" << tc.N << "x"
      << tc.K << ")"
      << "\n  Mismatches : " << mismatches << " / " << size_C << " ("
      << std::fixed << std::setprecision(2)
      << (100.0 * static_cast<double>(mismatches) / static_cast<double>(size_C))
      << "%)"
      << std::scientific << std::setprecision(3)
      << "\n  Max error  : " << max_err << " (fp32 tol: " << tc.tol << ")"
      << "\n  Worst cell : (" << worst_row << ", " << worst_col << ")"
      << " -> ref=" << ref_val << ", got=" << out_val;

  EXPECT_EQ(mismatches, 0u) << oss.str();
}

class GemmTest : public ::testing::TestWithParam<GemmCase> {};

TEST_P(GemmTest, Naive_FP32) {
  check_against_cublas<float>(launch_naive_gemm<float>, GetParam());
}

TEST_P(GemmTest, Tiling_FP32) {
  check_against_cublas<float>(launch_smem_tiling_gemm<float>, GetParam());
}

TEST_P(GemmTest, Naive_BF16) {
  check_against_cublas<__nv_bfloat16>(launch_naive_gemm<__nv_bfloat16>,
                                      GetParam());
}

TEST_P(GemmTest, Tiling_BF16) {
  check_against_cublas<__nv_bfloat16>(launch_smem_tiling_gemm<__nv_bfloat16>,
                                      GetParam());
}

INSTANTIATE_TEST_SUITE_P(
    StandardCases, GemmTest,
    ::testing::Values(
        GemmCase{"Scalar_1x1x1", 1, 1, 1, 1.0f, 0.0f, 1e-5f},
        GemmCase{"NonMultiple_127x65x33", 127, 65, 33, 1.0f, 0.0f, 1e-4f},
        GemmCase{"Square_256", 256, 256, 256, 1.0f, 0.0f, 1e-3f},
        GemmCase{"AlphaBeta", 129, 97, 63, 0.5f, 2.0f, 1e-4f},
        GemmCase{"Rectangular_512x1024x300", 512, 1024, 300, 1.2f, -0.7f, 1e-3f}),
    [](const ::testing::TestParamInfo<GemmCase>& info) {
      return info.param.name;
    });