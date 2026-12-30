/**
 * @file main.cu
 * @author lsuafonso
 * @brief Main of the program that makes the benchmarking
 * @version 1.0
 * @date 2026-12-24
 */

#include <cstdio>
#include <cstdlib>
#include <cublas_v2.h>
#include <cuda_runtime.h>
#include <functional>
#include <random>
#include <string>
#include <vector>
#include <cmath>
#include <algorithm>

#include "../include/cuda_utils.cuh"
#include "../include/kernels/01_naive.cuh"
#include "../include/kernels/02_smem_tiling.cuh"

/**
 * @brief Macro that checks if CUBLAS got an error.
 */
#define CUBLAS_CHECK(call)                                                     \
  do {                                                                         \
    cublasStatus_t status = (call);                                            \
    if (status != CUBLAS_STATUS_SUCCESS) {                                     \
      fprintf(stderr, "cuBLAS error in %s:%d -> code %d\n", __FILE__,          \
              __LINE__, static_cast<int>(status));                             \
      exit(EXIT_FAILURE);                                                      \
    }                                                                          \
  } while (0)

/**
 * @brief Struct for the stats of the benchmark.
 */
struct BenchStats {
  float mean_ms;
  float median_ms;
  float std_ms;
  float se_ms;
};


/**
 * @brief Make a benchmark of the kernel using warmup and repition.
 * @param launch The kernel to launch.
 * @param warmup The amount of launches to warmup the GPU.
 * @param repeat The launch repitions of the kernels after the warmup.
 * @return BenchStats. 
 */
BenchStats benchmark_kernel(const std::function<void()>& launch, int warmup,
                            int repeat) {
  for (int i = 0; i < warmup; ++i) {
    launch();
  }

  CUDA_CHECK(cudaGetLastError());
  CUDA_CHECK(cudaDeviceSynchronize());

  std::vector<cudaEvent_t> starts(repeat);
  std::vector<cudaEvent_t> stops(repeat);
  for (int i = 0; i < repeat; ++i) {
    CUDA_CHECK(cudaEventCreate(&starts[i]));
    CUDA_CHECK(cudaEventCreate(&stops[i]));
  }
  
  for (int i = 0; i < repeat; ++i) {
    CUDA_CHECK(cudaEventRecord(starts[i]));
    launch();
    CUDA_CHECK(cudaEventRecord(stops[i]));
  }
  CUDA_CHECK(cudaGetLastError());
  CUDA_CHECK(cudaEventSynchronize(stops.back()));

  std::vector<float> times(repeat);
  double sum = 0.0;
  for (int i = 0; i < repeat; ++i) {
    CUDA_CHECK(cudaEventElapsedTime(&times[i], starts[i], stops[i]));
    sum += times[i];
    CUDA_CHECK(cudaEventDestroy(starts[i]));
    CUDA_CHECK(cudaEventDestroy(stops[i]));
  }

  const double mean = sum / repeat;
  double sq_sum = 0.0;
  for (float t : times) {
    double diff = t - mean;
    sq_sum += diff * diff;
  }
  const double std_dev = (repeat > 1) ? std::sqrt(sq_sum / (repeat - 1)) : 0.0;
  const double se = std_dev / std::sqrt(repeat);

  std::sort(times.begin(), times.end());
  const float median = (repeat % 2 == 0)
                        ? 0.5f * (times[repeat / 2 - 1] + times[repeat / 2])
                        : times[repeat / 2];
  
  return {static_cast<float>(mean), median, static_cast<float>(std_dev),
          static_cast<float>(se)};
}

int main() {
  constexpr size_t M = 4096;
  constexpr size_t N = 4096;
  constexpr size_t K = 4096;

  constexpr float alpha = 1.0f;
  constexpr float beta = 0.0f;

  constexpr int warmup = 20;
  constexpr int repeat = 30;

  const size_t size_A = M * K;
  const size_t size_B = K * N;
  const size_t size_C = M * N;

  std::mt19937 rng(42);
  std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

  std::vector<float> h_A(size_A);
  std::vector<float> h_B(size_B);
  for (float& v : h_A) v = dist(rng);
  for (float& v : h_B) v = dist(rng);

  float *d_A = nullptr, *d_B = nullptr, *d_C = nullptr;
  CUDA_CHECK(cudaMalloc(&d_A, size_A * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_B, size_B * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_C, size_C * sizeof(float)));
  CUDA_CHECK(cudaMemset(d_C, 0, size_C * sizeof(float)));

  CUDA_CHECK(cudaMemcpy(d_A, h_A.data(), size_A * sizeof(float),
                        cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_B, h_B.data(), size_B * sizeof(float),
                        cudaMemcpyHostToDevice));

  cublasHandle_t handle;
  CUBLAS_CHECK(cublasCreate(&handle));
  CUBLAS_CHECK(cublasSetMathMode(handle, CUBLAS_PEDANTIC_MATH));

  auto run_cublas = [&]() {
    CUBLAS_CHECK(cublasSgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N,
                             static_cast<int>(N), static_cast<int>(M),
                             static_cast<int>(K), &alpha, d_B,
                             static_cast<int>(N), d_A, static_cast<int>(K),
                             &beta, d_C, static_cast<int>(N)));
  };

  const double flops = 2.0 * M * N * K;

  BenchStats cublas_stats = benchmark_kernel(run_cublas, warmup, repeat);
  double cublas_gflops = flops / (cublas_stats.median_ms * 1e6);

  printf("Matrix size: M=%zu, N=%zu, K=%zu (warmup=%d, repeat=%d)\n", M, N, K,
         warmup, repeat);
  printf("%s\n", std::string(83, '-').c_str());
  printf("%-18s %11s %10s %9s %8s %11s %10s\n",
        "Kernel", "Median(ms)", "Mean(ms)", "Std(ms)", "SE(ms)", "GFLOPS", "% cuBLAS");
  printf("%s\n", std::string(83, '-').c_str());
  printf("%-18s %11.2f %10.2f %9.2f %8.2f %11.2f %9.2f%%\n",
        "cuBLAS", cublas_stats.median_ms, cublas_stats.mean_ms,
        cublas_stats.std_ms, cublas_stats.se_ms, cublas_gflops, 100.0);

  struct KernelEntry {
    std::string name;
    std::function<void()> launch;
  };

  std::vector<KernelEntry> kernels = {
      {"01_naive",
       [&]() {
         launch_naive_gemm<float>(static_cast<uint>(M), static_cast<uint>(N),
                                  static_cast<uint>(K), alpha, d_A, d_B, beta,
                                  d_C);
       }},
       {"02_smem_tiling",
       [&]() {
         launch_smem_tiling_gemm<float>(static_cast<uint>(M), static_cast<uint>(N),
                                  static_cast<uint>(K), alpha, d_A, d_B, beta,
                                  d_C);
       }}
  };

  for (const auto& k : kernels) {
    BenchStats stats = benchmark_kernel(k.launch, warmup, repeat);
    double gflops = flops / (stats.median_ms * 1e6);
    double pct = (gflops / cublas_gflops) * 100.0;

    printf("%-18s %11.2f %10.2f %9.2f %8.2f %11.2f %9.2f%%\n",
          k.name.c_str(), stats.median_ms, stats.mean_ms,
          stats.std_ms, stats.se_ms, gflops, pct);
  }

  printf("%s\n", std::string(83, '-').c_str());

  CUBLAS_CHECK(cublasDestroy(handle));
  CUDA_CHECK(cudaFree(d_A));
  CUDA_CHECK(cudaFree(d_B));
  CUDA_CHECK(cudaFree(d_C));

  return EXIT_SUCCESS;
}