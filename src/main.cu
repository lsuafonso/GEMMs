/**
 * @file main.cu
 * @author lsuafonso
 * @brief Main of the program that makes the benchmarking
 * @version 1.0
 * @date 2027-01-01
 */

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <functional>
#include <random>
#include <string>
#include <type_traits>
#include <vector>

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
 * @brief Make a benchmark of the kernel using warmup and repetition.
 * @param launch The kernel to launch.
 * @param warmup The amount of launches to warmup the GPU.
 * @param repeat The launch repetitions of the kernels after the warmup.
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

template<typename T>
void run_bench(const char* dtype_name) {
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

  std::vector<T> h_A(size_A);
  std::vector<T> h_B(size_B);
  for (T& v : h_A) v = from_float<T>(dist(rng));
  for (T& v : h_B) v = from_float<T>(dist(rng));

  T *d_A = nullptr, *d_B = nullptr, *d_C = nullptr;
  CUDA_CHECK(cudaMalloc(&d_A, size_A * sizeof(T)));
  CUDA_CHECK(cudaMalloc(&d_B, size_B * sizeof(T)));
  CUDA_CHECK(cudaMalloc(&d_C, size_C * sizeof(T)));
  CUDA_CHECK(cudaMemset(d_C, 0, size_C * sizeof(T)));

  CUDA_CHECK(cudaMemcpy(d_A, h_A.data(), size_A * sizeof(T),
                        cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_B, h_B.data(), size_B * sizeof(T),
                        cudaMemcpyHostToDevice));

  cublasHandle_t handle;
  CUBLAS_CHECK(cublasCreate(&handle));
  if constexpr (std::is_same_v<T, float>) {
    CUBLAS_CHECK(cublasSetMathMode(handle, CUBLAS_PEDANTIC_MATH));
  }

  auto run_cublas = [&]() {
    if constexpr (std::is_same_v<T, __nv_bfloat16>) {
      CUBLAS_CHECK(cublasGemmEx(
          handle, CUBLAS_OP_N, CUBLAS_OP_N, static_cast<int>(N),
          static_cast<int>(M), static_cast<int>(K), &alpha, d_B, CUDA_R_16BF,
          static_cast<int>(N), d_A, CUDA_R_16BF, static_cast<int>(K), &beta,
          d_C, CUDA_R_16BF, static_cast<int>(N), CUBLAS_COMPUTE_32F,
          CUBLAS_GEMM_DEFAULT));
    } else {
      CUBLAS_CHECK(cublasSgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N,
                               static_cast<int>(N), static_cast<int>(M),
                               static_cast<int>(K), &alpha, d_B,
                               static_cast<int>(N), d_A, static_cast<int>(K),
                               &beta, d_C, static_cast<int>(N)));
    }
  };

  const double flops = 2.0 * M * N * K;

  BenchStats cublas_stats = benchmark_kernel(run_cublas, warmup, repeat);
  double cublas_gflops = flops / (cublas_stats.median_ms * 1e6);

  printf("Dtype: %s | Matrix size: M=%zu, N=%zu, K=%zu (warmup=%d, repeat=%d)\n",
         dtype_name, M, N, K, warmup, repeat);
  printf("%s\n", std::string(83, '-').c_str());
  printf("%-18s %11s %10s %9s %8s %11s %10s\n", "Kernel", "Median(ms)",
         "Mean(ms)", "Std(ms)", "SE(ms)", "GFLOPS", "% cuBLAS");
  printf("%s\n", std::string(83, '-').c_str());
  printf("%-18s %11.2f %10.2f %9.2f %8.2f %11.2f %9.2f%%\n", "cuBLAS",
         cublas_stats.median_ms, cublas_stats.mean_ms, cublas_stats.std_ms,
         cublas_stats.se_ms, cublas_gflops, 100.0);

  struct KernelEntry {
    std::string name;
    std::function<void()> launch;
  };

  std::vector<KernelEntry> kernels = {
      {"01_naive",
       [&]() {
         launch_naive_gemm<T>(static_cast<uint>(M), static_cast<uint>(N),
                              static_cast<uint>(K), alpha, d_A, d_B, beta, d_C);
       }},
      {"02_smem_tiling",
       [&]() {
         launch_smem_tiling_gemm<T>(static_cast<uint>(M), static_cast<uint>(N),
                                    static_cast<uint>(K), alpha, d_A, d_B, beta,
                                    d_C);
       }}};

  for (const auto& k : kernels) {
    BenchStats stats = benchmark_kernel(k.launch, warmup, repeat);
    double gflops = flops / (stats.median_ms * 1e6);
    double pct = (gflops / cublas_gflops) * 100.0;

    printf("%-18s %11.2f %10.2f %9.2f %8.2f %11.2f %9.2f%%\n", k.name.c_str(),
           stats.median_ms, stats.mean_ms, stats.std_ms, stats.se_ms, gflops,
           pct);
  }

  printf("%s\n", std::string(83, '-').c_str());

  CUBLAS_CHECK(cublasDestroy(handle));
  CUDA_CHECK(cudaFree(d_A));
  CUDA_CHECK(cudaFree(d_B));
  CUDA_CHECK(cudaFree(d_C));
}

int main(int argc, char** argv) {
  std::string dtype = "fp32";

  for (int i = 1; i < argc; ++i) {
    std::string arg = argv[i];
    if (arg == "--dtype" && i + 1 < argc) {
      dtype = argv[++i];
    } else if (arg == "--help" || arg == "-h") {
      printf("Usage: %s [--dtype fp32|bf16]\n", argv[0]);
      return EXIT_SUCCESS;
    } else {
      fprintf(stderr, "Unknown argument: %s\nUsage: %s [--dtype fp32|bf16]\n",
              arg.c_str(), argv[0]);
      return EXIT_FAILURE;
    }
  }

  if (dtype == "fp32") {
    run_bench<float>("FP32");
  } else if (dtype == "bf16") {
    int device = 0;
    CUDA_CHECK(cudaGetDevice(&device));
    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, device));

    if (prop.major < 8) {
      fprintf(stderr,
              "Error: BF16 benchmark requires Compute Capability >= 8.0 "
              "(Actual GPU: %s, sm_%d%d).\n",
              prop.name, prop.major, prop.minor);
      return EXIT_FAILURE;
    }

    run_bench<__nv_bfloat16>("BF16");
  } else {
    fprintf(stderr, "Error: unsupported dtype '%s'. Use 'fp32' or 'bf16'.\n",
            dtype.c_str());
    return EXIT_FAILURE;
  }

  return EXIT_SUCCESS;
}