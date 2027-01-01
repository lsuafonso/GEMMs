# GEMM Kernels Benchmarking and Testing

**Setup:** NVIDIA Tesla T4 (`sm_75`) · `M = N = K = 4096` · `FP32` · `alpha = 1.0, beta = 0.0` · `warmup = 5, repeat = 30`

| Kernel | Median (ms) | Mean (ms) | Std (ms) | SE (ms) | GFLOPS | % cuBLAS | Notes |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| cuBLAS | 34.33 | 34.14 | 0.23 | 0.04 | 4003.87 | 100.00% | Reference (cublasSgemm) |
| 01_naive | 245.78 | 245.93 | 2.08 | 0.38 | 559.20 | 13.97% | Global memory only, 32x32 blocks |
| 02_smem_tiling | 171.22 | 171.01 | 0.68 | 0.12 | 802.70 | 20.05% | Shared memory tiling, 32x32 tiles |

## Build & Run

### 1. Clone the repository
```bash
git clone https://github.com/lsuafonso/GEMMs.git
cd GEMMs
```

### 2. Configure with CMake
CMake automatically detects your GPU architecture (`CMAKE_CUDA_ARCHITECTURES=native`).

```bash
cmake -B build -DCMAKE_BUILD_TYPE=Release
```

*(Optional: to target a specific compute capability manually, pass `-DCMAKE_CUDA_ARCHITECTURES=75` for T4, `86` for RTX 30xx, etc.)*

### 3. Build
```bash
cmake --build build -j
```

### 4. Run unit tests (GoogleTest)
```bash
./build/tests/gemm_tests
```

*(Optional: you can filter the tests with `--gtest_filter=[*FP32*|*BF16*]`)*

### 5. Run benchmarks
```bash
# Uses fp32 by default:
./build/gemm_bench

# To use bf16 use:
./build/gemm_bench --dtype bf16
```

## Requirements

- **NVIDIA GPU** with CUDA support
- **[CUDA Toolkit](https://developer.nvidia.com/cuda-downloads)** (includes `nvcc` and `cuBLAS`)
- **CMake** >= 3.24 (required for `CMAKE_CUDA_ARCHITECTURES=native`)
- **C++17** compatible compiler (`gcc`/`g++` on Linux or MSVC on Windows)
- **Git** & internet access (if CMake fetches GoogleTest automatically)
