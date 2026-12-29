# GEMM Kernels benchmarking and testing

**Setup:** NVIDIA Tesla T4 (`sm_75`) · `M = N = K = 4096` · `FP32` · `alpha = 1.0, beta = 0.0` · `warmup = 5, repeat = 30`

| Kernel | Median (ms) | Mean (ms) | Std (ms) | SE (ms) | GFLOPS | % cuBLAS | Notes |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| cuBLAS | 32.55 | 32.54 | 0.35 | 0.06 | 4223.03 | 100.00% | Reference (cublasSgemm) |
| 01_naive | 261.23 | 261.37 | 0.92 | 0.17 | 526.13 | 12.46% | Global memory only, 32x32 blocks |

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
ctest --test-dir build --output-on-failure
```

### 5. Run benchmarks
```bash
./build/gemm_bench
```

## Requirements

- **NVIDIA GPU** with CUDA support
- **[CUDA Toolkit](https://developer.nvidia.com/cuda-downloads)** (includes `nvcc` and `cuBLAS`)
- **CMake** >= 3.24 (required for `CMAKE_CUDA_ARCHITECTURES=native`)
- **C++17** compatible compiler (`gcc`/`g++` on Linux or MSVC on Windows)
- **Git** & internet access (if CMake fetches GoogleTest automatically)