# CUDA Programming Tutorial

This tutorial summarizes key concepts, code examples, and practical tips for getting started with CUDA programming. It covers host/device separation, kernel execution, thread hierarchy, memory management, and function qualifiers.

---

## 1. Getting Started

### Requirements

* NVIDIA GPU with CUDA support (check compute capability)
* CUDA Toolkit installed
* `nvcc` compiler

### Checking your GPU

```bash
nvidia-smi
```

Check the compute capability for proper compilation flags.

### Compilation

For GeForce 940MX (compute capability 5.0):

```bash
nvcc add.cu -o add -gencode arch=compute_50,code=sm_50 -gencode arch=compute_50,code=compute_50
```

For multiple GPUs (optional):

```bash
nvcc add.cu -o add \
    -gencode arch=compute_50,code=sm_50 \
    -gencode arch=compute_50,code=compute_50 \
    -gencode arch=compute_61,code=sm_61 \
    -gencode arch=compute_61,code=compute_61
```

### Running

```bash
./add
```

Expected output for the sample vector addition:

```
Result array: 0 3 6 9 12 15 18 21 24 27 30 33 36 39 42 45
```

---

## 2. Example Code Explained

### Vector Addition Kernel

```cpp
__global__ void add(int* a, int* b, int* c, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        c[idx] = a[idx] + b[idx];
    }
}
```

* `__global__` marks this function as a **kernel**, run on GPU and launched from CPU.
* `idx` calculates the **unique thread ID** within the grid.
* `if (idx < n)` ensures no out-of-bounds access.

### Host Code Key Points

* `cudaMalloc` allocates GPU memory.
* `cudaMemcpy` transfers data between host (CPU) and device (GPU).
* `add<<<blocks, threadsPerBlock>>>(...)` launches kernel with specific **grid and block sizes**.
* `cudaDeviceSynchronize()` ensures the kernel finishes before copying results back.
* Error checking using a macro (`CHECK`) ensures all CUDA calls are successful.

---

## 3. CUDA Concepts Covered

| Concept           | Notes                                        |
| ----------------- | -------------------------------------------- |
| Host vs Device    | `main()` runs on CPU, kernel runs on GPU     |
| Kernel Launch     | `<<<blocks, threads>>>` syntax               |
| Thread Indexing   | `threadIdx.x`, `blockIdx.x`, `blockDim.x`    |
| Grid and Block    | Organize threads for massive parallelism     |
| Memory Management | `cudaMalloc`, `cudaMemcpy`, `cudaFree`       |
| Synchronization   | `cudaDeviceSynchronize()` ensures completion |
| Error Handling    | `CHECK()` macro prints detailed errors       |
| Boundary Check    | Ensures threads do not access invalid memory |

---

## 4. Thread and Block Hierarchy

* **Thread**: smallest logical unit executing kernel code once.
* **Warp**: 32 threads executing in lockstep on the GPU.
* **Block**: group of threads that share resources and can synchronize.
* **Grid**: collection of blocks for the entire kernel launch.

Visual hierarchy:

```
Grid
 └── Block
      └── Warp
           └── Thread
```

---

## 5. CUDA Function Qualifiers

| Qualifier                      | Runs On | Called From | Notes                                   |
| ------------------------------ | ------- | ----------- | --------------------------------------- |
| `__global__`                   | GPU     | CPU         | Kernel, void return, multi-threaded     |
| `__device__`                   | GPU     | GPU         | Device-only functions                   |
| `__host__`                     | CPU     | CPU         | Normal C++ functions                    |
| `__host__ __device__`          | CPU/GPU | CPU/GPU     | Shared function between host and device |
| `__device__ __forceinline__`   | GPU     | GPU         | Inlined device function                 |
| `__global__ __launch_bounds__` | GPU     | CPU         | Kernel with occupancy hints             |

**Rules:**

* `__global__` must return `void`.
* Device code cannot call standard C++ libraries like `<iostream>`.
* Kernel launches are asynchronous; synchronize before reading results.

---

## 6. Next Topics to Learn

1. Warps and SIMT execution (understand divergence)
2. Shared memory usage for block-level optimization
3. Memory coalescing for performance
4. Registers and occupancy management
5. Streams and concurrency
6. Atomic operations for safe memory updates
7. Advanced kernels: reduction, scan, matrix multiplication
8. Profiling tools: Nsight Compute / Nsight Systems
9. Error handling and debugging: `cuda-gdb`, `cuda-memcheck`

---

## 7. Tips

* Always check all CUDA API calls and kernel launches.
* Use multiples of 32 threads per block to fully utilize warps.
* Start with small arrays, then scale to larger workloads to observe GPU speedup.
* Remember: GPU is optimized for **massive parallelism**, not small tasks.
* Visualize memory movement: host → device → GPU computation → device → host.

---

This tutorial provides a solid foundation for **writing, running, and debugging CUDA programs**, and sets the stage for intermediate and advanced GPU programming topics.

