#include <iostream>
#include <cuda_runtime.h>

// Macro to check CUDA calls for errors
#define CHECK(call)                                                      \
{                                                                        \
    cudaError_t err = call;                                              \
    if (err != cudaSuccess) {                                            \
        std::cerr << "CUDA error: " << cudaGetErrorString(err)           \
                  << " at " << __FILE__ << ":" << __LINE__ << std::endl;\
        exit(EXIT_FAILURE);                                              \
    }                                                                    \
}

// Kernel: runs on GPU
__global__ void add(int* a, int* b, int* c, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        c[idx] = a[idx] + b[idx];
    }
}

int main() {
    int n = 16;
    int size = n * sizeof(int);

    // Host arrays (CPU)
    int h_a[16], h_b[16], h_c[16];

    for (int i = 0; i < n; i++) {
        h_a[i] = i;
        h_b[i] = 2 * i;
    }

    // Device pointers (GPU)
    int *d_a, *d_b, *d_c;

    // Allocate GPU memory with error checking
    CHECK(cudaMalloc(&d_a, size));
    CHECK(cudaMalloc(&d_b, size));
    CHECK(cudaMalloc(&d_c, size));

    // Copy data CPU -> GPU
    CHECK(cudaMemcpy(d_a, h_a, size, cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(d_b, h_b, size, cudaMemcpyHostToDevice));

    // Launch kernel
    int threadsPerBlock = 256;
    int blocks = (n + threadsPerBlock - 1) / threadsPerBlock;

    add<<<blocks, threadsPerBlock>>>(d_a, d_b, d_c, n);

    // Check for kernel launch errors
    CHECK(cudaGetLastError());

    // Synchronize to make sure kernel is finished
    CHECK(cudaDeviceSynchronize());

    // Copy result GPU -> CPU
    CHECK(cudaMemcpy(h_c, d_c, size, cudaMemcpyDeviceToHost));

    // Print result
    std::cout << "Result array: ";
    for (int i = 0; i < n; i++) {
        std::cout << h_c[i] << " ";
    }
    std::cout << std::endl;

    // Free GPU memory
    CHECK(cudaFree(d_a));
    CHECK(cudaFree(d_b));
    CHECK(cudaFree(d_c));

    return 0;
}
