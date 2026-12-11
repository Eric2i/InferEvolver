// Hardware probe: device properties, sustained DRAM read bandwidth, kernel launch overhead. Prints one JSON line.
#include <cstdio>
#include <cuda_runtime.h>

__global__ void read_all(const int4 *p, size_t n, int *out) {
    int4 acc = {0, 0, 0, 0};
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) {
        int4 v = __ldcs(p + i);
        acc.x ^= v.x; acc.y ^= v.y; acc.z ^= v.z; acc.w ^= v.w;
    }
    if ((acc.x ^ acc.y ^ acc.z ^ acc.w) == 0x7f3a19c5) *out = 1;  // keep the loads alive
}
__global__ void empty() {}

int main() {
    cudaDeviceProp pr;
    cudaGetDeviceProperties(&pr, 0);
    const size_t bytes = 2ull << 30;
    int4 *p; int *o;
    if (cudaMalloc(&p, bytes) != cudaSuccess || cudaMalloc(&o, 4) != cudaSuccess) { printf("{\"error\":\"alloc\"}\n"); return 1; }
    cudaMemset(p, 1, bytes);
    cudaEvent_t a, b; cudaEventCreate(&a); cudaEventCreate(&b);
    float best = 1e30f, ms;
    for (int blocks_per_sm : {4, 8, 16}) {
        for (int r = 0; r < 6; r++) {
            cudaEventRecord(a);
            read_all<<<pr.multiProcessorCount * blocks_per_sm, 512>>>(p, bytes / 16, o);
            cudaEventRecord(b); cudaEventSynchronize(b);
            cudaEventElapsedTime(&ms, a, b);
            if (r > 0 && ms < best) best = ms;
        }
    }
    // launch overhead: back-to-back empty kernels on one stream, and the same through a CUDA graph
    const int N = 2000;
    cudaEventRecord(a);
    for (int i = 0; i < N; i++) empty<<<1, 32>>>();
    cudaEventRecord(b); cudaEventSynchronize(b); cudaEventElapsedTime(&ms, a, b);
    float launch_us = ms * 1000 / N;
    cudaStream_t s; cudaStreamCreate(&s);
    cudaGraph_t g; cudaGraphExec_t ge;
    cudaStreamBeginCapture(s, cudaStreamCaptureModeGlobal);
    for (int i = 0; i < N; i++) empty<<<1, 32, 0, s>>>();
    cudaStreamEndCapture(s, &g);
    cudaGraphInstantiate(&ge, g, 0);
    cudaGraphLaunch(ge, s); cudaStreamSynchronize(s);
    cudaEventRecord(a, s); cudaGraphLaunch(ge, s); cudaEventRecord(b, s); cudaEventSynchronize(b);
    cudaEventElapsedTime(&ms, a, b);
    float graph_us = ms * 1000 / N;
    printf("{\"name\":\"%s\",\"cc\":\"%d.%d\",\"sm_count\":%d,\"l2_bytes\":%d,\"mem_bytes\":%zu,"
           "\"read_gbps\":%.1f,\"launch_us\":%.2f,\"graph_node_us\":%.2f}\n",
           pr.name, pr.major, pr.minor, pr.multiProcessorCount, pr.l2CacheSize, pr.totalGlobalMem,
           bytes / best / 1e6, launch_us, graph_us);
    return 0;
}
