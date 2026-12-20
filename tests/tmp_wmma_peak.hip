#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <cstdio>
using h8 = _Float16 __attribute__((ext_vector_type(8)));
using f8 = float __attribute__((ext_vector_type(8)));
using i2 = int __attribute__((ext_vector_type(2)));
using i8v = int __attribute__((ext_vector_type(8)));
__global__ __launch_bounds__(256) void fp16_kernel(__half* out, int iters) {
    h8 a = {1,0,1,0,1,0,1,0};
    h8 b = {1,1,1,1,1,1,1,1};
    f8 acc[8] = {};
    for (int it = 0; it < iters; ++it) {
        #pragma unroll
        for (int j = 0; j < 8; ++j)
            acc[j] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a, b, acc[j]);
    }
    float s=0; for (int j=0;j<8;j++) s += acc[j][0];
    if (threadIdx.x == 0 && blockIdx.x == 0) out[0] = __float2half(s);
}
__global__ __launch_bounds__(256) void i8_kernel(__half* out, int iters) {
    i2 a = {0x01010101, 0x01010101};
    i2 b = {0x01010101, 0x01010101};
    f8 acc[8] = {};
    for (int it = 0; it < iters; ++it) {
        #pragma unroll
        for (int j = 0; j < 8; ++j)
            acc[j] = __builtin_bit_cast(f8, __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(
                true, a, true, b, __builtin_bit_cast(i8v, acc[j]), false));
    }
    float s=0; for (int j=0;j<8;j++) s += __builtin_bit_cast(int, acc[j][0]);
    if (threadIdx.x == 0 && blockIdx.x == 0) out[0] = __float2half(s);
}
__global__ __launch_bounds__(256) void fp8_kernel(__half* out, int iters) {
    i2 a = {0x01010101, 0x01010101};
    i2 b = {0x01010101, 0x01010101};
    f8 acc[8] = {};
    for (int it = 0; it < iters; ++it) {
        #pragma unroll
        for (int j = 0; j < 8; ++j)
            acc[j] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a, b, acc[j]);
    }
    float s=0; for (int j=0;j<8;j++) s += acc[j][0];
    if (threadIdx.x == 0 && blockIdx.x == 0) out[0] = __float2half(s);
}
__global__ __launch_bounds__(256) void sim_kernel(__half* out, int reps, int barriers, int valu) {
    h8 a = {1,0,1,0,1,0,1,0};
    h8 b = {1,1,1,1,1,1,1,1};
    f8 acc[8] = {};
    __shared__ int s[256];
    int v = threadIdx.x;
    for (int r = 0; r < reps; ++r) {
        for (int kb = 0; kb < 64; ++kb) {
            if (barriers) __syncthreads();
            #pragma unroll
            for (int j = 0; j < 8; ++j)
                acc[j] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a, b, acc[j]);
            #pragma unroll 1
            for (int q = 0; q < valu; ++q) { v = v * 1664525u + 1013904223u; }
            if (barriers) __syncthreads();
        }
    }
    float sum=0; for (int j=0;j<8;j++) sum += acc[j][0];
    if (threadIdx.x==0 && blockIdx.x==0) out[0] = __float2half(sum);
    if (threadIdx.x==1) s[blockIdx.x & 255] = (int)sum + (v & 1);
}
template <typename F>
void run(const char* name, F kernel, int blocks, int iters) {
    __half* d_out=nullptr; hipMalloc(&d_out, 64);
    hipEvent_t e0,e1; hipEventCreate(&e0); hipEventCreate(&e1);
    kernel<<<dim3(blocks), dim3(256), 0, 0>>>(d_out, 100);
    hipDeviceSynchronize();
    hipEventRecord(e0);
    kernel<<<dim3(blocks), dim3(256), 0, 0>>>(d_out, iters);
    hipEventRecord(e1); hipEventSynchronize(e1);
    float ms=0; hipEventElapsedTime(&ms, e0, e1);
    double flops = (double)blocks * 8.0 * iters * 8.0 * 8192.0;
    printf("%-18s blocks=%4d : %.3f ms -> %.1f TFLOPs\n", name, blocks, ms, flops/1e12/(ms/1e3));
    hipFree(d_out);
}
int main() {
    for (int b : {64, 256, 1024}) run("fp16", fp16_kernel, b, 4000);
    for (int b : {64, 256, 1024}) run("int8", i8_kernel, b, 4000);
    for (int b : {256, 1024}) run("fp8", fp8_kernel, b, 4000);
    {
        __half* d_out=nullptr; hipMalloc(&d_out, 64);
        for (int bar : {0, 1}) {
            for (int blocks : {256, 2048}) {
                hipEvent_t e0,e1; hipEventCreate(&e0); hipEventCreate(&e1);
                sim_kernel<<<dim3(blocks), dim3(256), 0, 0>>>(d_out, 2, bar, 0);
                hipDeviceSynchronize();
                int reps = 200;
                hipEventRecord(e0);
                sim_kernel<<<dim3(blocks), dim3(256), 0, 0>>>(d_out, reps, bar, 80);
                hipEventRecord(e1); hipEventSynchronize(e1);
                float ms=0; hipEventElapsedTime(&ms, e0, e1);
                double flops = (double)blocks * 8.0 * reps * 64.0 * 8.0 * 8192.0;
                printf("sim bar=%d blocks=%4d : %.2f ms -> %.1f TFLOPs\n", bar, blocks, ms, flops/1e12/(ms/1e3));
            }
        }
        hipFree(d_out);
    }
    return 0;
}
