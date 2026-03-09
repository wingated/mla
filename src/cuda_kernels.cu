#include <cuda_runtime.h>
#include <surface_indirect_functions.h>

__global__ void copyAccumToSurfaceKernel(float* accumBuffer, cudaSurfaceObject_t surface,
                                          int width, int height, float exposure) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= width || y >= height) return;

    int idx = (y * width + x) * 4;
    float r = accumBuffer[idx + 0] * exposure;
    float g = accumBuffer[idx + 1] * exposure;
    float b = accumBuffer[idx + 2] * exposure;

    float4 pixel = make_float4(r, g, b, 1.0f);
    surf2Dwrite(pixel, surface, x * (int)sizeof(float4), y);
}

void launchCopyAccumToSurface(float* accumBuffer, cudaSurfaceObject_t surface,
                               int width, int height, float exposure) {
    dim3 block(16, 16);
    dim3 grid((width + 15) / 16, (height + 15) / 16);
    copyAccumToSurfaceKernel<<<grid, block>>>(accumBuffer, surface, width, height, exposure);
    cudaDeviceSynchronize();
}
