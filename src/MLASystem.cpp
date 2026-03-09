#include "MLASystem.h"
#include "OptixSetup.h"
#include "cuda_kernels.h"
#include <cmath>
#include <cstring>

void MLASystem::init(const MLAParams& params) {
    mlaParams = params;
    lenses.clear();

    // Generate hexagonal close-packed lens positions
    for (int row = 0; row < params.gridResY; row++) {
        for (int col = 0; col < params.gridResX; col++) {
            LensInfo lens;
            float pitch = params.lensPitch;
            float cx = col * pitch + (row % 2) * pitch * 0.5f;
            float cy = row * pitch * 0.866025403784f; // sqrt(3)/2
            float cz = 0.0f;
            lens.center = {
                params.mlaOrigin.x + cx,
                params.mlaOrigin.y + cy,
                params.mlaOrigin.z + cz
            };
            lens.indexX = col;
            lens.indexY = row;
            lenses.push_back(lens);
        }
    }

    atlasWidth  = params.gridResX * params.emulsionResX;
    atlasHeight = params.gridResY * params.emulsionResY;
}

OptixTraversableHandle MLASystem::buildGAS(OptixDeviceContext context) {
    // Build AABBs for each lens sphere
    std::vector<OptixAabb> aabbs(lenses.size());
    for (size_t i = 0; i < lenses.size(); i++) {
        float3 c = lenses[i].center;
        float  r = mlaParams.lensRadius;
        aabbs[i] = {
            c.x - r, c.y - r, c.z - r,
            c.x + r, c.y + r, c.z + r
        };
    }

    aabbBuffer.allocAndUpload(aabbs);

    // Build input - flags array must have numSbtRecords entries
    std::vector<uint32_t> inputFlags(lenses.size(), OPTIX_GEOMETRY_FLAG_NONE);

    OptixBuildInput buildInput = {};
    buildInput.type = OPTIX_BUILD_INPUT_TYPE_CUSTOM_PRIMITIVES;
    auto& customInput = buildInput.customPrimitiveArray;
    CUdeviceptr aabbPtr = aabbBuffer.devicePtr();
    customInput.aabbBuffers   = &aabbPtr;
    customInput.numPrimitives = (unsigned int)lenses.size();
    customInput.flags         = inputFlags.data();
    customInput.numSbtRecords = (unsigned int)lenses.size();

    // Per-primitive SBT index offset
    std::vector<uint32_t> sbtIndices(lenses.size());
    for (size_t i = 0; i < lenses.size(); i++)
        sbtIndices[i] = (uint32_t)i;

    CudaBuffer sbtIndexBuffer;
    sbtIndexBuffer.allocAndUpload(sbtIndices);
    customInput.sbtIndexOffsetBuffer       = sbtIndexBuffer.devicePtr();
    customInput.sbtIndexOffsetSizeInBytes  = sizeof(uint32_t);
    customInput.sbtIndexOffsetStrideInBytes = sizeof(uint32_t);

    // Compute memory requirements
    OptixAccelBuildOptions accelOptions = {};
    accelOptions.buildFlags = OPTIX_BUILD_FLAG_ALLOW_COMPACTION | OPTIX_BUILD_FLAG_PREFER_FAST_TRACE;
    accelOptions.operation  = OPTIX_BUILD_OPERATION_BUILD;

    OptixAccelBufferSizes bufferSizes;
    OPTIX_CHECK(optixAccelComputeMemoryUsage(
        context, &accelOptions, &buildInput, 1, &bufferSizes));

    gasTempBuffer.alloc(bufferSizes.tempSizeInBytes);
    gasBuffer.alloc(bufferSizes.outputSizeInBytes);

    // Build GAS
    OptixTraversableHandle handle = 0;
    OPTIX_CHECK(optixAccelBuild(
        context,
        0, // CUDA stream
        &accelOptions,
        &buildInput, 1,
        gasTempBuffer.devicePtr(), gasTempBuffer.size(),
        gasBuffer.devicePtr(), gasBuffer.size(),
        &handle,
        nullptr, 0 // no compacted size for now
    ));

    CUDA_CHECK(cudaDeviceSynchronize());
    return handle;
}

void MLASystem::allocateEmulsion() {
    freeEmulsion();

    // Create CUDA array
    cudaChannelFormatDesc channelDesc = cudaCreateChannelDesc<float4>();
    CUDA_CHECK(cudaMallocArray(&emulsionArray, &channelDesc,
                               atlasWidth, atlasHeight,
                               cudaArraySurfaceLoadStore));

    // Initialize with a per-lens checkerboard pattern for debugging
    {
        int emResX = mlaParams.emulsionResX;
        int emResY = mlaParams.emulsionResY;
        int checkerSize = 4; // texels per checker square

        std::vector<float4> initData(atlasWidth * atlasHeight);
        for (int y = 0; y < atlasHeight; y++) {
            int texelY = y % emResY;
            for (int x = 0; x < atlasWidth; x++) {
                int texelX = x % emResX;
                bool white = ((texelX / checkerSize) + (texelY / checkerSize)) % 2 == 0;
                float v = white ? 1.0f : 0.0f;
                initData[y * atlasWidth + x] = {v, v, v, 1.0f};
            }
        }

        size_t rowBytes = atlasWidth * sizeof(float4);
        CUDA_CHECK(cudaMemcpy2DToArray(emulsionArray, 0, 0,
                                       initData.data(), rowBytes,
                                       rowBytes, atlasHeight,
                                       cudaMemcpyHostToDevice));
    }

    // Create surface object for writing
    cudaResourceDesc resDesc = {};
    resDesc.resType = cudaResourceTypeArray;
    resDesc.res.array.array = emulsionArray;
    CUDA_CHECK(cudaCreateSurfaceObject(&emulsionSurface, &resDesc));

    // Create texture object for reading
    cudaTextureDesc texDesc = {};
    texDesc.addressMode[0]   = cudaAddressModeClamp;
    texDesc.addressMode[1]   = cudaAddressModeClamp;
    texDesc.filterMode        = cudaFilterModeLinear;
    texDesc.readMode          = cudaReadModeElementType;
    texDesc.normalizedCoords  = 1;

    CUDA_CHECK(cudaCreateTextureObject(&emulsionTexture, &resDesc, &texDesc, nullptr));

    // Allocate accumulation buffer (4 floats per texel: R, G, B, unused)
    accumBuffer.alloc(atlasWidth * atlasHeight * 4 * sizeof(float));
}

void MLASystem::zeroAccumBuffer() {
    if (accumBuffer.rawPtr()) {
        CUDA_CHECK(cudaMemset(accumBuffer.rawPtr(), 0,
                              atlasWidth * atlasHeight * 4 * sizeof(float)));
    }
}

void MLASystem::copyAccumToSurface(float exposure) {
    if (!accumBuffer.rawPtr() || !emulsionSurface) return;
    launchCopyAccumToSurface((float*)accumBuffer.rawPtr(),
                             emulsionSurface,
                             atlasWidth, atlasHeight, exposure);
}

void MLASystem::freeEmulsion() {
    if (emulsionTexture) {
        cudaDestroyTextureObject(emulsionTexture);
        emulsionTexture = 0;
    }
    if (emulsionSurface) {
        cudaDestroySurfaceObject(emulsionSurface);
        emulsionSurface = 0;
    }
    if (emulsionArray) {
        cudaFreeArray(emulsionArray);
        emulsionArray = nullptr;
    }
    accumBuffer.free();
}

void MLASystem::fillLensRecords(std::vector<LensHitRecord>& records, OptixProgramGroup hitgroup) {
    records.resize(lenses.size());
    for (size_t i = 0; i < lenses.size(); i++) {
        OPTIX_CHECK(optixSbtRecordPackHeader(hitgroup, &records[i]));

        records[i].data.center      = lenses[i].center;
        records[i].data.radius      = mlaParams.lensRadius;
        records[i].data.ior         = mlaParams.ior;
        records[i].data.lensIndexX  = lenses[i].indexX;
        records[i].data.lensIndexY  = lenses[i].indexY;
        records[i].data.emulsionResX = mlaParams.emulsionResX;
        records[i].data.emulsionResY = mlaParams.emulsionResY;
        records[i].data.atlasOffsetX = lenses[i].indexX * mlaParams.emulsionResX;
        records[i].data.atlasOffsetY = lenses[i].indexY * mlaParams.emulsionResY;
        records[i].data.atlasWidth   = atlasWidth;
        records[i].data.atlasHeight  = atlasHeight;
    }
}

void MLASystem::downloadEmulsion(std::vector<float4>& data) {
    data.resize(atlasWidth * atlasHeight);
    CUDA_CHECK(cudaMemcpy2DFromArray(
        data.data(), atlasWidth * sizeof(float4),
        emulsionArray, 0, 0,
        atlasWidth * sizeof(float4), atlasHeight,
        cudaMemcpyDeviceToHost));
}
