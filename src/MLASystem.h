#pragma once

#include <optix.h>
#include <vector>
#include "LaunchParams.h"
#include "CudaBuffer.h"

struct LensInfo {
    float3 center;
    int    indexX, indexY;
};

class MLASystem {
public:
    MLASystem() = default;

    void init(const MLAParams& params);

    // Build OptiX GAS for all lens spheres
    OptixTraversableHandle buildGAS(OptixDeviceContext context);

    // Allocate emulsion atlas (CUDA array + surface/texture objects)
    void allocateEmulsion();
    void freeEmulsion();

    // Getters
    const std::vector<LensInfo>& getLenses() const { return lenses; }
    const MLAParams& getParams() const { return mlaParams; }

    cudaSurfaceObject_t  getEmulsionSurface() const { return emulsionSurface; }
    cudaTextureObject_t  getEmulsionTexture() const { return emulsionTexture; }

    int getAtlasWidth()  const { return atlasWidth; }
    int getAtlasHeight() const { return atlasHeight; }

    // Accumulation buffer for forward splat capture
    float* getAccumBufferPtr() const { return (float*)accumBuffer.rawPtr(); }
    void   zeroAccumBuffer();
    void   copyAccumToSurface(float exposure);

    // Fill SBT hitgroup records for each lens
    void fillLensRecords(std::vector<LensHitRecord>& records, OptixProgramGroup hitgroup);

    // For downloading emulsion data for debug display
    void downloadEmulsion(std::vector<float4>& data);

private:
    MLAParams mlaParams{};
    std::vector<LensInfo> lenses;

    int atlasWidth  = 0;
    int atlasHeight = 0;

    // CUDA array for emulsion atlas
    cudaArray_t          emulsionArray   = nullptr;
    cudaSurfaceObject_t  emulsionSurface = 0;
    cudaTextureObject_t  emulsionTexture = 0;

    // Accumulation buffer for forward splat capture
    CudaBuffer accumBuffer;

    // OptiX GAS buffers
    CudaBuffer aabbBuffer;
    CudaBuffer gasBuffer;
    CudaBuffer gasTempBuffer;
};
