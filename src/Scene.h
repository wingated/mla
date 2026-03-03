#pragma once

#include <optix.h>
#include <vector>
#include "LaunchParams.h"
#include "CudaBuffer.h"

struct Mesh {
    std::vector<float3> vertices;
    std::vector<uint3>  indices;
    float3 color;
};

class Scene {
public:
    Scene() = default;

    // Create test scene: colored planes at different depths
    void createTestScene();

    // Build OptiX GAS for scene triangles
    OptixTraversableHandle buildGAS(OptixDeviceContext context);

    // Fill SBT hitgroup records
    void fillSceneRecords(std::vector<SceneHitRecord>& records, OptixProgramGroup hitgroup);

    const std::vector<Mesh>& getMeshes() const { return meshes; }

private:
    std::vector<Mesh> meshes;

    // Per-mesh device buffers
    std::vector<CudaBuffer> d_vertices;
    std::vector<CudaBuffer> d_indices;

    CudaBuffer gasBuffer;
    CudaBuffer gasTempBuffer;
};
