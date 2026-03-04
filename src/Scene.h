#pragma once

#include <optix.h>
#include <vector>
#include "LaunchParams.h"
#include "CudaBuffer.h"

struct Mesh {
    std::vector<float3> vertices;
    std::vector<float3> normals;   // per-vertex normals (smooth shading)
    std::vector<uint3>  indices;
    float3 color;
    float  reflectivity = 0.0f;    // 0 = matte, 1 = perfect mirror
};

class Scene {
public:
    Scene() = default;

    // Create rich test scene with diverse geometry
    void createTestScene();

    // Build OptiX GAS for scene triangles
    OptixTraversableHandle buildGAS(OptixDeviceContext context);

    // Fill SBT hitgroup records
    void fillSceneRecords(std::vector<SceneHitRecord>& records, OptixProgramGroup hitgroup);

    const std::vector<Mesh>& getMeshes() const { return meshes; }

    // Primitive generators (triangle meshes with per-vertex normals)
    static Mesh createSphere(float3 center, float radius, float3 color,
                             float reflectivity, int slices = 32, int stacks = 16);
    static Mesh createCylinder(float3 base, float radius, float height, float3 color,
                               float reflectivity, int slices = 32);
    static Mesh createCone(float3 base, float radius, float height, float3 color,
                           float reflectivity, int slices = 32);
    static Mesh createPlane(float3 p0, float3 p1, float3 p2, float3 p3,
                            float3 color, float reflectivity);

private:
    std::vector<Mesh> meshes;

    // Per-mesh device buffers
    std::vector<CudaBuffer> d_vertices;
    std::vector<CudaBuffer> d_indices;
    std::vector<CudaBuffer> d_normals;

    CudaBuffer gasBuffer;
    CudaBuffer gasTempBuffer;
};
