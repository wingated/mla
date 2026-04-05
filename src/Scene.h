#pragma once

#include "vecmath.h"
#include <vector>

struct Mesh {
    std::vector<float3> vertices;
    std::vector<float3> normals;
    std::vector<uint3>  indices;
    float3 color;
    float  reflectivity = 0.0f;
};

class Scene {
public:
    Scene() = default;

    void createTestScene();

    const std::vector<Mesh>& getMeshes() const { return meshes; }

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
};
