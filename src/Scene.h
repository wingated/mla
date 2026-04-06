#pragma once

#include <vector>
#include "backend/RayBackend.h"  // for Mesh, Vec3f, Vec3u

class Scene {
public:
    Scene() = default;

    // Create rich test scene with diverse geometry
    void createTestScene();

    const std::vector<Mesh>& getMeshes() const { return meshes; }

    // Primitive generators (triangle meshes with per-vertex normals)
    static Mesh createSphere(Vec3f center, float radius, Vec3f color,
                             float reflectivity, int slices = 32, int stacks = 16);
    static Mesh createCylinder(Vec3f base, float radius, float height, Vec3f color,
                               float reflectivity, int slices = 32);
    static Mesh createCone(Vec3f base, float radius, float height, Vec3f color,
                           float reflectivity, int slices = 32);
    static Mesh createPlane(Vec3f p0, Vec3f p1, Vec3f p2, Vec3f p3,
                            Vec3f color, float reflectivity);

private:
    std::vector<Mesh> meshes;
};
