#pragma once

#include "vecmath.h"
#include "BVH.h"
#include "Image.h"
#include "LaunchParams.h"
#include <vector>
#include <random>

class Scene;
class MLASystem;

class Raytracer {
public:
    Raytracer() = default;
    ~Raytracer() = default;

    void init();

    // Build BVH from scene triangles
    void buildScene(Scene& scene);

    // Capture: trace rays from lens front surface into scene, splat onto emulsion
    void capture(MLASystem& mla, const LaunchParams& params);

    // Playback: trace camera rays against MLA, sample emulsion
    void playback(const LaunchParams& params, Image& framebuffer);

    // Preview: trace camera rays against scene (no MLA)
    void preview(const LaunchParams& params, Image& framebuffer);

private:
    // Scene data
    BVH sceneBVH;
    std::vector<BVHTriangle> triangles;

    // Per-mesh material data (indexed by meshIndex)
    struct MeshMaterial {
        float3 color;
        float reflectivity;
    };
    std::vector<MeshMaterial> meshMaterials;

    // Per-mesh geometry data for normal interpolation
    struct MeshGeometry {
        const float3* vertices;
        const float3* normals;
        const uint3*  indices;
    };
    std::vector<MeshGeometry> meshGeometry;

    // Shading
    float3 shadeScene(float3 rayOrigin, float3 rayDir, int depth,
                      const LaunchParams& params);
    float3 shadeHit(const HitRecord& hit, float3 rayOrigin, float3 rayDir,
                    int depth, const LaunchParams& params);
    float3 sampleEnvMap(float3 rayDir, const Image* envMap);

    // Optics (ported from common_device.h)
    static bool refract(float3 I, float3 N, float n1, float n2, float3& refracted);
    static float fresnelSchlick(float cosTheta, float n1, float n2);
    static bool intersectSphere(float3 rayOrigin, float3 rayDir,
                                float3 center, float radius,
                                float& tNear, float& tFar);

    struct ConcentricLensResult {
        float3 backHitP;
        float fresnelT;
        bool valid;
    };

    static ConcentricLensResult traceConcentricLens(
        float3 entryPoint, float3 incomingDir, float3 center,
        const float* radii, const float* iors, int numShells);

    static float2 emulsionUV(float3 localP, float3 lensAxis);
    static float3 emulsionUVtoDir(float2 uv, float3 lensAxis);
    static bool emulsionUVinDisk(float u, float v);
};
