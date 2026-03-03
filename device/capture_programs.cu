#include <optix.h>
#include <cuda_runtime.h>
#include <surface_indirect_functions.h>
#include <curand_kernel.h>
#include "LaunchParams.h"
#include "common_device.h"

extern "C" {
    __constant__ LaunchParams params;
}

// ---- Capture raygen ----
// Launch dimensions: (emulsionResX * gridResX, emulsionResY * gridResY)
// Each thread corresponds to one texel in the emulsion atlas

extern "C" __global__ void __raygen__capture() {
    const uint3 idx = optixGetLaunchIndex();
    const uint3 dim = optixGetLaunchDimensions();

    const int emResX = params.mla.emulsionResX;
    const int emResY = params.mla.emulsionResY;

    // Which lens are we in?
    const int lensX = idx.x / emResX;
    const int lensY = idx.y / emResY;

    if (lensX >= params.mla.gridResX || lensY >= params.mla.gridResY)
        return;

    // Which texel within this lens?
    const int texelX = idx.x % emResX;
    const int texelY = idx.y % emResY;

    // UV coordinates for this texel (center of texel)
    float u = ((float)texelX + 0.5f) / (float)emResX;
    float v = ((float)texelY + 0.5f) / (float)emResY;

    // Compute lens center in world space (hexagonal close-packing)
    float pitch = params.mla.lensPitch;
    float cx = lensX * pitch + (lensY % 2) * pitch * 0.5f;
    float cy = lensY * pitch * 0.866025f; // sqrt(3)/2
    float cz = 0.0f;
    float3 lensCenter = params.mla.mlaOrigin + make_float3(cx, cy, cz);
    float  radius = params.mla.lensRadius;

    // Lens axis: points from front toward back (emulsion side)
    // Convention: MLA faces -Z (scene is at +Z), emulsion is on -Z side
    // So lensAxis = (0, 0, -1) ... front = +Z side, back = -Z side
    float3 lensAxis = make_float3(0, 0, -1);

    // Map UV to a point on the back hemisphere
    float2 uv = make_float2(u, v);
    float3 backDir = emulsionUVtoDir(uv, lensAxis);
    float3 emulsionPoint = lensCenter + backDir * radius;

    // Initialize RNG
    unsigned int seed = idx.x + idx.y * dim.x;
    curandState rng;
    curand_init(seed, 0, 0, &rng);

    // Accumulate color by sampling points on the front hemisphere
    float3 colorSum = make_float3(0, 0, 0);
    int validSamples = 0;

    // Front hemisphere direction = -lensAxis = (0, 0, 1)
    float3 frontDir = -lensAxis;

    for (int s = 0; s < params.captureNumSamples; s++) {
        // Sample a random point on the front hemisphere
        // Using cosine-weighted hemisphere sampling
        float r1 = curand_uniform(&rng);
        float r2 = curand_uniform(&rng);

        // Uniform hemisphere sampling
        float sinTheta = sqrtf(1.0f - r1 * r1);
        float phi = 2.0f * CUDART_PI_F * r2;

        // Build local frame around frontDir
        float3 up;
        if (fabsf(frontDir.y) < 0.99f)
            up = make_float3(0, 1, 0);
        else
            up = make_float3(1, 0, 0);
        float3 right = normalize(cross(frontDir, up));
        up = normalize(cross(right, frontDir));

        float3 sampleDir = r1 * frontDir + sinTheta * (cosf(phi) * up + sinf(phi) * right);
        float3 frontPoint = lensCenter + normalize(sampleDir) * radius;

        // Ray from emulsion point toward front hemisphere point (through glass)
        float3 rayDir = normalize(frontPoint - emulsionPoint);

        // At the front surface, compute refraction from glass to air
        float3 outwardNormal = normalize(frontPoint - lensCenter);
        float3 refractedDir;
        if (!refract(rayDir, outwardNormal, params.mla.ior, 1.0f, refractedDir)) {
            continue; // total internal reflection - skip
        }

        // Trace refracted ray into the scene
        float3 sceneColor = traceRadiance(params.sceneHandle,
                                          frontPoint + outwardNormal * 0.001f,
                                          refractedDir);

        colorSum += sceneColor;
        validSamples++;
    }

    // Average
    float3 finalColor;
    if (validSamples > 0)
        finalColor = colorSum / (float)validSamples;
    else
        finalColor = make_float3(0, 0, 0);

    // Write to emulsion atlas surface
    float4 pixel = make_float4(finalColor.x, finalColor.y, finalColor.z, 1.0f);
    surf2Dwrite(pixel, params.emulsionSurface, idx.x * sizeof(float4), idx.y);
}

// ---- Capture scene closest-hit ----
// Hit on scene triangle - return the triangle's color

extern "C" __global__ void __closesthit__capture_scene() {
    const SceneSBTData& data = *(const SceneSBTData*)optixGetSbtDataPointer();

    // Simple: return the mesh color (no shading for now)
    // Could add lambertian shading later
    const float2 bary = optixGetTriangleBarycentrics();
    const uint3 triIdx = data.indices[optixGetPrimitiveIndex()];

    // Simple diffuse: just return the mesh color
    // Add some basic shading based on normal
    float3 v0 = data.vertices[triIdx.x];
    float3 v1 = data.vertices[triIdx.y];
    float3 v2 = data.vertices[triIdx.z];
    float3 edge1 = v1 - v0;
    float3 edge2 = v2 - v0;
    float3 N = normalize(cross(edge1, edge2));

    // Simple directional light from above-right
    float3 lightDir = normalize(make_float3(1, 1, 1));
    float NdotL = fmaxf(dot(N, lightDir), 0.0f);
    float3 color = data.color * (0.3f + 0.7f * NdotL); // ambient + diffuse

    setPayloadColor(color);
}

// ---- Capture miss ----
extern "C" __global__ void __miss__capture() {
    // Sky gradient background
    const float3 rayDir = optixGetWorldRayDirection();
    float t = 0.5f * (normalize(rayDir).y + 1.0f);
    float3 color = (1.0f - t) * make_float3(1, 1, 1) + t * make_float3(0.5f, 0.7f, 1.0f);
    setPayloadColor(color);
}
