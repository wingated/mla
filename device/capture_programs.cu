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

    // --- Mode 1: UV colors (no ray work needed) ---
    if (params.captureDebugMode == 1) {
        float4 pixel = make_float4(u, v, 0.0f, 1.0f);
        surf2Dwrite(pixel, params.emulsionSurface, idx.x * sizeof(float4), idx.y);
        return;
    }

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

    // Front hemisphere direction = -lensAxis = (0, 0, 1)
    float3 frontDir = -lensAxis;

    // --- Mode 2: Refracted direction (single deterministic ray) ---
    if (params.captureDebugMode == 2) {
        float3 frontPoint = lensCenter + frontDir * radius;
        float3 rayDir = normalize(frontPoint - emulsionPoint);
        float3 outwardNormal = normalize(frontPoint - lensCenter);
        float3 refractedDir;
        float4 pixel;
        if (!refract(rayDir, -outwardNormal, params.mla.ior, 1.0f, refractedDir)) {
            pixel = make_float4(1.0f, 0.0f, 0.0f, 1.0f); // red = TIR
        } else {
            pixel = make_float4(fabsf(refractedDir.x), fabsf(refractedDir.y),
                                fabsf(refractedDir.z), 1.0f);
        }
        surf2Dwrite(pixel, params.emulsionSurface, idx.x * sizeof(float4), idx.y);
        return;
    }

    // Initialize RNG
    unsigned int seed = idx.x + idx.y * dim.x;
    curandState rng;
    curand_init(seed, 0, 0, &rng);

    // Accumulate color by sampling points on the front hemisphere
    float3 colorSum = make_float3(0, 0, 0);
    int validSamples = 0;

    for (int s = 0; s < params.captureNumSamples; s++) {
        // Sample a random point on the front hemisphere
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
        if (!refract(rayDir, -outwardNormal, params.mla.ior, 1.0f, refractedDir)) {
            continue; // total internal reflection - skip
        }

        // Trace refracted ray into the scene
        float3 sceneColor = traceRadiance(params.sceneHandle,
                                          frontPoint + outwardNormal * 0.001f,
                                          refractedDir, 0);

        colorSum += sceneColor;
        validSamples++;
    }

    // Write output based on debug mode
    float4 pixel;
    if (params.captureDebugMode == 3) {
        // Hit classification: R=TIR ratio, G=valid ratio
        float validRatio = (float)validSamples / (float)params.captureNumSamples;
        pixel = make_float4(1.0f - validRatio, validRatio, 0.0f, 1.0f);
    } else if (params.captureDebugMode == 4) {
        // Valid sample ratio as grayscale brightness
        float brightness = (float)validSamples / (float)params.captureNumSamples;
        pixel = make_float4(brightness, brightness, brightness, 1.0f);
    } else {
        // Mode 0: normal capture
        float3 finalColor;
        if (validSamples > 0)
            finalColor = colorSum / (float)validSamples;
        else
            finalColor = make_float3(0, 0, 0);
        pixel = make_float4(finalColor.x, finalColor.y, finalColor.z, 1.0f);
    }
    surf2Dwrite(pixel, params.emulsionSurface, idx.x * sizeof(float4), idx.y);
}

// ---- Scene preview raygen ----
// Launch dimensions: (windowWidth, windowHeight)
// Generates camera rays and traces directly against scene geometry (no MLA)

extern "C" __global__ void __raygen__preview() {
    const uint3 idx = optixGetLaunchIndex();
    const uint3 dim = optixGetLaunchDimensions();

    // Generate camera ray
    const float u = ((float)idx.x + 0.5f) / (float)dim.x;
    const float v = ((float)idx.y + 0.5f) / (float)dim.y;

    float3 rayDir = normalize(
        params.camera.W +
        (2.0f * u - 1.0f) * params.camera.U +
        (2.0f * v - 1.0f) * params.camera.V
    );
    float3 rayOrigin = params.camera.eye;

    // Trace against scene geometry
    float3 color = traceRadiance(params.sceneHandle, rayOrigin, rayDir, 0);

    // Write to framebuffer
    const int fbIndex = idx.x + idx.y * dim.x;
    params.colorBuffer[fbIndex] = make_float4(color.x, color.y, color.z, 1.0f);
}

// ---- Capture scene closest-hit ----
// Hit on scene triangle - shading with optional reflections

extern "C" __global__ void __closesthit__capture_scene() {
    const SceneSBTData& data = *(const SceneSBTData*)optixGetSbtDataPointer();

    const float2 bary = optixGetTriangleBarycentrics();
    const uint3 triIdx = data.indices[optixGetPrimitiveIndex()];
    const int depth = getPayloadDepth();

    // Compute shading normal
    float3 N;
    if (data.normals != nullptr) {
        // Interpolate per-vertex normals using barycentrics
        float3 n0 = data.normals[triIdx.x];
        float3 n1 = data.normals[triIdx.y];
        float3 n2 = data.normals[triIdx.z];
        N = normalize(n0 * (1.0f - bary.x - bary.y) + n1 * bary.x + n2 * bary.y);
    } else {
        // Fall back to face normal from triangle edges
        float3 v0 = data.vertices[triIdx.x];
        float3 v1 = data.vertices[triIdx.y];
        float3 v2 = data.vertices[triIdx.z];
        float3 edge1 = v1 - v0;
        float3 edge2 = v2 - v0;
        N = normalize(cross(edge1, edge2));
    }

    // Flip normal to face incoming ray
    float3 rayDir = normalize(optixGetWorldRayDirection());
    if (dot(N, rayDir) > 0.0f) {
        N = -N;
    }

    // Compute hit point
    float3 hitP = optixGetWorldRayOrigin() + optixGetRayTmax() * rayDir;

    // Simple directional light from above-right
    float3 lightDir = normalize(make_float3(1, 1, 1));
    float NdotL = fmaxf(dot(N, lightDir), 0.0f);
    float3 diffuseColor = data.color * (0.3f + 0.7f * NdotL); // ambient + diffuse

    // Reflection
    float3 finalColor = diffuseColor;
    if (data.reflectivity > 0.0f && depth < params.maxBounceDepth) {
        float3 reflDir = reflect(rayDir, N);
        float3 reflColor = traceRadiance(params.sceneHandle,
                                         hitP + N * 0.001f,
                                         reflDir, depth + 1);
        finalColor = diffuseColor * (1.0f - data.reflectivity) + reflColor * data.reflectivity;
    }

    setPayloadColor(finalColor);
}

// ---- Capture miss ----
extern "C" __global__ void __miss__capture() {
    const float3 rayDir = optixGetWorldRayDirection();
    float3 color = sampleEnvMap(rayDir, params.envMapTexture);
    setPayloadColor(color);
}
