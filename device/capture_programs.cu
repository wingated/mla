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

    // ================================================================
    // Debug modes (1-4): per-texel launch, (atlasX, atlasY) indexing
    // ================================================================
    if (params.captureDebugMode != 0) {
        const int emResX = params.mla.emulsionResX;
        const int emResY = params.mla.emulsionResY;

        const int lensX = idx.x / emResX;
        const int lensY = idx.y / emResY;
        if (lensX >= params.mla.gridResX || lensY >= params.mla.gridResY) return;

        const int texelX = idx.x % emResX;
        const int texelY = idx.y % emResY;
        float u = ((float)texelX + 0.5f) / (float)emResX;
        float v = ((float)texelY + 0.5f) / (float)emResY;

        if (!emulsionUVinDisk(u, v)) {
            surf2Dwrite(make_float4(0, 0, 0, 0), params.emulsionSurface,
                        idx.x * sizeof(float4), idx.y);
            return;
        }

        if (params.captureDebugMode == 1) {
            // UV colors
            surf2Dwrite(make_float4(u, v, 0.0f, 1.0f), params.emulsionSurface,
                        idx.x * sizeof(float4), idx.y);
            return;
        }

        // For modes 2-4, compute lens geometry
        float pitch = params.mla.lensPitch;
        float cx = lensX * pitch + (lensY % 2) * pitch * 0.5f;
        float cy = lensY * pitch * 0.866025f;
        float3 lensCenter = params.mla.mlaOrigin + make_float3(cx, cy, 0.0f);
        float  radius = params.mla.lensRadius;
        float3 lensAxis = make_float3(0, 0, -1);
        float3 frontDir = make_float3(0, 0, 1);

        float2 uv2 = make_float2(u, v);
        float3 backDir = emulsionUVtoDir(uv2, lensAxis);
        float3 emulsionPoint = lensCenter + backDir * radius;

        if (params.captureDebugMode == 2) {
            // Refracted direction
            float3 frontPoint = lensCenter + frontDir * radius;
            float3 rayDir = normalize(frontPoint - emulsionPoint);
            float3 outwardNormal = normalize(frontPoint - lensCenter);
            float3 refractedDir;
            float4 pixel;
            if (!refract(rayDir, -outwardNormal, params.mla.ior, 1.0f, refractedDir)) {
                pixel = make_float4(1.0f, 0.0f, 0.0f, 1.0f);
            } else {
                pixel = make_float4(fabsf(refractedDir.x), fabsf(refractedDir.y),
                                    fabsf(refractedDir.z), 1.0f);
            }
            surf2Dwrite(pixel, params.emulsionSurface, idx.x * sizeof(float4), idx.y);
            return;
        }

        // Modes 3-4: per-texel sampling for diagnostics
        curandState rng;
        curand_init(idx.x + idx.y * dim.x, 0, 0, &rng);
        int validSamples = 0;
        int numSamples = 32; // fixed for debug

        for (int s = 0; s < numSamples; s++) {
            float r1 = curand_uniform(&rng);
            float r2 = curand_uniform(&rng);
            float sinTheta = sqrtf(1.0f - r1 * r1);
            float phi = 2.0f * CUDART_PI_F * r2;

            float3 up = make_float3(0, 1, 0);
            float3 right = normalize(cross(frontDir, up));
            up = normalize(cross(right, frontDir));
            float3 sampleDir = r1 * frontDir + sinTheta * (cosf(phi) * up + sinf(phi) * right);
            float3 frontPoint = lensCenter + normalize(sampleDir) * radius;
            float3 rayDir = normalize(frontPoint - emulsionPoint);
            float3 outwardNormal = normalize(frontPoint - lensCenter);
            float3 refractedDir;
            if (refract(rayDir, -outwardNormal, params.mla.ior, 1.0f, refractedDir))
                validSamples++;
        }

        float4 pixel;
        float validRatio = (float)validSamples / (float)numSamples;
        if (params.captureDebugMode == 3)
            pixel = make_float4(1.0f - validRatio, validRatio, 0.0f, 1.0f);
        else
            pixel = make_float4(validRatio, validRatio, validRatio, 1.0f);
        surf2Dwrite(pixel, params.emulsionSurface, idx.x * sizeof(float4), idx.y);
        return;
    }

    // ================================================================
    // Mode 0: Forward splat capture
    // Launch dims: (samplesPerLens, numLenses)
    // idx.x = sample index, idx.y = lens index
    // ================================================================
    const int sampleIdx = idx.x;
    const int lensIdx   = idx.y;
    const int lensX = lensIdx % params.mla.gridResX;
    const int lensY = lensIdx / params.mla.gridResX;

    if (lensX >= params.mla.gridResX || lensY >= params.mla.gridResY) return;

    // Compute lens center
    float pitch = params.mla.lensPitch;
    float cx = lensX * pitch + (lensY % 2) * pitch * 0.5f;
    float cy = lensY * pitch * 0.866025f;
    float3 lensCenter = params.mla.mlaOrigin + make_float3(cx, cy, 0.0f);
    float  radius = params.mla.lensRadius;
    float3 lensAxis = make_float3(0, 0, -1);
    float3 frontDir = make_float3(0, 0, 1);

    // Initialize RNG (sampleOffset ensures unique seeds across batches)
    curandState rng;
    curand_init((sampleIdx + params.sampleOffset) + lensIdx * params.samplesPerLens, 0, 0, &rng);

    // 1. Pick a random point on the front hemisphere
    float r1 = curand_uniform(&rng);
    float r2 = curand_uniform(&rng);
    float sinTheta = sqrtf(1.0f - r1 * r1);
    float phi = 2.0f * CUDART_PI_F * r2;

    float3 up = make_float3(0, 1, 0);
    float3 right = normalize(cross(frontDir, up));
    up = normalize(cross(right, frontDir));

    float3 surfDir = r1 * frontDir + sinTheta * (cosf(phi) * up + sinf(phi) * right);
    float3 frontPoint = lensCenter + normalize(surfDir) * radius;
    float3 outwardNormal = normalize(frontPoint - lensCenter);

    // 2. Pick a random outgoing direction from that surface point
    //    (uniform hemisphere around outwardNormal)
    float d1 = curand_uniform(&rng);
    float d2 = curand_uniform(&rng);
    float dSinTheta = sqrtf(1.0f - d1 * d1);
    float dPhi = 2.0f * CUDART_PI_F * d2;

    // Build local frame around outwardNormal
    float3 nUp;
    if (fabsf(outwardNormal.y) < 0.99f)
        nUp = make_float3(0, 1, 0);
    else
        nUp = make_float3(1, 0, 0);
    float3 nRight = normalize(cross(outwardNormal, nUp));
    nUp = normalize(cross(nRight, outwardNormal));

    float3 outDir = d1 * outwardNormal + dSinTheta * (cosf(dPhi) * nUp + sinf(dPhi) * nRight);
    outDir = normalize(outDir);

    // 3. Trace into the scene to get radiance
    float3 sceneColor = traceRadiance(params.sceneHandle,
                                      frontPoint + outwardNormal * 0.001f,
                                      outDir, 0);

    // 4. Compute Fresnel transmission at the air-glass interface
    float cosI = dot(outDir, outwardNormal);
    float R = fresnelSchlick(cosI, 1.0f, params.mla.ior);
    float T = 1.0f - R;

    // 5. Refract the incoming direction from air → glass
    float3 inDir = -outDir; // light comes from outDir, enters as -outDir
    float3 glassDir;
    if (!refract(inDir, outwardNormal, 1.0f, params.mla.ior, glassDir)) {
        return; // Shouldn't happen for air→glass at valid angles
    }

    // 6. Trace inside sphere to find back hemisphere hit
    float tNear, tFar;
    if (!intersectSphere(frontPoint - outwardNormal * 0.0001f, glassDir,
                         lensCenter, radius, tNear, tFar)) {
        return;
    }
    float3 backHitP = frontPoint - outwardNormal * 0.0001f + glassDir * tFar;

    // 7. Check that we hit the back hemisphere
    float3 localP = normalize(backHitP - lensCenter);
    if (dot(localP, lensAxis) < 0.0f) {
        return; // Hit front hemisphere instead
    }

    // 8. Compute emulsion UV
    float2 emUV = emulsionUV(localP, lensAxis);

    // Check within stereographic disk
    if (!emulsionUVinDisk(emUV.x, emUV.y)) return;

    // 9. Convert to atlas texel coordinates
    int emResX = params.mla.emulsionResX;
    int emResY = params.mla.emulsionResY;
    int atlasOffsetX = lensX * emResX;
    int atlasOffsetY = lensY * emResY;
    int texelX = atlasOffsetX + min((int)(emUV.x * emResX), emResX - 1);
    int texelY = atlasOffsetY + min((int)(emUV.y * emResY), emResY - 1);

    // 10. Splat via atomicAdd (weighted by Fresnel transmission and cosine)
    float weight = T * cosI;
    int bufIdx = (texelY * params.accumWidth + texelX) * 4;
    atomicAdd(&params.accumBuffer[bufIdx + 0], sceneColor.x * weight);
    atomicAdd(&params.accumBuffer[bufIdx + 1], sceneColor.y * weight);
    atomicAdd(&params.accumBuffer[bufIdx + 2], sceneColor.z * weight);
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
