#include <optix.h>
#include <cuda_runtime.h>
#include <texture_indirect_functions.h>
#include <curand_kernel.h>
#include "LaunchParams.h"
#include "common_device.h"

extern "C" {
    __constant__ LaunchParams params;
}

// ---- Playback raygen ----
// Launch dimensions: (windowWidth, windowHeight)
// Generates camera rays and traces against MLA spheres

extern "C" __global__ void __raygen__playback() {
    const uint3 idx = optixGetLaunchIndex();
    const uint3 dim = optixGetLaunchDimensions();
    const float3 rayOrigin = params.camera.eye;
    const int spp = params.playbackSPP;

    float3 accum = make_float3(0, 0, 0);
    float accumAlpha = 0.0f;

    // Initialize RNG for jittering
    curandState rng;
    curand_init(idx.x + idx.y * dim.x, 0, 0, &rng);

    for (int s = 0; s < spp; s++) {
        // Jitter within the pixel (uniform random offset)
        float jx = (spp == 1) ? 0.5f : curand_uniform(&rng);
        float jy = (spp == 1) ? 0.5f : curand_uniform(&rng);
        float u = ((float)idx.x + jx) / (float)dim.x;
        float v = ((float)idx.y + jy) / (float)dim.y;

        float3 rayDir = normalize(
            params.camera.W +
            (2.0f * u - 1.0f) * params.camera.U +
            (2.0f * v - 1.0f) * params.camera.V
        );

        unsigned int p0 = 0, p1 = 0, p2 = 0, p3 = 0;
        optixTrace(
            params.mlaHandle,
            rayOrigin,
            rayDir,
            0.001f,
            1e16f,
            0.0f,
            OptixVisibilityMask(0xFF),
            OPTIX_RAY_FLAG_NONE,
            0, 1, 0,
            p0, p1, p2, p3
        );

        accum.x += __uint_as_float(p0);
        accum.y += __uint_as_float(p1);
        accum.z += __uint_as_float(p2);
        accumAlpha += __uint_as_float(p3);
    }

    float invSPP = 1.0f / (float)spp;
    accum.x *= invSPP;
    accum.y *= invSPP;
    accum.z *= invSPP;
    accumAlpha *= invSPP;

    const int fbIndex = idx.x + idx.y * dim.x;
    params.colorBuffer[fbIndex] = make_float4(accum.x, accum.y, accum.z, accumAlpha);
}

// ---- Playback MLA closest-hit ----
// Hit on an MLA sphere front surface: refract into glass, find back hemisphere hit,
// sample emulsion texture

extern "C" __global__ void __closesthit__playback_mla() {
    const LensSBTData& lens = *(const LensSBTData*)optixGetSbtDataPointer();

    // Get hit info
    const float3 rayOrigin = optixGetWorldRayOrigin();
    const float3 rayDir    = normalize(optixGetWorldRayDirection());
    const float  tHit      = optixGetRayTmax();
    const int    hitKind   = optixGetHitKind();

    float3 hitP = rayOrigin + rayDir * tHit;

    // Outward-pointing normal at the front surface
    float3 outwardNormal = normalize(hitP - lens.center);

    // Refract from air (1.0) into glass (IOR)
    float cosI = -dot(rayDir, outwardNormal); // cosine of incidence angle (from outside)
    float3 refractedDir;
    if (!refract(rayDir, outwardNormal, 1.0f, lens.ior, refractedDir)) {
        // Total internal reflection (shouldn't happen for air->glass normally)
        // Return a dark color
        setPayloadColor(make_float3(0.05f, 0.05f, 0.05f));
        optixSetPayload_3(__float_as_uint(1.0f));
        return;
    }

    // Fresnel transmission at the air-glass interface
    float fresnelR = fresnelSchlick(cosI, 1.0f, lens.ior);
    float fresnelT = 1.0f - fresnelR;

    // Now trace the refracted ray inside the sphere to find the back hemisphere hit
    float tNear, tFar;
    if (!intersectSphere(hitP + refractedDir * 0.0001f, refractedDir,
                         lens.center, lens.radius, tNear, tFar)) {
        // Should not happen - we're inside the sphere
        setPayloadColor(make_float3(1, 0, 1)); // debug magenta
        optixSetPayload_3(__float_as_uint(1.0f));
        return;
    }

    // tFar is the exit point (back hemisphere)
    float3 backHitP = hitP + refractedDir * (0.0001f + tFar);

    // Compute emulsion UV from the back hemisphere hit point
    float3 localP = normalize(backHitP - lens.center);

    // Lens axis: front = +Z, back = -Z (emulsion side)
    float3 lensAxis = make_float3(0, 0, -1);

    // Check that we actually hit the back hemisphere (dot with lensAxis > 0)
    if (dot(localP, lensAxis) < 0.0f) {
        // Hit the front hemisphere again somehow - return dark
        setPayloadColor(make_float3(0.1f, 0.1f, 0.1f));
        optixSetPayload_3(__float_as_uint(1.0f));
        return;
    }

    float3 lookupP = localP;
    if (params.flipEmulsionX) lookupP.x = -lookupP.x;
    if (params.flipEmulsionY) lookupP.y = -lookupP.y;
    float2 uv = emulsionUV(lookupP, lensAxis);

    // Map to atlas coordinates
    float atlasU = ((float)lens.atlasOffsetX + uv.x * (float)lens.emulsionResX)
                   / (float)lens.atlasWidth;
    float atlasV = ((float)lens.atlasOffsetY + uv.y * (float)lens.emulsionResY)
                   / (float)lens.atlasHeight;

    // Sample emulsion texture, attenuated by Fresnel transmission at entry
    float4 texColor = tex2D<float4>(params.emulsionTexture, atlasU, atlasV);

    setPayloadColor(make_float3(texColor.x * fresnelT, texColor.y * fresnelT, texColor.z * fresnelT));
    optixSetPayload_3(__float_as_uint(fresnelT)); // alpha follows Fresnel
}

// ---- Playback miss ----
extern "C" __global__ void __miss__playback() {
    if (params.transparentMiss) {
        // Compositing mode: write transparent so scene shows through
        setPayloadColor(make_float3(0, 0, 0));
        optixSetPayload_3(__float_as_uint(0.0f));
    } else {
        // Standalone mode: HDR environment map background
        const float3 rayDir = optixGetWorldRayDirection();
        float3 color = sampleEnvMap(rayDir, params.envMapTexture);
        setPayloadColor(color);
        optixSetPayload_3(__float_as_uint(1.0f));
    }
}
