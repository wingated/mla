#include <optix.h>
#include <cuda_runtime.h>
#include <texture_indirect_functions.h>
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

    // Generate camera ray
    const float u = ((float)idx.x + 0.5f) / (float)dim.x;
    const float v = ((float)idx.y + 0.5f) / (float)dim.y;

    float3 rayDir = normalize(
        params.camera.W +
        (2.0f * u - 1.0f) * params.camera.U +
        (2.0f * v - 1.0f) * params.camera.V
    );
    float3 rayOrigin = params.camera.eye;

    // Trace against MLA sphere geometry
    // p3 carries alpha (1.0 = hit, 0.0 = miss when compositing)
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
        0,       // SBT offset
        1,       // SBT stride
        0,       // miss SBT index
        p0, p1, p2, p3
    );

    float3 color = make_float3(
        __uint_as_float(p0),
        __uint_as_float(p1),
        __uint_as_float(p2)
    );
    float alpha = __uint_as_float(p3);

    // Write to framebuffer
    const int fbIndex = idx.x + idx.y * dim.x;
    params.colorBuffer[fbIndex] = make_float4(color.x, color.y, color.z, alpha);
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
    float3 refractedDir;
    if (!refract(rayDir, outwardNormal, 1.0f, lens.ior, refractedDir)) {
        // Total internal reflection (shouldn't happen for air->glass normally)
        // Return a dark color
        setPayloadColor(make_float3(0.05f, 0.05f, 0.05f));
        optixSetPayload_3(__float_as_uint(1.0f));
        return;
    }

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

    // Sample emulsion texture
    float4 texColor = tex2D<float4>(params.emulsionTexture, atlasU, atlasV);

    setPayloadColor(make_float3(texColor.x, texColor.y, texColor.z));
    optixSetPayload_3(__float_as_uint(1.0f)); // opaque hit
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
