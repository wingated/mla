#include <optix.h>
#include "LaunchParams.h"
#include "common_device.h"

// Custom sphere intersection program for MLA lenses
// Reports hit kind 0 = front hemisphere, hit kind 1 = back hemisphere

extern "C" __global__ void __intersection__sphere() {
    const LensSBTData& lens = *(const LensSBTData*)optixGetSbtDataPointer();

    const float3 rayOrigin = optixGetObjectRayOrigin();
    const float3 rayDir    = optixGetObjectRayDirection();

    float3 oc = rayOrigin - lens.center;
    float a = dot(rayDir, rayDir);
    float b = 2.0f * dot(oc, rayDir);
    float c = dot(oc, oc) - lens.radius * lens.radius;
    float discriminant = b * b - 4.0f * a * c;

    if (discriminant < 0.0f) return;

    float sqrtD = sqrtf(discriminant);
    float inv2a = 0.5f / a;
    float tNear = (-b - sqrtD) * inv2a;
    float tFar  = (-b + sqrtD) * inv2a;

    // Report front hemisphere hit (near intersection)
    if (tNear > optixGetRayTmin() && tNear < optixGetRayTmax()) {
        // Determine if this is front or back hemisphere
        float3 hitP = rayOrigin + rayDir * tNear;
        float3 localN = normalize(hitP - lens.center);
        // Lens axis points in -Z for our setup (front faces +Z toward scene)
        // Actually, we use a convention: the "front" faces the scene/camera
        // For now, hit kind 0 = near hit
        optixReportIntersection(tNear, 0);
    }

    // Also report far hit (back hemisphere) - useful for rays inside the sphere
    if (tFar > optixGetRayTmin() && tFar < optixGetRayTmax()) {
        optixReportIntersection(tFar, 1);
    }
}

extern "C" __global__ void __bounds__sphere() {
    // Not used when building GAS with custom primitives in OptiX 8
    // Bounds are provided via host-side AABB buffer
}
