#pragma once

#include <optix.h>
#include <cuda_runtime.h>
#include <math_constants.h>

// ---- Vector math helpers ----

__forceinline__ __device__ float3 operator+(float3 a, float3 b) {
    return make_float3(a.x+b.x, a.y+b.y, a.z+b.z);
}
__forceinline__ __device__ float3 operator-(float3 a, float3 b) {
    return make_float3(a.x-b.x, a.y-b.y, a.z-b.z);
}
__forceinline__ __device__ float3 operator*(float3 a, float s) {
    return make_float3(a.x*s, a.y*s, a.z*s);
}
__forceinline__ __device__ float3 operator*(float s, float3 a) {
    return make_float3(a.x*s, a.y*s, a.z*s);
}
__forceinline__ __device__ float3 operator*(float3 a, float3 b) {
    return make_float3(a.x*b.x, a.y*b.y, a.z*b.z);
}
__forceinline__ __device__ float3 operator/(float3 a, float s) {
    float inv = 1.0f / s;
    return make_float3(a.x*inv, a.y*inv, a.z*inv);
}
__forceinline__ __device__ float3 operator-(float3 a) {
    return make_float3(-a.x, -a.y, -a.z);
}
__forceinline__ __device__ float3& operator+=(float3& a, float3 b) {
    a.x+=b.x; a.y+=b.y; a.z+=b.z; return a;
}

__forceinline__ __device__ float dot(float3 a, float3 b) {
    return a.x*b.x + a.y*b.y + a.z*b.z;
}
__forceinline__ __device__ float3 cross(float3 a, float3 b) {
    return make_float3(
        a.y*b.z - a.z*b.y,
        a.z*b.x - a.x*b.z,
        a.x*b.y - a.y*b.x
    );
}
__forceinline__ __device__ float length(float3 a) {
    return sqrtf(dot(a, a));
}
__forceinline__ __device__ float3 normalize(float3 a) {
    return a / length(a);
}

// ---- Reflection ----

__forceinline__ __device__
float3 reflect(float3 I, float3 N) {
    return I - 2.0f * dot(I, N) * N;
}

// ---- Refraction ----

// Snell's law refraction. Returns false if total internal reflection.
// n1 = IOR of medium the ray is coming from
// n2 = IOR of medium the ray is entering
// I  = incident ray direction (normalized, pointing INTO the surface)
// N  = surface normal (pointing away from the surface, toward the incident side)
__forceinline__ __device__
bool refract(float3 I, float3 N, float n1, float n2, float3& refracted) {
    float eta = n1 / n2;
    float cosI = -dot(I, N);
    float sin2T = eta * eta * (1.0f - cosI * cosI);
    if (sin2T > 1.0f) return false; // total internal reflection
    float cosT = sqrtf(1.0f - sin2T);
    refracted = eta * I + (eta * cosI - cosT) * N;
    refracted = normalize(refracted);
    return true;
}

// Fresnel reflectance (Schlick approximation)
__forceinline__ __device__
float fresnelSchlick(float cosTheta, float n1, float n2) {
    float r0 = (n1 - n2) / (n1 + n2);
    r0 = r0 * r0;
    float x = 1.0f - cosTheta;
    return r0 + (1.0f - r0) * x * x * x * x * x;
}

// ---- Sphere intersection ----

// Intersect ray with sphere. Returns t values for near and far hits.
// Returns false if no intersection.
__forceinline__ __device__
bool intersectSphere(float3 rayOrigin, float3 rayDir,
                     float3 center, float radius,
                     float& tNear, float& tFar) {
    float3 oc = rayOrigin - center;
    float a = dot(rayDir, rayDir);
    float b = 2.0f * dot(oc, rayDir);
    float c = dot(oc, oc) - radius * radius;
    float discriminant = b * b - 4.0f * a * c;
    if (discriminant < 0.0f) return false;
    float sqrtD = sqrtf(discriminant);
    tNear = (-b - sqrtD) / (2.0f * a);
    tFar  = (-b + sqrtD) / (2.0f * a);
    return true;
}

// ---- Emulsion UV mapping (stereographic projection) ----

// Stereographic projection: back hemisphere → unit disk → [0,1]²
// Conformal (angle-preserving), much less distortion at edges than equirectangular.
// lensAxis: unit vector pointing from front to back of lens (toward emulsion side)
// localP: normalized vector from sphere center to hit point on back hemisphere
// Returns (u, v) in [0,1]x[0,1], with the hemisphere mapped to an inscribed disk
__forceinline__ __device__
float2 emulsionUV(float3 localP, float3 lensAxis) {
    float3 up;
    if (fabsf(lensAxis.y) < 0.99f)
        up = make_float3(0, 1, 0);
    else
        up = make_float3(1, 0, 0);

    float3 right = normalize(cross(lensAxis, up));
    up = normalize(cross(right, lensAxis));

    // Project localP onto the tangent plane via stereographic projection
    // from the front pole (-lensAxis)
    float cosTheta = dot(localP, lensAxis);
    float projX = dot(localP, up);
    float projY = dot(localP, right);

    float denom = 1.0f + fmaxf(cosTheta, 1e-6f);
    float sx = projX / denom;  // ∈ [-1, 1]
    float sy = projY / denom;  // ∈ [-1, 1]

    float u = 0.5f + sx * 0.5f;
    float v = 0.5f + sy * 0.5f;

    u = fminf(fmaxf(u, 0.0f), 1.0f);
    v = fminf(fmaxf(v, 0.0f), 1.0f);

    return make_float2(u, v);
}

// Inverse stereographic: map UV back to a 3D direction on the back hemisphere
__forceinline__ __device__
float3 emulsionUVtoDir(float2 uv, float3 lensAxis) {
    float3 up;
    if (fabsf(lensAxis.y) < 0.99f)
        up = make_float3(0, 1, 0);
    else
        up = make_float3(1, 0, 0);

    float3 right = normalize(cross(lensAxis, up));
    up = normalize(cross(right, lensAxis));

    float sx = 2.0f * (uv.x - 0.5f);
    float sy = 2.0f * (uv.y - 0.5f);
    float r2 = sx * sx + sy * sy;

    // Clamp to hemisphere boundary
    if (r2 > 1.0f) {
        float s = 1.0f / sqrtf(r2);
        sx *= s;
        sy *= s;
        r2 = 1.0f;
    }

    // Inverse stereographic: (sx, sy) → point on unit sphere
    float denom = 1.0f + r2;
    float comp_axis  = (1.0f - r2) / denom;
    float comp_up    = 2.0f * sx / denom;
    float comp_right = 2.0f * sy / denom;

    float3 dir = comp_axis * lensAxis + comp_up * up + comp_right * right;
    return normalize(dir);
}

// Check if a UV coordinate falls within the stereographic disk (r² ≤ 1)
__forceinline__ __device__
bool emulsionUVinDisk(float u, float v) {
    float sx = 2.0f * (u - 0.5f);
    float sy = 2.0f * (v - 0.5f);
    return (sx * sx + sy * sy) <= 1.0f;
}

// ---- Environment map sampling ----

__forceinline__ __device__
float3 sampleEnvMap(float3 rayDir, cudaTextureObject_t envMap) {
    float3 d = normalize(rayDir);
    float u = 0.5f + atan2f(d.z, d.x) / (2.0f * CUDART_PI_F);
    float v = 0.5f - asinf(fminf(fmaxf(d.y, -1.0f), 1.0f)) / CUDART_PI_F;
    float4 c = tex2D<float4>(envMap, u, v);
    return make_float3(c.x, c.y, c.z);
}

// ---- Payload helpers (OptiX 8 uses registers) ----
// 4 payload values: RGB color (0-2) + bounce depth (3)

__forceinline__ __device__
void setPayloadColor(float3 color) {
    optixSetPayload_0(__float_as_uint(color.x));
    optixSetPayload_1(__float_as_uint(color.y));
    optixSetPayload_2(__float_as_uint(color.z));
}

__forceinline__ __device__
float3 getPayloadColor() {
    return make_float3(
        __uint_as_float(optixGetPayload_0()),
        __uint_as_float(optixGetPayload_1()),
        __uint_as_float(optixGetPayload_2())
    );
}

__forceinline__ __device__
void setPayloadDepth(int depth) {
    optixSetPayload_3((unsigned int)depth);
}

__forceinline__ __device__
int getPayloadDepth() {
    return (int)optixGetPayload_3();
}

__forceinline__ __device__
float3 traceRadiance(OptixTraversableHandle handle,
                     float3 rayOrigin, float3 rayDir,
                     int depth) {
    unsigned int p0 = 0, p1 = 0, p2 = 0;
    unsigned int p3 = (unsigned int)depth;
    optixTrace(
        handle,
        rayOrigin,
        rayDir,
        0.001f,        // tmin
        1e16f,         // tmax
        0.0f,          // ray time
        OptixVisibilityMask(0xFF),
        OPTIX_RAY_FLAG_NONE,
        0,             // SBT offset
        1,             // SBT stride
        0,             // miss SBT index
        p0, p1, p2, p3
    );
    return make_float3(
        __uint_as_float(p0),
        __uint_as_float(p1),
        __uint_as_float(p2)
    );
}
