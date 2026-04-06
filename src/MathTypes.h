#pragma once

#include <cmath>
#include <algorithm>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

// Portable vector types replacing CUDA float3/float4/uint3/float2

struct Vec2f {
    float x, y;
};

struct Vec3f {
    float x, y, z;
};

struct Vec4f {
    float x, y, z, w;
};

struct Vec3u {
    unsigned int x, y, z;
};

// Construction helpers
inline Vec2f make_Vec2f(float x, float y) { return {x, y}; }
inline Vec3f make_Vec3f(float x, float y, float z) { return {x, y, z}; }
inline Vec4f make_Vec4f(float x, float y, float z, float w) { return {x, y, z, w}; }
inline Vec3u make_Vec3u(unsigned int x, unsigned int y, unsigned int z) { return {x, y, z}; }

// Vec3f operators
inline Vec3f operator+(Vec3f a, Vec3f b) { return {a.x+b.x, a.y+b.y, a.z+b.z}; }
inline Vec3f operator-(Vec3f a, Vec3f b) { return {a.x-b.x, a.y-b.y, a.z-b.z}; }
inline Vec3f operator*(Vec3f a, float s) { return {a.x*s, a.y*s, a.z*s}; }
inline Vec3f operator*(float s, Vec3f a) { return {a.x*s, a.y*s, a.z*s}; }
inline Vec3f operator*(Vec3f a, Vec3f b) { return {a.x*b.x, a.y*b.y, a.z*b.z}; }
inline Vec3f operator/(Vec3f a, float s) { float inv = 1.0f/s; return {a.x*inv, a.y*inv, a.z*inv}; }
inline Vec3f operator-(Vec3f a) { return {-a.x, -a.y, -a.z}; }
inline Vec3f& operator+=(Vec3f& a, Vec3f b) { a.x+=b.x; a.y+=b.y; a.z+=b.z; return a; }

// Vec3f math
inline float dot(Vec3f a, Vec3f b) { return a.x*b.x + a.y*b.y + a.z*b.z; }
inline Vec3f cross(Vec3f a, Vec3f b) {
    return {a.y*b.z - a.z*b.y, a.z*b.x - a.x*b.z, a.x*b.y - a.y*b.x};
}
inline float length(Vec3f a) { return sqrtf(dot(a, a)); }
inline Vec3f normalize(Vec3f a) { float l = length(a); return {a.x/l, a.y/l, a.z/l}; }

// Reflection
inline Vec3f reflect(Vec3f I, Vec3f N) {
    return I - 2.0f * dot(I, N) * N;
}

// Snell's law refraction. Returns false if total internal reflection.
inline bool refract(Vec3f I, Vec3f N, float n1, float n2, Vec3f& refracted) {
    float eta = n1 / n2;
    float cosI = -dot(I, N);
    float sin2T = eta * eta * (1.0f - cosI * cosI);
    if (sin2T > 1.0f) return false;
    float cosT = sqrtf(1.0f - sin2T);
    refracted = eta * I + (eta * cosI - cosT) * N;
    refracted = normalize(refracted);
    return true;
}

// Fresnel reflectance (Schlick approximation)
inline float fresnelSchlick(float cosTheta, float n1, float n2) {
    float r0 = (n1 - n2) / (n1 + n2);
    r0 = r0 * r0;
    float x = 1.0f - cosTheta;
    return r0 + (1.0f - r0) * x * x * x * x * x;
}

// Sphere intersection
inline bool intersectSphere(Vec3f rayOrigin, Vec3f rayDir,
                            Vec3f center, float radius,
                            float& tNear, float& tFar) {
    Vec3f oc = rayOrigin - center;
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

// Emulsion UV mapping (equirectangular for back hemisphere)
inline Vec2f emulsionUV(Vec3f localP, Vec3f lensAxis) {
    Vec3f up;
    if (fabsf(lensAxis.y) < 0.99f)
        up = {0, 1, 0};
    else
        up = {1, 0, 0};

    Vec3f right = normalize(cross(lensAxis, up));
    up = normalize(cross(right, lensAxis));

    float cosTheta = dot(localP, lensAxis);
    cosTheta = fminf(fmaxf(cosTheta, -1.0f), 1.0f);
    float theta = acosf(cosTheta);

    float phi = atan2f(dot(localP, right), dot(localP, up));
    if (phi < 0.0f) phi += 2.0f * (float)M_PI;

    float u = phi / (2.0f * (float)M_PI);
    float v = theta / ((float)M_PI * 0.5f);

    u = fminf(fmaxf(u, 0.0f), 1.0f);
    v = fminf(fmaxf(v, 0.0f), 1.0f);

    return {u, v};
}

// Inverse: map UV back to a 3D direction on the back hemisphere
inline Vec3f emulsionUVtoDir(Vec2f uv, Vec3f lensAxis) {
    Vec3f up;
    if (fabsf(lensAxis.y) < 0.99f)
        up = {0, 1, 0};
    else
        up = {1, 0, 0};

    Vec3f right = normalize(cross(lensAxis, up));
    up = normalize(cross(right, lensAxis));

    float theta = uv.y * (float)M_PI * 0.5f;
    float phi   = uv.x * 2.0f * (float)M_PI;

    float sinTheta = sinf(theta);
    float cosTheta = cosf(theta);
    float sinPhi   = sinf(phi);
    float cosPhi   = cosf(phi);

    Vec3f dir = cosTheta * lensAxis + sinTheta * (cosPhi * up + sinPhi * right);
    return normalize(dir);
}

// Environment map sampling (equirectangular, from host-side float data)
inline Vec3f sampleEnvMapHost(Vec3f rayDir, const Vec4f* envData, int envW, int envH) {
    if (!envData || envW <= 0 || envH <= 0) {
        // Default sky gradient
        Vec3f d = normalize(rayDir);
        float t = 0.5f * (d.y + 1.0f);
        return (1.0f - t) * make_Vec3f(1.0f, 1.0f, 1.0f) + t * make_Vec3f(0.5f, 0.7f, 1.0f);
    }

    Vec3f d = normalize(rayDir);
    float u = 0.5f + atan2f(d.z, d.x) / (2.0f * (float)M_PI);
    float v = 0.5f - asinf(fminf(fmaxf(d.y, -1.0f), 1.0f)) / (float)M_PI;

    // Bilinear interpolation
    float fx = u * envW - 0.5f;
    float fy = v * envH - 0.5f;
    int ix = (int)floorf(fx);
    int iy = (int)floorf(fy);
    float fracX = fx - ix;
    float fracY = fy - iy;

    auto sample = [&](int px, int py) -> Vec3f {
        px = ((px % envW) + envW) % envW;
        py = std::max(0, std::min(py, envH - 1));
        const Vec4f& c = envData[py * envW + px];
        return {c.x, c.y, c.z};
    };

    Vec3f c00 = sample(ix, iy);
    Vec3f c10 = sample(ix+1, iy);
    Vec3f c01 = sample(ix, iy+1);
    Vec3f c11 = sample(ix+1, iy+1);

    Vec3f c0 = c00 * (1.0f - fracX) + c10 * fracX;
    Vec3f c1 = c01 * (1.0f - fracX) + c11 * fracX;
    return c0 * (1.0f - fracY) + c1 * fracY;
}

// Bilinear sample from a Vec4f atlas
inline Vec4f sampleBilinear(const Vec4f* data, int w, int h, float u, float v) {
    float fx = u * w - 0.5f;
    float fy = v * h - 0.5f;
    int ix = (int)floorf(fx);
    int iy = (int)floorf(fy);
    float fracX = fx - ix;
    float fracY = fy - iy;

    auto sample = [&](int px, int py) -> Vec4f {
        px = std::max(0, std::min(px, w - 1));
        py = std::max(0, std::min(py, h - 1));
        return data[py * w + px];
    };

    Vec4f c00 = sample(ix, iy);
    Vec4f c10 = sample(ix+1, iy);
    Vec4f c01 = sample(ix, iy+1);
    Vec4f c11 = sample(ix+1, iy+1);

    auto lerp4 = [](Vec4f a, Vec4f b, float t) -> Vec4f {
        return {a.x*(1-t)+b.x*t, a.y*(1-t)+b.y*t, a.z*(1-t)+b.z*t, a.w*(1-t)+b.w*t};
    };

    Vec4f c0 = lerp4(c00, c10, fracX);
    Vec4f c1 = lerp4(c01, c11, fracX);
    return lerp4(c0, c1, fracY);
}
