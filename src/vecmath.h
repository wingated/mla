#pragma once

// Cross-platform vector math types replacing CUDA float3/float4/uint3/float2
// API-compatible with CUDA types so the rest of the codebase needs minimal changes.

#include <cmath>
#include <algorithm>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

struct float2 {
    float x, y;
};

struct float3 {
    float x, y, z;
};

struct float4 {
    float x, y, z, w;
};

struct uint3 {
    unsigned int x, y, z;
};

// Constructors matching CUDA make_* functions
inline float2 make_float2(float x, float y) { return {x, y}; }
inline float3 make_float3(float x, float y, float z) { return {x, y, z}; }
inline float4 make_float4(float x, float y, float z, float w) { return {x, y, z, w}; }
inline uint3  make_uint3(unsigned int x, unsigned int y, unsigned int z) { return {x, y, z}; }

// float3 operators
inline float3 operator+(float3 a, float3 b) { return {a.x+b.x, a.y+b.y, a.z+b.z}; }
inline float3 operator-(float3 a, float3 b) { return {a.x-b.x, a.y-b.y, a.z-b.z}; }
inline float3 operator*(float3 a, float s) { return {a.x*s, a.y*s, a.z*s}; }
inline float3 operator*(float s, float3 a) { return {a.x*s, a.y*s, a.z*s}; }
inline float3 operator*(float3 a, float3 b) { return {a.x*b.x, a.y*b.y, a.z*b.z}; }
inline float3 operator/(float3 a, float s) { float inv = 1.0f/s; return {a.x*inv, a.y*inv, a.z*inv}; }
inline float3 operator-(float3 a) { return {-a.x, -a.y, -a.z}; }
inline float3& operator+=(float3& a, float3 b) { a.x+=b.x; a.y+=b.y; a.z+=b.z; return a; }

// float4 operators
inline float4 operator+(float4 a, float4 b) { return {a.x+b.x, a.y+b.y, a.z+b.z, a.w+b.w}; }
inline float4 operator*(float4 a, float s) { return {a.x*s, a.y*s, a.z*s, a.w*s}; }

// Vector math functions
inline float dot(float3 a, float3 b) { return a.x*b.x + a.y*b.y + a.z*b.z; }
inline float3 cross(float3 a, float3 b) {
    return {a.y*b.z - a.z*b.y, a.z*b.x - a.x*b.z, a.x*b.y - a.y*b.x};
}
inline float length(float3 a) { return sqrtf(dot(a, a)); }
inline float3 normalize(float3 a) { return a / length(a); }
inline float3 reflect(float3 I, float3 N) { return I - 2.0f * dot(I, N) * N; }

// Min/max for float3 (component-wise)
inline float3 fmin3(float3 a, float3 b) {
    return {std::min(a.x, b.x), std::min(a.y, b.y), std::min(a.z, b.z)};
}
inline float3 fmax3(float3 a, float3 b) {
    return {std::max(a.x, b.x), std::max(a.y, b.y), std::max(a.z, b.z)};
}
