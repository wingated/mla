#pragma once

// Shared between host and device code

#ifdef __CUDACC__
#include <cuda_runtime.h>
#include <optix.h>
#else
#include <cuda_runtime.h>
#include <optix.h>
#endif

#include <stdint.h>

// ---- Structs used on both host and device ----

struct MLAParams {
    int   gridResX;        // number of lenses in X (e.g. 32)
    int   gridResY;        // number of lenses in Y (e.g. 32)
    float lensPitch;       // center-to-center distance
    float lensRadius;      // sphere radius (= lensPitch/2 typically)
    float ior;             // index of refraction (1.5 for glass)
    int   emulsionResX;    // texels per lens in X (e.g. 64)
    int   emulsionResY;    // texels per lens in Y (e.g. 64)
    float3 mlaOrigin;      // world-space center of the MLA grid
};

struct CameraParams {
    float3 eye;
    float3 U, V, W;       // camera basis vectors (right, up, -forward)
};

struct LaunchParams {
    // Output framebuffer
    float4* colorBuffer;
    int     width;
    int     height;

    // Camera
    CameraParams camera;

    // MLA parameters
    MLAParams mla;

    // Emulsion atlas (CUDA surface for writing, texture for reading)
    cudaSurfaceObject_t  emulsionSurface;  // capture writes here
    cudaTextureObject_t  emulsionTexture;  // playback reads here

    // Acceleration structures
    OptixTraversableHandle sceneHandle;    // scene geometry
    OptixTraversableHandle mlaHandle;      // MLA sphere geometry

    // Capture settings
    int samplesPerLens;     // total ray samples per lens (forward splat)
    int sampleOffset;       // offset for batched launches (unique RNG seeds per batch)

    // Accumulation buffer for forward splat capture
    float* accumBuffer;     // device pointer, 4 floats per texel (RGBA)
    int    accumWidth;      // atlas width (for flat indexing)

    // Exposure
    float exposureMultiplier;  // applied when copying accum buffer to surface

    // Reflection settings
    int maxBounceDepth;     // max reflection bounces (0 = no reflections)

    // Playback compositing
    int transparentMiss;    // 1 = miss writes alpha=0 (for compositing over scene)

    // Environment map
    cudaTextureObject_t envMapTexture;

    // Capture debug mode (0=normal, 1=UV, 2=refracted dir, 3=hit class, 4=valid ratio)
    int captureDebugMode;

    // Playback settings
    int playbackSPP;       // samples per pixel for playback anti-aliasing

    // Emulsion UV flip (playback only)
    int flipEmulsionX;
    int flipEmulsionY;
};

// Per-lens data stored in SBT hitgroup record
struct LensSBTData {
    float3 center;         // world-space sphere center
    float  radius;         // sphere radius
    float  ior;            // index of refraction
    int    lensIndexX;     // grid position
    int    lensIndexY;
    int    emulsionResX;   // per-lens emulsion resolution
    int    emulsionResY;
    int    atlasOffsetX;   // pixel offset into emulsion atlas
    int    atlasOffsetY;
    int    atlasWidth;     // total atlas dimensions
    int    atlasHeight;
};

// Per-triangle data for scene geometry
struct SceneSBTData {
    float3* vertices;
    float3* normals;
    uint3*  indices;
    float3  color;         // diffuse color for this mesh
    float   reflectivity;  // 0 = matte, 1 = perfect mirror
};

// SBT record template
template <typename T>
struct alignas(OPTIX_SBT_RECORD_ALIGNMENT) SbtRecord {
    char header[OPTIX_SBT_RECORD_HEADER_SIZE];
    T data;
};

using RaygenRecord   = SbtRecord<int>;       // no per-raygen data needed
using MissRecord     = SbtRecord<int>;       // no per-miss data needed
using LensHitRecord  = SbtRecord<LensSBTData>;
using SceneHitRecord = SbtRecord<SceneSBTData>;
