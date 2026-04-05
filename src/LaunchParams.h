#pragma once

// Shared between host code modules (no CUDA/OptiX dependencies)

#include "vecmath.h"
#include <stdint.h>
#include <vector>

#define MAX_LENS_SHELLS 4

class Image;
class AccumBuffer;

struct LensInfo {
    float3 center;
    int    indexX, indexY;
};

struct MLAParams {
    int   gridResX;
    int   gridResY;
    float lensPitch;
    float lensRadius;
    int   numShells;
    float shellRadii[MAX_LENS_SHELLS];
    float shellIORs[MAX_LENS_SHELLS];
    int   emulsionResX;
    int   emulsionResY;
    float3 mlaOrigin;
};

struct CameraParams {
    float3 eye;
    float3 U, V, W;
};

struct LaunchParams {
    // Output dimensions
    int width;
    int height;

    // Camera
    CameraParams camera;

    // MLA parameters
    MLAParams mla;

    // Emulsion image (CPU-side, for reading in playback)
    Image* emulsionImage = nullptr;

    // Accumulation buffer (CPU-side, for writing in capture)
    AccumBuffer* accumBuffer = nullptr;

    // Lens info array (CPU-side)
    const std::vector<LensInfo>* lenses = nullptr;

    // Environment map (CPU-side)
    Image* envMap = nullptr;

    // Capture settings
    int samplesPerLens;
    int captureDebugMode;

    // Exposure
    float exposureMultiplier;

    // Reflection settings
    int maxBounceDepth;

    // Playback compositing
    int transparentMiss;

    // Playback settings
    int playbackSPP;

    // Emulsion UV flip (playback only)
    int flipEmulsionX;
    int flipEmulsionY;
};
