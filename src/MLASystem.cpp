#include "MLASystem.h"
#include <cmath>
#include <cstring>

void MLASystem::init(const MLAParams& params) {
    mlaParams = params;
    lenses.clear();

    // Generate hexagonal close-packed lens positions
    for (int row = 0; row < params.gridResY; row++) {
        for (int col = 0; col < params.gridResX; col++) {
            LensInfo lens;
            float pitch = params.lensPitch;
            float cx = col * pitch + (row % 2) * pitch * 0.5f;
            float cy = row * pitch * 0.866025403784f;
            float cz = 0.0f;
            lens.center = {
                params.mlaOrigin.x + cx,
                params.mlaOrigin.y + cy,
                params.mlaOrigin.z + cz
            };
            lens.indexX = col;
            lens.indexY = row;
            lenses.push_back(lens);
        }
    }

    atlasWidth  = params.gridResX * params.emulsionResX;
    atlasHeight = params.gridResY * params.emulsionResY;
}

void MLASystem::updateOpticalParams(const MLAParams& params) {
    mlaParams.numShells = params.numShells;
    for (int s = 0; s < MAX_LENS_SHELLS; s++) {
        mlaParams.shellRadii[s] = params.shellRadii[s];
        mlaParams.shellIORs[s]  = params.shellIORs[s];
    }
}

void MLASystem::allocateEmulsion() {
    freeEmulsion();

    emulsionImage.resize(atlasWidth, atlasHeight);

    // Initialize with a per-lens checkerboard pattern for debugging
    int emResX = mlaParams.emulsionResX;
    int emResY = mlaParams.emulsionResY;
    int checkerSize = 4;

    for (int y = 0; y < atlasHeight; y++) {
        int texelY = y % emResY;
        for (int x = 0; x < atlasWidth; x++) {
            int texelX = x % emResX;
            bool white = ((texelX / checkerSize) + (texelY / checkerSize)) % 2 == 0;
            float v = white ? 1.0f : 0.0f;
            emulsionImage.at(x, y) = {v, v, v, 1.0f};
        }
    }

    // Allocate accumulation buffer
    accumBuffer.resize(atlasWidth, atlasHeight);
}

void MLASystem::zeroAccumBuffer() {
    accumBuffer.clear();
}

void MLASystem::copyAccumToEmulsion(float exposure) {
    accumBuffer.copyToImage(emulsionImage, exposure);
}

void MLASystem::freeEmulsion() {
    emulsionImage = Image();
    accumBuffer = AccumBuffer();
}
