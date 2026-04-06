#include "MLASystem.h"

void MLASystem::init(const MLAParams& params) {
    mlaParams = params;
    lenses.clear();

    // Generate hexagonal close-packed lens positions
    for (int row = 0; row < params.gridResY; row++) {
        for (int col = 0; col < params.gridResX; col++) {
            LensInfo lens;
            float pitch = params.lensPitch;
            float cx = col * pitch + (row % 2) * pitch * 0.5f;
            float cy = row * pitch * 0.866025403784f; // sqrt(3)/2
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
