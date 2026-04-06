#pragma once

#include <vector>
#include "backend/RayBackend.h"  // for MLAParams, LensInfo, Vec3f

class MLASystem {
public:
    MLASystem() = default;

    void init(const MLAParams& params);

    const std::vector<LensInfo>& getLenses() const { return lenses; }
    const MLAParams& getParams() const { return mlaParams; }

    int getAtlasWidth()  const { return atlasWidth; }
    int getAtlasHeight() const { return atlasHeight; }

private:
    MLAParams mlaParams{};
    std::vector<LensInfo> lenses;
    int atlasWidth  = 0;
    int atlasHeight = 0;
};
