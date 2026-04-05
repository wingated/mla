#pragma once

#include "vecmath.h"
#include "Image.h"
#include "LaunchParams.h"
#include <vector>

class MLASystem {
public:
    MLASystem() = default;

    void init(const MLAParams& params);

    // Update optical params without rebuilding geometry or emulsion
    void updateOpticalParams(const MLAParams& params);

    // Allocate emulsion atlas (CPU image)
    void allocateEmulsion();
    void freeEmulsion();

    // Getters
    const std::vector<LensInfo>& getLenses() const { return lenses; }
    const MLAParams& getParams() const { return mlaParams; }

    Image& getEmulsionImage() { return emulsionImage; }
    const Image& getEmulsionImage() const { return emulsionImage; }

    int getAtlasWidth()  const { return atlasWidth; }
    int getAtlasHeight() const { return atlasHeight; }

    // Accumulation buffer for forward splat capture
    AccumBuffer& getAccumBuffer() { return accumBuffer; }
    void zeroAccumBuffer();
    void copyAccumToEmulsion(float exposure);

    // For downloading emulsion data for debug display
    const float4* getEmulsionData() const { return emulsionImage.data(); }

private:
    MLAParams mlaParams{};
    std::vector<LensInfo> lenses;

    int atlasWidth  = 0;
    int atlasHeight = 0;

    Image emulsionImage;
    AccumBuffer accumBuffer;
};
