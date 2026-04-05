#pragma once

#include "vecmath.h"
#include <vector>
#include <cstring>
#include <algorithm>
#include <cmath>

// CPU image buffer with bilinear filtering, replacing CUDA textures/surfaces.
// Stores float4 RGBA pixels.
class Image {
public:
    Image() = default;
    Image(int w, int h) : w(w), h(h), pixels(w * h) {}

    void resize(int width, int height) {
        w = width;
        h = height;
        pixels.resize(w * h);
    }

    void clear(float4 value = {0, 0, 0, 0}) {
        std::fill(pixels.begin(), pixels.end(), value);
    }

    int width()  const { return w; }
    int height() const { return h; }
    bool empty() const { return pixels.empty(); }

    float4& at(int x, int y) { return pixels[y * w + x]; }
    const float4& at(int x, int y) const { return pixels[y * w + x]; }

    float4* data() { return pixels.data(); }
    const float4* data() const { return pixels.data(); }

    // Nearest-neighbor sample with normalized coordinates [0,1]
    float4 sampleNearest(float u, float v) const {
        int x = std::clamp((int)(u * w), 0, w - 1);
        int y = std::clamp((int)(v * h), 0, h - 1);
        return pixels[y * w + x];
    }

    // Bilinear filtered sample with normalized coordinates [0,1]
    float4 sampleBilinear(float u, float v) const {
        // Clamp to edges
        u = std::clamp(u, 0.0f, 1.0f);
        v = std::clamp(v, 0.0f, 1.0f);

        float fx = u * w - 0.5f;
        float fy = v * h - 0.5f;

        int x0 = std::clamp((int)floorf(fx), 0, w - 1);
        int y0 = std::clamp((int)floorf(fy), 0, h - 1);
        int x1 = std::min(x0 + 1, w - 1);
        int y1 = std::min(y0 + 1, h - 1);

        float sx = fx - floorf(fx);
        float sy = fy - floorf(fy);

        float4 p00 = pixels[y0 * w + x0];
        float4 p10 = pixels[y0 * w + x1];
        float4 p01 = pixels[y1 * w + x0];
        float4 p11 = pixels[y1 * w + x1];

        auto lerp4 = [](float4 a, float4 b, float t) -> float4 {
            return {a.x + (b.x - a.x) * t, a.y + (b.y - a.y) * t,
                    a.z + (b.z - a.z) * t, a.w + (b.w - a.w) * t};
        };

        float4 top = lerp4(p00, p10, sx);
        float4 bot = lerp4(p01, p11, sx);
        return lerp4(top, bot, sy);
    }

    // Bilinear sample with wrapping in U (for environment maps)
    float4 sampleBilinearWrapU(float u, float v) const {
        v = std::clamp(v, 0.0f, 1.0f);
        // Wrap U
        u = u - floorf(u);

        float fx = u * w - 0.5f;
        float fy = v * h - 0.5f;

        int x0 = ((int)floorf(fx)) % w;
        if (x0 < 0) x0 += w;
        int y0 = std::clamp((int)floorf(fy), 0, h - 1);
        int x1 = (x0 + 1) % w;
        int y1 = std::min(y0 + 1, h - 1);

        float sx = fx - floorf(fx);
        float sy = fy - floorf(fy);

        float4 p00 = pixels[y0 * w + x0];
        float4 p10 = pixels[y0 * w + x1];
        float4 p01 = pixels[y1 * w + x0];
        float4 p11 = pixels[y1 * w + x1];

        auto lerp4 = [](float4 a, float4 b, float t) -> float4 {
            return {a.x + (b.x - a.x) * t, a.y + (b.y - a.y) * t,
                    a.z + (b.z - a.z) * t, a.w + (b.w - a.w) * t};
        };

        float4 top = lerp4(p00, p10, sx);
        float4 bot = lerp4(p01, p11, sx);
        return lerp4(top, bot, sy);
    }

private:
    int w = 0, h = 0;
    std::vector<float4> pixels;
};

// Separate float accumulation buffer (4 floats per texel) for atomic-add style splatting
class AccumBuffer {
public:
    AccumBuffer() = default;
    AccumBuffer(int w, int h) : w(w), h(h), data_(w * h * 4, 0.0f) {}

    void resize(int width, int height) {
        w = width;
        h = height;
        data_.resize(w * h * 4, 0.0f);
    }

    void clear() {
        std::fill(data_.begin(), data_.end(), 0.0f);
    }

    int width()  const { return w; }
    int height() const { return h; }

    // Index into accumulation buffer (4 floats per texel: R, G, B, count)
    float* texel(int x, int y) { return &data_[(y * w + x) * 4]; }

    // Add to a texel (thread-safe when using OpenMP atomic)
    void splat(int x, int y, float r, float g, float b) {
        int idx = (y * w + x) * 4;
        // These will be wrapped with #pragma omp atomic in the caller
        data_[idx + 0] += r;
        data_[idx + 1] += g;
        data_[idx + 2] += b;
    }

    // Copy to Image with exposure multiplier
    void copyToImage(Image& img, float exposure) const {
        for (int y = 0; y < h; y++) {
            for (int x = 0; x < w; x++) {
                int idx = (y * w + x) * 4;
                float r = data_[idx + 0] * exposure;
                float g = data_[idx + 1] * exposure;
                float b = data_[idx + 2] * exposure;
                img.at(x, y) = {r, g, b, 1.0f};
            }
        }
    }

    float* data() { return data_.data(); }

private:
    int w = 0, h = 0;
    std::vector<float> data_;
};
