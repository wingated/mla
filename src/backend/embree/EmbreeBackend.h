#pragma once

#include "../RayBackend.h"
#include <embree4/rtcore.h>
#include <vector>

class EmbreeBackend : public RayBackend {
public:
    EmbreeBackend() = default;
    ~EmbreeBackend() override;

    void init() override;
    void cleanup() override;

    void buildSceneAccel(const std::vector<Mesh>& meshes) override;
    void buildMLAAccel(const std::vector<LensInfo>& lenses,
                        const MLAParams& params) override;

    void allocateEmulsion(int width, int height) override;
    void freeEmulsion() override;
    void downloadEmulsion(std::vector<Vec4f>& data) override;
    void uploadEmulsion(const std::vector<Vec4f>& data) override;

    void loadEnvironmentMap(const float* rgbaData, int width, int height) override;
    void freeEnvironmentMap() override;

    void capture(const RenderParams& params) override;
    void preview(const RenderParams& params) override;
    void playback(const RenderParams& params) override;

    const Vec4f* getFramebufferData() override;
    void resizeFramebuffer(int width, int height) override;

private:
    // Shading helper used by capture and preview
    Vec3f shadeHit(const RTCRayHit& rayhit, Vec3f rayDir, int depth,
                   const RenderParams& params);
    Vec3f traceSingleRay(Vec3f origin, Vec3f dir, int depth,
                         const RenderParams& params);

    RTCDevice embreeDevice = nullptr;
    RTCScene  sceneRTC     = nullptr;
    RTCScene  mlaRTC       = nullptr;

    // Store mesh data for shading (Embree needs it during intersection callbacks)
    std::vector<Mesh> sceneMeshes;

    // MLA lens data
    std::vector<LensInfo> mlaLenses;
    MLAParams mlaParams{};

    // Emulsion atlas
    std::vector<Vec4f> emulsionData;
    int emulsionWidth  = 0;
    int emulsionHeight = 0;

    // Environment map
    std::vector<Vec4f> envMapData;
    int envMapWidth  = 0;
    int envMapHeight = 0;

    // Framebuffer
    std::vector<Vec4f> framebuffer;
    int fbWidth  = 0;
    int fbHeight = 0;
};
