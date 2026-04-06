#pragma once

#include "../MathTypes.h"
#include <vector>
#include <string>
#include <memory>

// Forward declarations for portable data types
struct Mesh {
    std::vector<Vec3f> vertices;
    std::vector<Vec3f> normals;
    std::vector<Vec3u> indices;
    Vec3f color;
    float reflectivity = 0.0f;
};

struct MLAParams {
    int   gridResX;
    int   gridResY;
    float lensPitch;
    float lensRadius;
    float ior;
    int   emulsionResX;
    int   emulsionResY;
    Vec3f mlaOrigin;
};

struct LensInfo {
    Vec3f center;
    int   indexX, indexY;
};

// Backend-agnostic render parameters
struct RenderParams {
    int   width, height;
    Vec3f cameraEye;
    Vec3f cameraU, cameraV, cameraW;
    MLAParams mla;
    int   captureNumSamples;
    int   maxBounceDepth;
    int   captureDebugMode;
    int   transparentMiss;
};

class RayBackend {
public:
    virtual ~RayBackend() = default;

    virtual void init() = 0;
    virtual void cleanup() = 0;

    // Geometry building
    virtual void buildSceneAccel(const std::vector<Mesh>& meshes) = 0;
    virtual void buildMLAAccel(const std::vector<LensInfo>& lenses,
                                const MLAParams& params) = 0;

    // Emulsion atlas management
    virtual void allocateEmulsion(int width, int height) = 0;
    virtual void freeEmulsion() = 0;
    virtual void downloadEmulsion(std::vector<Vec4f>& data) = 0;
    virtual void uploadEmulsion(const std::vector<Vec4f>& data) = 0;

    // Environment map
    virtual void loadEnvironmentMap(const float* rgbaData, int width, int height) = 0;
    virtual void freeEnvironmentMap() = 0;

    // Render passes
    virtual void capture(const RenderParams& params) = 0;
    virtual void preview(const RenderParams& params) = 0;
    virtual void playback(const RenderParams& params) = 0;

    // Framebuffer access
    virtual const Vec4f* getFramebufferData() = 0;
    virtual void resizeFramebuffer(int width, int height) = 0;

    // Factory
    static std::unique_ptr<RayBackend> create(const std::string& backendName);
};
