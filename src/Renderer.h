#pragma once

#include <optix.h>
#include "LaunchParams.h"
#include "CudaBuffer.h"
#include "MLASystem.h"
#include "Scene.h"

class Renderer {
public:
    Renderer() = default;
    ~Renderer();

    void init();
    void cleanup();

    // Build/rebuild pipelines after geometry changes
    void buildScene(Scene& scene);
    void buildMLA(MLASystem& mla);

    // Run capture (one-shot, writes to emulsion atlas)
    void capture(MLASystem& mla, const LaunchParams& params);

    // Run playback (per-frame, writes to colorBuffer)
    void playback(const LaunchParams& params);

    OptixDeviceContext getContext() const { return context; }

private:
    void createModules();
    void createProgramGroups();
    void createCapturePipeline();
    void createPlaybackPipeline();
    void buildCaptureSBT(Scene& scene);
    void buildPlaybackSBT(MLASystem& mla);

    OptixDeviceContext context = nullptr;

    // Modules (from embedded PTX)
    OptixModule intersectionModule = nullptr;
    OptixModule captureModule      = nullptr;
    OptixModule playbackModule     = nullptr;

    // Program groups
    OptixProgramGroup captureRaygenPG     = nullptr;
    OptixProgramGroup captureMissPG       = nullptr;
    OptixProgramGroup captureSceneHitPG   = nullptr;

    OptixProgramGroup playbackRaygenPG    = nullptr;
    OptixProgramGroup playbackMissPG      = nullptr;
    OptixProgramGroup playbackMLAHitPG    = nullptr;

    // Pipelines
    OptixPipeline capturePipeline  = nullptr;
    OptixPipeline playbackPipeline = nullptr;

    // SBTs
    OptixShaderBindingTable captureSBT  = {};
    OptixShaderBindingTable playbackSBT = {};

    // SBT device buffers
    CudaBuffer captureRaygenBuf;
    CudaBuffer captureMissBuf;
    CudaBuffer captureHitgroupBuf;

    CudaBuffer playbackRaygenBuf;
    CudaBuffer playbackMissBuf;
    CudaBuffer playbackHitgroupBuf;

    // Launch params buffer
    CudaBuffer d_captureParams;
    CudaBuffer d_playbackParams;

    // Traversable handles
    OptixTraversableHandle sceneHandle = 0;
    OptixTraversableHandle mlaHandle   = 0;
};
