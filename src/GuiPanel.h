#pragma once

#include "LaunchParams.h"
#include <GL/glew.h>

struct GuiState {
    // MLA parameters
    int   gridResX     = 64;
    int   gridResY     = 64;
    float lensPitch    = 0.15f;
    int   numShells    = 1;
    float outerIOR     = 1.96f;
    float innerIOR     = 1.50f;
    float innerRadiusRatio = 0.6f;
    int   emulsionRes  = 64;

    // Capture settings
    int   samplesPerLens    = 655360;
    float exposure          = 0.01f;
    bool  captureRequested  = false;

    // Playback settings
    int   playbackSPP      = 4;

    // Display toggles
    bool  showScene        = false;
    bool  showMLA          = true;
    bool  showEmulsionAtlas = false;
    bool  flipEmulsionX    = false;
    bool  flipEmulsionY    = false;
    bool  showGui          = true;

    // Stats
    float fps = 0.0f;
    float lastFrameMs = 0.0f;
    bool  hasCaptured = false;

    // Debugging
    bool  saveEmulsionRequested = false;
    int   maxBounceDepth = 5;

    // Capture debug
    int   captureDebugMode = 0;

    // Environment map
    char  envMapPathBuf[256] = "lilienstein_8k.hdr";
    bool  envMapChangeRequested = false;
};

class GuiPanel {
public:
    void init();
    void render(GuiState& state, GLuint emulsionTexId, int atlasW, int atlasH);
};
