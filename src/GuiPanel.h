#pragma once

#include "LaunchParams.h"
#include <GL/glew.h>

struct GuiState {
    // MLA parameters
    int   gridResX     = 16;
    int   gridResY     = 16;
    float lensPitch    = 0.15f;
    float ior          = 1.5f;
    int   emulsionRes  = 64;

    // Capture settings
    int   captureNumSamples = 32;
    bool  captureRequested  = false;

    // Display mode
    int   displayMode = 0; // 0 = playback, 1 = emulsion atlas
    bool  showGui     = true;

    // Stats
    float fps = 0.0f;
    float lastFrameMs = 0.0f;
    bool  hasCaptured = false;
};

class GuiPanel {
public:
    void init();
    void render(GuiState& state, GLuint emulsionTexId, int atlasW, int atlasH);
};
