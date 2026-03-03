#include "App.h"
#include <GLFW/glfw3.h>
#include "imgui.h"
#include "imgui_impl_glfw.h"
#include "imgui_impl_opengl3.h"
#include <cstdio>
#include <cmath>

void App::init(GLFWwindow* win, int width, int height) {
    window       = win;
    windowWidth  = width;
    windowHeight = height;

    // Init renderer (OptiX context, modules, pipelines)
    renderer.init();

    // Create test scene
    scene.createTestScene();
    renderer.buildScene(scene);

    // Init GL display
    display.init(width, height);

    // Init camera
    // Center the camera looking at where the MLA will be
    camera.setLookAt(
        {0.8f, 0.8f, -2.0f},  // eye: in front of MLA
        {0.8f, 0.8f, 0.0f},   // lookAt: center of MLA
        {0, 1, 0}              // up
    );
    camera.setAspect((float)width / (float)height);
    camera.setFovY(45.0f);

    // Init GUI
    guiPanel.init();

    // Build initial MLA
    rebuildAll();
    initialized = true;
}

void App::cleanup() {
    mlaSystem.freeEmulsion();
    renderer.cleanup();
}

void App::rebuildAll() {
    // Update MLA params from GUI state
    MLAParams mlaParams;
    mlaParams.gridResX     = guiState.gridResX;
    mlaParams.gridResY     = guiState.gridResY;
    mlaParams.lensPitch    = guiState.lensPitch;
    mlaParams.lensRadius   = guiState.lensPitch * 0.48f; // slightly smaller than half-pitch
    mlaParams.ior          = guiState.ior;
    mlaParams.emulsionResX = guiState.emulsionRes;
    mlaParams.emulsionResY = guiState.emulsionRes;
    mlaParams.mlaOrigin    = {0, 0, 0};

    mlaSystem.init(mlaParams);
    mlaSystem.allocateEmulsion();
    renderer.buildMLA(mlaSystem);

    guiState.hasCaptured = false;
    needsRebuild = false;

    printf("MLA rebuilt: %dx%d lenses, pitch=%.3f, emulsion=%dx%d per lens, atlas=%dx%d\n",
           mlaParams.gridResX, mlaParams.gridResY, mlaParams.lensPitch,
           mlaParams.emulsionResX, mlaParams.emulsionResY,
           mlaSystem.getAtlasWidth(), mlaSystem.getAtlasHeight());
}

void App::doCapture() {
    LaunchParams lp = {};
    lp.mla              = mlaSystem.getParams();
    lp.emulsionSurface  = mlaSystem.getEmulsionSurface();
    lp.captureNumSamples = guiState.captureNumSamples;

    renderer.capture(mlaSystem, lp);
    guiState.hasCaptured = true;
    guiState.captureRequested = false;

    updateEmulsionDebugView();
}

void App::updateEmulsionDebugView() {
    std::vector<float4> emulsionData;
    mlaSystem.downloadEmulsion(emulsionData);
    display.uploadTexture(emulsionData.data(),
                          mlaSystem.getAtlasWidth(),
                          mlaSystem.getAtlasHeight());
}

void App::handleResize(int width, int height) {
    if (width == 0 || height == 0) return;
    windowWidth  = width;
    windowHeight = height;
    display.resize(width, height);
    camera.setAspect((float)width / (float)height);
}

void App::handleMouseButton(int button, int action, int mods) {
    // Don't process mouse events when ImGui wants them
    if (ImGui::GetIO().WantCaptureMouse) return;

    if (button >= 0 && button < 3) {
        mouseDown[button] = (action == GLFW_PRESS);
    }
}

void App::handleMouseMove(double xpos, double ypos) {
    if (ImGui::GetIO().WantCaptureMouse) return;

    float dx = (float)(xpos - lastMouseX);
    float dy = (float)(ypos - lastMouseY);
    lastMouseX = xpos;
    lastMouseY = ypos;

    if (mouseDown[0]) { // left button - orbit
        camera.orbit(-dx * 0.005f, -dy * 0.005f);
    }
    if (mouseDown[2]) { // middle button - pan
        camera.pan(dx, dy);
    }
}

void App::handleScroll(double yoffset) {
    if (ImGui::GetIO().WantCaptureMouse) return;
    camera.zoom((float)yoffset);
}

void App::handleKey(int key, int action, int mods) {
    if (action == GLFW_PRESS && key == GLFW_KEY_G) {
        guiState.showGui = !guiState.showGui;
    }
}

void App::update() {
    // Check if MLA params changed
    static int lastGridX = guiState.gridResX;
    static int lastGridY = guiState.gridResY;
    static float lastPitch = guiState.lensPitch;
    static float lastIOR = guiState.ior;
    static int lastEmRes = guiState.emulsionRes;

    if (guiState.gridResX != lastGridX || guiState.gridResY != lastGridY ||
        guiState.lensPitch != lastPitch || guiState.ior != lastIOR ||
        guiState.emulsionRes != lastEmRes) {
        needsRebuild = true;
        lastGridX = guiState.gridResX;
        lastGridY = guiState.gridResY;
        lastPitch = guiState.lensPitch;
        lastIOR   = guiState.ior;
        lastEmRes = guiState.emulsionRes;
    }

    if (needsRebuild) {
        rebuildAll();
    }

    if (guiState.captureRequested) {
        doCapture();
    }
}

void App::render() {
    static double lastTime = glfwGetTime();
    double now = glfwGetTime();
    guiState.lastFrameMs = (float)(now - lastTime) * 1000.0f;
    guiState.fps = 1000.0f / fmaxf(guiState.lastFrameMs, 0.001f);
    lastTime = now;

    if (guiState.displayMode == 0 && guiState.hasCaptured) {
        // Playback mode - render through MLA
        float4* devPtr = display.mapCUDA();

        LaunchParams lp = {};
        lp.colorBuffer     = devPtr;
        lp.width           = windowWidth;
        lp.height          = windowHeight;
        lp.mla             = mlaSystem.getParams();
        lp.emulsionTexture = mlaSystem.getEmulsionTexture();

        // Set camera
        camera.getUVW(lp.camera.U, lp.camera.V, lp.camera.W);
        lp.camera.eye = camera.getEye();

        renderer.playback(lp);

        display.unmapCUDA();
        display.display();
    } else if (guiState.displayMode == 0 && !guiState.hasCaptured) {
        // No capture yet - show placeholder
        glClearColor(0.1f, 0.1f, 0.15f, 1.0f);
        glClear(GL_COLOR_BUFFER_BIT);
    } else {
        // Emulsion atlas view - handled by ImGui image
        glClearColor(0.1f, 0.1f, 0.15f, 1.0f);
        glClear(GL_COLOR_BUFFER_BIT);
    }

    // Render ImGui
    ImGui_ImplOpenGL3_NewFrame();
    ImGui_ImplGlfw_NewFrame();
    ImGui::NewFrame();

    guiPanel.render(guiState, display.getDebugTexture(),
                    mlaSystem.getAtlasWidth(), mlaSystem.getAtlasHeight());

    ImGui::Render();
    ImGui_ImplOpenGL3_RenderDrawData(ImGui::GetDrawData());
}
