#include "App.h"
#include <GLFW/glfw3.h>
#include "imgui.h"
#include "imgui_impl_glfw.h"
#include "imgui_impl_opengl3.h"
#include <cstdio>
#include <cmath>
#include <vector>
#include <algorithm>

#define STB_IMAGE_IMPLEMENTATION
#include "stb_image.h"
#define STB_IMAGE_WRITE_IMPLEMENTATION
#include "stb_image_write.h"

void App::loadEnvironmentMap(const std::string& path) {
    freeEnvironmentMap();

    int w, h, channels;
    float* data = stbi_loadf(path.c_str(), &w, &h, &channels, 4);
    if (!data) {
        printf("ERROR: Failed to load environment map '%s'\n", path.c_str());
        return;
    }

    backend->loadEnvironmentMap(data, w, h);
    stbi_image_free(data);
    envMapPath = path;
    printf("Loaded environment map: %s (%dx%d)\n", path.c_str(), w, h);
}

void App::freeEnvironmentMap() {
    if (backend) {
        backend->freeEnvironmentMap();
    }
}

void App::init(GLFWwindow* win, int width, int height, const std::string& backendName) {
    window       = win;
    windowWidth  = width;
    windowHeight = height;

    // Create and init backend
    backend = RayBackend::create(backendName);
    backend->init();
    backend->resizeFramebuffer(width, height);

    // Create test scene
    scene.createTestScene();
    backend->buildSceneAccel(scene.getMeshes());

    // Init GL display
    display.init(width, height);

    // Init camera
    camera.setLookAt(
        {0.8f, 0.8f, -2.0f},
        {0.8f, 0.8f, 0.0f},
        {0, 1, 0}
    );
    camera.setAspect((float)width / (float)height);
    camera.setFovY(45.0f);

    // Init GUI
    guiPanel.init();

    // Load default environment map
    loadEnvironmentMap("lilienstein_8k.hdr");

    // Build initial MLA
    rebuildAll();
    initialized = true;
}

void App::cleanup() {
    freeEnvironmentMap();
    if (backend) {
        backend->freeEmulsion();
        backend->cleanup();
    }
}

void App::rebuildAll() {
    MLAParams mlaParams;
    mlaParams.gridResX     = guiState.gridResX;
    mlaParams.gridResY     = guiState.gridResY;
    mlaParams.lensPitch    = guiState.lensPitch;
    mlaParams.lensRadius   = guiState.lensPitch * 0.48f;
    mlaParams.ior          = guiState.ior;
    mlaParams.emulsionResX = guiState.emulsionRes;
    mlaParams.emulsionResY = guiState.emulsionRes;
    mlaParams.mlaOrigin    = {0, 0, 0};

    mlaSystem.init(mlaParams);

    backend->allocateEmulsion(mlaSystem.getAtlasWidth(), mlaSystem.getAtlasHeight());
    backend->buildMLAAccel(mlaSystem.getLenses(), mlaParams);

    guiState.hasCaptured = false;
    needsRebuild = false;

    // Upload checkerboard to debug view
    updateEmulsionDebugView();

    printf("MLA rebuilt: %dx%d lenses, pitch=%.3f, emulsion=%dx%d per lens, atlas=%dx%d\n",
           mlaParams.gridResX, mlaParams.gridResY, mlaParams.lensPitch,
           mlaParams.emulsionResX, mlaParams.emulsionResY,
           mlaSystem.getAtlasWidth(), mlaSystem.getAtlasHeight());
}

void App::doCapture() {
    RenderParams rp = {};
    rp.width  = windowWidth;
    rp.height = windowHeight;
    rp.mla    = mlaSystem.getParams();
    rp.captureNumSamples = guiState.captureNumSamples;
    rp.maxBounceDepth    = guiState.maxBounceDepth;
    rp.captureDebugMode  = guiState.captureDebugMode;

    camera.getUVW(rp.cameraU, rp.cameraV, rp.cameraW);
    rp.cameraEye = camera.getEye();

    backend->capture(rp);
    guiState.hasCaptured = true;
    guiState.captureRequested = false;

    updateEmulsionDebugView();
}

void App::updateEmulsionDebugView() {
    std::vector<Vec4f> emulsionData;
    backend->downloadEmulsion(emulsionData);
    display.uploadTexture(emulsionData.data(),
                          mlaSystem.getAtlasWidth(),
                          mlaSystem.getAtlasHeight());
}

void App::saveEmulsionToPNG() {
    int atlasW = mlaSystem.getAtlasWidth();
    int atlasH = mlaSystem.getAtlasHeight();
    if (atlasW <= 0 || atlasH <= 0) return;

    std::vector<Vec4f> emulsionData;
    backend->downloadEmulsion(emulsionData);

    std::vector<unsigned char> pixels(atlasW * atlasH * 4);
    for (int i = 0; i < atlasW * atlasH; i++) {
        pixels[i * 4 + 0] = (unsigned char)(std::min(std::max(emulsionData[i].x, 0.0f), 1.0f) * 255.0f + 0.5f);
        pixels[i * 4 + 1] = (unsigned char)(std::min(std::max(emulsionData[i].y, 0.0f), 1.0f) * 255.0f + 0.5f);
        pixels[i * 4 + 2] = (unsigned char)(std::min(std::max(emulsionData[i].z, 0.0f), 1.0f) * 255.0f + 0.5f);
        pixels[i * 4 + 3] = (unsigned char)(std::min(std::max(emulsionData[i].w, 0.0f), 1.0f) * 255.0f + 0.5f);
    }

    const char* filename = "emulsion_atlas.png";
    int result = stbi_write_png(filename, atlasW, atlasH, 4, pixels.data(), atlasW * 4);
    if (result) {
        printf("Saved emulsion atlas to %s (%dx%d)\n", filename, atlasW, atlasH);
    } else {
        printf("ERROR: Failed to save emulsion atlas to %s\n", filename);
    }
}

void App::handleResize(int width, int height) {
    if (width == 0 || height == 0) return;
    windowWidth  = width;
    windowHeight = height;
    display.resize(width, height);
    backend->resizeFramebuffer(width, height);
    camera.setAspect((float)width / (float)height);
}

void App::handleMouseButton(int button, int action, int mods) {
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

    if (mouseDown[0]) {
        camera.orbit(-dx * 0.005f, -dy * 0.005f);
    }
    if (mouseDown[2]) {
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

    if (guiState.saveEmulsionRequested) {
        saveEmulsionToPNG();
        guiState.saveEmulsionRequested = false;
    }

    if (guiState.envMapChangeRequested) {
        loadEnvironmentMap(guiState.envMapPathBuf);
        guiState.envMapChangeRequested = false;
    }
}

void App::render() {
    static double lastTime = glfwGetTime();
    double now = glfwGetTime();
    guiState.lastFrameMs = (float)(now - lastTime) * 1000.0f;
    guiState.fps = 1000.0f / fmaxf(guiState.lastFrameMs, 0.001f);
    lastTime = now;

    bool wantMLA = guiState.showMLA;

    // Clear background
    glClearColor(0.1f, 0.1f, 0.15f, 1.0f);
    glClear(GL_COLOR_BUFFER_BIT);

    // Build render params
    RenderParams rp = {};
    rp.width  = windowWidth;
    rp.height = windowHeight;
    rp.maxBounceDepth = guiState.maxBounceDepth;
    rp.mla = mlaSystem.getParams();
    camera.getUVW(rp.cameraU, rp.cameraV, rp.cameraW);
    rp.cameraEye = camera.getEye();

    // Pass 1: Scene preview (if enabled)
    if (guiState.showScene) {
        backend->preview(rp);
        display.uploadFromHost(backend->getFramebufferData(), windowWidth, windowHeight);
        display.display();
    }

    // Pass 2: MLA playback (if enabled)
    if (wantMLA) {
        rp.transparentMiss = guiState.showScene ? 1 : 0;
        backend->playback(rp);
        display.uploadFromHost(backend->getFramebufferData(), windowWidth, windowHeight);

        if (guiState.showScene) {
            display.displayBlended();
        } else {
            display.display();
        }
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
