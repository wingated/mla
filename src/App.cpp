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
    int w, h, channels;
    float* data = stbi_loadf(path.c_str(), &w, &h, &channels, 4);
    if (!data) {
        printf("WARNING: Failed to load environment map '%s'\n", path.c_str());
        envMap = Image(); // clear
        return;
    }

    envMap.resize(w, h);
    memcpy(envMap.data(), data, w * h * sizeof(float4));
    stbi_image_free(data);
    printf("Loaded environment map: %s (%dx%d)\n", path.c_str(), w, h);
}

void App::init(GLFWwindow* win, int width, int height) {
    window       = win;
    windowWidth  = width;
    windowHeight = height;

    // Init software raytracer
    raytracer.init();

    // Create test scene and build BVH
    scene.createTestScene();
    raytracer.buildScene(scene);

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
    // Nothing to clean up for CPU-based renderer
}

void App::rebuildAll() {
    MLAParams mlaParams = {};
    mlaParams.gridResX     = guiState.gridResX;
    mlaParams.gridResY     = guiState.gridResY;
    mlaParams.lensPitch    = guiState.lensPitch;
    mlaParams.lensRadius   = guiState.lensPitch * 0.48f;
    mlaParams.numShells    = guiState.numShells;
    mlaParams.shellRadii[0] = mlaParams.lensRadius;
    mlaParams.shellIORs[0]  = guiState.outerIOR;
    if (guiState.numShells >= 2) {
        mlaParams.shellRadii[1] = mlaParams.lensRadius * guiState.innerRadiusRatio;
        mlaParams.shellIORs[1]  = guiState.innerIOR;
    }
    mlaParams.emulsionResX = guiState.emulsionRes;
    mlaParams.emulsionResY = guiState.emulsionRes;
    float halfW = (guiState.gridResX - 1) * guiState.lensPitch * 0.5f + guiState.lensPitch * 0.25f;
    float halfH = (guiState.gridResY - 1) * guiState.lensPitch * 0.866025f * 0.5f;
    mlaParams.mlaOrigin    = {-halfW, -halfH, 0};

    mlaSystem.init(mlaParams);
    mlaSystem.allocateEmulsion();

    guiState.hasCaptured = false;
    needsRebuild = false;

    updateEmulsionDebugView();

    printf("MLA rebuilt: %dx%d lenses, pitch=%.3f, emulsion=%dx%d per lens, atlas=%dx%d\n",
           mlaParams.gridResX, mlaParams.gridResY, mlaParams.lensPitch,
           mlaParams.emulsionResX, mlaParams.emulsionResY,
           mlaSystem.getAtlasWidth(), mlaSystem.getAtlasHeight());
}

void App::doCapture() {
    LaunchParams lp = {};
    lp.mla               = mlaSystem.getParams();
    lp.emulsionImage     = &mlaSystem.getEmulsionImage();
    lp.accumBuffer       = &mlaSystem.getAccumBuffer();
    lp.lenses            = &mlaSystem.getLenses();
    lp.envMap            = envMap.empty() ? nullptr : &envMap;
    lp.samplesPerLens    = guiState.samplesPerLens;
    lp.maxBounceDepth    = guiState.maxBounceDepth;
    lp.captureDebugMode  = guiState.captureDebugMode;
    lp.exposureMultiplier = guiState.exposure;

    // Zero accumulation buffer before forward splat capture
    if (guiState.captureDebugMode == 0) {
        mlaSystem.zeroAccumBuffer();
    }

    raytracer.capture(mlaSystem, lp);

    // Copy accumulated results to emulsion with exposure
    if (guiState.captureDebugMode == 0) {
        mlaSystem.copyAccumToEmulsion(guiState.exposure);
    }

    guiState.hasCaptured = true;
    guiState.captureRequested = false;

    updateEmulsionDebugView();
}

void App::updateEmulsionDebugView() {
    display.uploadTexture(mlaSystem.getEmulsionData(),
                          mlaSystem.getAtlasWidth(),
                          mlaSystem.getAtlasHeight());
}

void App::saveEmulsionToPNG() {
    int atlasW = mlaSystem.getAtlasWidth();
    int atlasH = mlaSystem.getAtlasHeight();
    if (atlasW <= 0 || atlasH <= 0) return;

    const float4* emulsionData = mlaSystem.getEmulsionData();

    std::vector<unsigned char> pixels(atlasW * atlasH * 4);
    for (int i = 0; i < atlasW * atlasH; i++) {
        pixels[i * 4 + 0] = (unsigned char)(std::clamp(emulsionData[i].x, 0.0f, 1.0f) * 255.0f + 0.5f);
        pixels[i * 4 + 1] = (unsigned char)(std::clamp(emulsionData[i].y, 0.0f, 1.0f) * 255.0f + 0.5f);
        pixels[i * 4 + 2] = (unsigned char)(std::clamp(emulsionData[i].z, 0.0f, 1.0f) * 255.0f + 0.5f);
        pixels[i * 4 + 3] = (unsigned char)(std::clamp(emulsionData[i].w, 0.0f, 1.0f) * 255.0f + 0.5f);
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
    if (action == GLFW_PRESS && key == GLFW_KEY_F1) {
        guiState.showGui = !guiState.showGui;
    }
}

void App::update() {
    static int lastGridX = guiState.gridResX;
    static int lastGridY = guiState.gridResY;
    static float lastPitch = guiState.lensPitch;
    static int lastEmRes = guiState.emulsionRes;

    if (guiState.gridResX != lastGridX || guiState.gridResY != lastGridY ||
        guiState.lensPitch != lastPitch || guiState.emulsionRes != lastEmRes) {
        needsRebuild = true;
        lastGridX = guiState.gridResX;
        lastGridY = guiState.gridResY;
        lastPitch = guiState.lensPitch;
        lastEmRes = guiState.emulsionRes;
    }

    static int lastNumShells = guiState.numShells;
    static float lastOuterIOR = guiState.outerIOR;
    static float lastInnerIOR = guiState.innerIOR;
    static float lastInnerRadius = guiState.innerRadiusRatio;

    if (!needsRebuild &&
        (guiState.numShells != lastNumShells || guiState.outerIOR != lastOuterIOR ||
         guiState.innerIOR != lastInnerIOR || guiState.innerRadiusRatio != lastInnerRadius)) {
        MLAParams updated = mlaSystem.getParams();
        updated.numShells = guiState.numShells;
        updated.shellIORs[0] = guiState.outerIOR;
        if (guiState.numShells >= 2) {
            updated.shellRadii[1] = updated.lensRadius * guiState.innerRadiusRatio;
            updated.shellIORs[1]  = guiState.innerIOR;
        }
        mlaSystem.updateOpticalParams(updated);

        lastNumShells = guiState.numShells;
        lastOuterIOR = guiState.outerIOR;
        lastInnerIOR = guiState.innerIOR;
        lastInnerRadius = guiState.innerRadiusRatio;
    }

    if (needsRebuild) {
        rebuildAll();
        lastNumShells = guiState.numShells;
        lastOuterIOR = guiState.outerIOR;
        lastInnerIOR = guiState.innerIOR;
        lastInnerRadius = guiState.innerRadiusRatio;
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
    guiState.fps = 1000.0f / std::max(guiState.lastFrameMs, 0.001f);
    lastTime = now;

    glClearColor(0.1f, 0.1f, 0.15f, 1.0f);
    glClear(GL_COLOR_BUFFER_BIT);

    // Pass 1: Scene preview (if enabled)
    if (guiState.showScene) {
        LaunchParams lp = {};
        lp.width          = windowWidth;
        lp.height         = windowHeight;
        lp.maxBounceDepth = guiState.maxBounceDepth;
        lp.envMap         = envMap.empty() ? nullptr : &envMap;

        camera.getUVW(lp.camera.U, lp.camera.V, lp.camera.W);
        lp.camera.eye = camera.getEye();

        raytracer.preview(lp, framebuffer);

        display.uploadFramebuffer(framebuffer.data(), framebuffer.width(), framebuffer.height());
        display.display();
    }

    // Pass 2: MLA playback (if enabled)
    if (guiState.showMLA) {
        LaunchParams lp = {};
        lp.width           = windowWidth;
        lp.height          = windowHeight;
        lp.mla             = mlaSystem.getParams();
        lp.emulsionImage   = &mlaSystem.getEmulsionImage();
        lp.lenses          = &mlaSystem.getLenses();
        lp.maxBounceDepth  = guiState.maxBounceDepth;
        lp.transparentMiss = guiState.showScene ? 1 : 0;
        lp.envMap          = envMap.empty() ? nullptr : &envMap;
        lp.playbackSPP     = guiState.playbackSPP;
        lp.flipEmulsionX   = guiState.flipEmulsionX ? 1 : 0;
        lp.flipEmulsionY   = guiState.flipEmulsionY ? 1 : 0;

        camera.getUVW(lp.camera.U, lp.camera.V, lp.camera.W);
        lp.camera.eye = camera.getEye();

        raytracer.playback(lp, framebuffer);

        display.uploadFramebuffer(framebuffer.data(), framebuffer.width(), framebuffer.height());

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
