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

    // Create CUDA array
    cudaChannelFormatDesc channelDesc = cudaCreateChannelDesc<float4>();
    cudaMallocArray(&envMapArray, &channelDesc, w, h);
    cudaMemcpy2DToArray(envMapArray, 0, 0, data, w * sizeof(float4),
                        w * sizeof(float4), h, cudaMemcpyHostToDevice);
    stbi_image_free(data);

    // Create texture object
    cudaResourceDesc resDesc = {};
    resDesc.resType = cudaResourceTypeArray;
    resDesc.res.array.array = envMapArray;

    cudaTextureDesc texDesc = {};
    texDesc.addressMode[0] = cudaAddressModeWrap;
    texDesc.addressMode[1] = cudaAddressModeClamp;
    texDesc.filterMode = cudaFilterModeLinear;
    texDesc.readMode = cudaReadModeElementType;
    texDesc.normalizedCoords = 1;

    cudaCreateTextureObject(&envMapTexture, &resDesc, &texDesc, nullptr);
    envMapPath = path;
    printf("Loaded environment map: %s (%dx%d)\n", path.c_str(), w, h);
}

void App::freeEnvironmentMap() {
    if (envMapTexture) {
        cudaDestroyTextureObject(envMapTexture);
        envMapTexture = 0;
    }
    if (envMapArray) {
        cudaFreeArray(envMapArray);
        envMapArray = nullptr;
    }
}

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

    // Load default environment map
    loadEnvironmentMap("lilienstein_8k.hdr");

    // Build initial MLA
    rebuildAll();
    initialized = true;
}

void App::cleanup() {
    freeEnvironmentMap();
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
    float halfW = (guiState.gridResX - 1) * guiState.lensPitch * 0.5f + guiState.lensPitch * 0.25f;
    float halfH = (guiState.gridResY - 1) * guiState.lensPitch * 0.866025f * 0.5f;
    mlaParams.mlaOrigin    = {-halfW, -halfH, 0};

    mlaSystem.init(mlaParams);
    mlaSystem.allocateEmulsion();
    renderer.buildMLA(mlaSystem);

    guiState.hasCaptured = false;
    needsRebuild = false;

    // Upload checkerboard to debug view so atlas widget works immediately
    updateEmulsionDebugView();

    printf("MLA rebuilt: %dx%d lenses, pitch=%.3f, emulsion=%dx%d per lens, atlas=%dx%d\n",
           mlaParams.gridResX, mlaParams.gridResY, mlaParams.lensPitch,
           mlaParams.emulsionResX, mlaParams.emulsionResY,
           mlaSystem.getAtlasWidth(), mlaSystem.getAtlasHeight());
}

void App::doCapture() {
    LaunchParams lp = {};
    lp.mla               = mlaSystem.getParams();
    lp.emulsionSurface   = mlaSystem.getEmulsionSurface();
    lp.samplesPerLens    = guiState.samplesPerLens;
    lp.maxBounceDepth    = guiState.maxBounceDepth;
    lp.envMapTexture     = envMapTexture;
    lp.captureDebugMode  = guiState.captureDebugMode;
    lp.accumBuffer       = mlaSystem.getAccumBufferPtr();
    lp.accumWidth        = mlaSystem.getAtlasWidth();
    lp.exposureMultiplier = guiState.exposure;

    // Zero accumulation buffer before forward splat capture
    if (guiState.captureDebugMode == 0) {
        mlaSystem.zeroAccumBuffer();
    }

    renderer.capture(mlaSystem, lp);

    // Copy accumulated results to emulsion surface with exposure
    if (guiState.captureDebugMode == 0) {
        mlaSystem.copyAccumToSurface(guiState.exposure);
    }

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

void App::saveEmulsionToPNG() {
    int atlasW = mlaSystem.getAtlasWidth();
    int atlasH = mlaSystem.getAtlasHeight();
    if (atlasW <= 0 || atlasH <= 0) return;

    // Download float4 emulsion data
    std::vector<float4> emulsionData;
    mlaSystem.downloadEmulsion(emulsionData);

    // Convert float4 (RGBA) to uint8 RGBA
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
    if (action == GLFW_PRESS && key == GLFW_KEY_F1) {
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

    bool didRender = false;
    bool wantMLA = guiState.showMLA; // emulsion always has content (checkerboard or captured)

    // Clear background
    glClearColor(0.1f, 0.1f, 0.15f, 1.0f);
    glClear(GL_COLOR_BUFFER_BIT);

    // Pass 1: Scene preview (if enabled)
    if (guiState.showScene) {
        float4* devPtr = display.mapCUDA();

        LaunchParams lp = {};
        lp.colorBuffer    = devPtr;
        lp.width          = windowWidth;
        lp.height         = windowHeight;
        lp.maxBounceDepth = guiState.maxBounceDepth;
        lp.envMapTexture  = envMapTexture;

        camera.getUVW(lp.camera.U, lp.camera.V, lp.camera.W);
        lp.camera.eye = camera.getEye();

        renderer.preview(lp);

        display.unmapCUDA();
        display.display();
        didRender = true;
    }

    // Pass 2: MLA playback (if enabled and captured)
    if (wantMLA) {
        float4* devPtr = display.mapCUDA();

        LaunchParams lp = {};
        lp.colorBuffer     = devPtr;
        lp.width           = windowWidth;
        lp.height          = windowHeight;
        lp.mla             = mlaSystem.getParams();
        lp.emulsionTexture = mlaSystem.getEmulsionTexture();
        lp.maxBounceDepth  = guiState.maxBounceDepth;
        lp.transparentMiss = guiState.showScene ? 1 : 0;
        lp.envMapTexture   = envMapTexture;
        lp.playbackSPP     = guiState.playbackSPP;
        lp.flipEmulsionX   = guiState.flipEmulsionX ? 1 : 0;
        lp.flipEmulsionY   = guiState.flipEmulsionY ? 1 : 0;

        camera.getUVW(lp.camera.U, lp.camera.V, lp.camera.W);
        lp.camera.eye = camera.getEye();

        renderer.playback(lp);

        display.unmapCUDA();

        if (guiState.showScene) {
            // Alpha-blend MLA over scene
            display.displayBlended();
        } else {
            display.display();
        }
        didRender = true;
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
