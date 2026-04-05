#pragma once

#include "Raytracer.h"
#include "MLASystem.h"
#include "Scene.h"
#include "Camera.h"
#include "GLDisplay.h"
#include "GuiPanel.h"
#include "Image.h"
#include <string>

struct GLFWwindow;

class App {
public:
    App() = default;

    void init(GLFWwindow* window, int width, int height);
    void cleanup();

    void handleResize(int width, int height);
    void handleMouseButton(int button, int action, int mods);
    void handleMouseMove(double xpos, double ypos);
    void handleScroll(double yoffset);
    void handleKey(int key, int action, int mods);

    void update();
    void render();

    bool shouldRebuild() const { return needsRebuild; }

private:
    void rebuildAll();
    void doCapture();
    void updateEmulsionDebugView();
    void saveEmulsionToPNG();
    void loadEnvironmentMap(const std::string& path);

    GLFWwindow* window = nullptr;
    int windowWidth  = 1280;
    int windowHeight = 720;

    Raytracer raytracer;
    MLASystem mlaSystem;
    Scene     scene;
    Camera    camera;
    GLDisplay display;
    GuiPanel  guiPanel;
    GuiState  guiState;

    // CPU framebuffers
    Image framebuffer;

    // Environment map (CPU image)
    Image envMap;

    // Mouse state
    bool  mouseDown[3]  = {};
    double lastMouseX   = 0;
    double lastMouseY   = 0;

    bool needsRebuild = true;
    bool initialized  = false;
};
