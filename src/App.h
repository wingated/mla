#pragma once

#include "backend/RayBackend.h"
#include "MLASystem.h"
#include "Scene.h"
#include "Camera.h"
#include "GLDisplay.h"
#include "GuiPanel.h"
#include <string>
#include <memory>

struct GLFWwindow;

class App {
public:
    App() = default;

    void init(GLFWwindow* window, int width, int height,
              const std::string& backendName = "auto");
    void cleanup();

    void handleResize(int width, int height);
    void handleMouseButton(int button, int action, int mods);
    void handleMouseMove(double xpos, double ypos);
    void handleScroll(double yoffset);
    void handleKey(int key, int action, int mods);

    void update();  // called each frame
    void render();  // called each frame

    bool shouldRebuild() const { return needsRebuild; }

private:
    void rebuildAll();
    void doCapture();
    void updateEmulsionDebugView();
    void saveEmulsionToPNG();
    void loadEnvironmentMap(const std::string& path);
    void freeEnvironmentMap();

    GLFWwindow* window = nullptr;
    int windowWidth  = 1280;
    int windowHeight = 720;

    std::unique_ptr<RayBackend> backend;
    MLASystem mlaSystem;
    Scene     scene;
    Camera    camera;
    GLDisplay display;
    GuiPanel  guiPanel;
    GuiState  guiState;

    // Environment map path
    std::string envMapPath;

    // Mouse state
    bool  mouseDown[3]  = {};
    double lastMouseX   = 0;
    double lastMouseY   = 0;

    bool needsRebuild = true;
    bool initialized  = false;
};
