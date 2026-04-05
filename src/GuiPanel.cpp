#include "GuiPanel.h"
#include "imgui.h"
#include <algorithm>

void GuiPanel::init() {
    ImGui::StyleColorsDark();
}

static bool SliderIntPM(const char* label, int* v, int vMin, int vMax, int step = 1) {
    bool changed = false;
    ImGui::PushID(label);
    if (ImGui::Button("-")) { *v = std::max(*v - step, vMin); changed = true; }
    ImGui::SameLine();
    if (ImGui::Button("+")) { *v = std::min(*v + step, vMax); changed = true; }
    ImGui::SameLine();
    changed |= ImGui::SliderInt(label, v, vMin, vMax);
    ImGui::PopID();
    return changed;
}

static bool SliderFloatPM(const char* label, float* v, float vMin, float vMax,
                          float step, const char* fmt = "%.3f") {
    bool changed = false;
    ImGui::PushID(label);
    if (ImGui::Button("-")) { *v = std::max(*v - step, vMin); changed = true; }
    ImGui::SameLine();
    if (ImGui::Button("+")) { *v = std::min(*v + step, vMax); changed = true; }
    ImGui::SameLine();
    changed |= ImGui::SliderFloat(label, v, vMin, vMax, fmt);
    ImGui::PopID();
    return changed;
}

void GuiPanel::render(GuiState& state, GLuint emulsionTexId, int atlasW, int atlasH) {
    if (!state.showGui) return;

    ImGui::Begin("MLA Lightfield Simulator", nullptr, ImGuiWindowFlags_AlwaysAutoResize);

    ImGui::Text("FPS: %.1f (%.2f ms)", state.fps, state.lastFrameMs);
    ImGui::Text("(Software raytracer - cross-platform)");
    ImGui::Separator();

    ImGui::Text("MLA Parameters");
    SliderIntPM("Grid Res X", &state.gridResX, 2, 1024);
    SliderIntPM("Grid Res Y", &state.gridResY, 2, 1024);
    SliderFloatPM("Lens Pitch", &state.lensPitch, 0.05f, 0.5f, 0.005f, "%.3f");
    SliderIntPM("Num Shells", &state.numShells, 1, MAX_LENS_SHELLS);
    SliderFloatPM("Outer IOR", &state.outerIOR, 1.0f, 2.5f, 0.01f, "%.2f");
    if (state.numShells >= 2) {
        SliderFloatPM("Inner IOR", &state.innerIOR, 1.0f, 2.5f, 0.01f, "%.2f");
        SliderFloatPM("Inner Radius", &state.innerRadiusRatio, 0.1f, 0.95f, 0.01f, "%.2f");
    }
    SliderIntPM("Emulsion Res", &state.emulsionRes, 16, 1024);
    ImGui::Separator();

    ImGui::Text("Capture");
    SliderIntPM("Samples per Lens", &state.samplesPerLens, 1024, 10485760);
    ImGui::SliderFloat("Exposure", &state.exposure, 0.0001f, 1.0f, "%.4f",
                       ImGuiSliderFlags_Logarithmic);
    const char* debugModeLabels[] = {
        "0: Normal", "1: UV Colors", "2: Refracted Direction",
        "3: Hit Classification", "4: Valid Sample Ratio"
    };
    ImGui::Combo("Capture Mode", &state.captureDebugMode, debugModeLabels, 5);
    if (ImGui::Button("Capture")) {
        state.captureRequested = true;
    }
    if (state.hasCaptured) {
        ImGui::SameLine();
        ImGui::TextColored(ImVec4(0,1,0,1), "Captured!");
        ImGui::SameLine();
        if (ImGui::Button("Save Emulsion PNG")) {
            state.saveEmulsionRequested = true;
        }
    }
    ImGui::Separator();

    ImGui::Text("Rendering");
    SliderIntPM("Max Bounces", &state.maxBounceDepth, 1, 10);
    SliderIntPM("Playback SPP", &state.playbackSPP, 1, 32);
    ImGui::Separator();

    ImGui::Text("Display");
    ImGui::Checkbox("Scene", &state.showScene);
    ImGui::SameLine();
    ImGui::Checkbox("MLA Playback", &state.showMLA);
    ImGui::SameLine();
    ImGui::Checkbox("Emulsion Atlas", &state.showEmulsionAtlas);
    ImGui::Checkbox("Flip X", &state.flipEmulsionX);
    ImGui::SameLine();
    ImGui::Checkbox("Flip Y", &state.flipEmulsionY);

    if (state.showMLA && !state.hasCaptured) {
        ImGui::TextColored(ImVec4(0.6f, 0.6f, 0.6f, 1), "(showing checkerboard test pattern)");
    }

    if (state.showEmulsionAtlas && emulsionTexId != 0 && atlasW > 0 && atlasH > 0) {
        float maxW = 512.0f;
        float scale = maxW / (float)atlasW;
        float dispH = atlasH * scale;
        ImGui::Image((ImTextureID)(intptr_t)emulsionTexId,
                     ImVec2(maxW, dispH),
                     ImVec2(0, 0), ImVec2(1, 1));
    }

    ImGui::Separator();
    ImGui::Text("Environment Map");
    ImGui::InputText("HDR Path", state.envMapPathBuf, sizeof(state.envMapPathBuf));
    ImGui::SameLine();
    if (ImGui::Button("Load")) {
        state.envMapChangeRequested = true;
    }

    ImGui::Separator();
    ImGui::Text("Controls: Drag to orbit, Scroll to zoom, Middle to pan");
    ImGui::Text("Press F1 to toggle GUI");

    ImGui::End();
}
