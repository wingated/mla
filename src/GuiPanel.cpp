#include "GuiPanel.h"
#include "imgui.h"

void GuiPanel::init() {
    // Style
    ImGui::StyleColorsDark();
}

void GuiPanel::render(GuiState& state, GLuint emulsionTexId, int atlasW, int atlasH) {
    if (!state.showGui) return;

    ImGui::Begin("MLA Lightfield Simulator", nullptr, ImGuiWindowFlags_AlwaysAutoResize);

    // FPS
    ImGui::Text("FPS: %.1f (%.2f ms)", state.fps, state.lastFrameMs);
    ImGui::Separator();

    // MLA parameters
    ImGui::Text("MLA Parameters");
    ImGui::SliderInt("Grid Res X", &state.gridResX, 2, 64);
    ImGui::SliderInt("Grid Res Y", &state.gridResY, 2, 64);
    ImGui::SliderFloat("Lens Pitch", &state.lensPitch, 0.05f, 0.5f, "%.3f");
    ImGui::SliderFloat("IOR", &state.ior, 1.0f, 2.5f, "%.2f");
    ImGui::SliderInt("Emulsion Res", &state.emulsionRes, 16, 128);
    ImGui::Separator();

    // Capture
    ImGui::Text("Capture");
    ImGui::SliderInt("Samples per texel", &state.captureNumSamples, 1, 256);
    if (ImGui::Button("Capture")) {
        state.captureRequested = true;
    }
    if (state.hasCaptured) {
        ImGui::SameLine();
        ImGui::TextColored(ImVec4(0,1,0,1), "Captured!");
    }
    ImGui::Separator();

    // Display mode
    ImGui::Text("Display");
    ImGui::RadioButton("Playback", &state.displayMode, 0);
    ImGui::SameLine();
    ImGui::RadioButton("Emulsion Atlas", &state.displayMode, 1);

    // Show emulsion atlas preview
    if (state.displayMode == 1 && emulsionTexId != 0 && atlasW > 0 && atlasH > 0) {
        float maxW = 512.0f;
        float scale = maxW / (float)atlasW;
        float dispH = atlasH * scale;
        ImGui::Image((ImTextureID)(intptr_t)emulsionTexId,
                     ImVec2(maxW, dispH),
                     ImVec2(0, 0), ImVec2(1, 1));
    }

    ImGui::Separator();
    ImGui::Text("Controls: Drag to orbit, Scroll to zoom, Middle to pan");
    ImGui::Text("Press G to toggle GUI");

    ImGui::End();
}
