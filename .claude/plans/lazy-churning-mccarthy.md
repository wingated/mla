# Add Multi-Sample Anti-Aliasing to Playback

## Context
Playback currently fires one ray per pixel at the pixel center, producing aliased edges on MLA lens boundaries. Adding jittered multi-sample rays per pixel and averaging the results will smooth these edges.

## Changes

### 1. `src/LaunchParams.h` — add field
```cpp
int playbackSamplesPerPixel;  // 1 = no AA
```
After the existing `captureNumSamples` field.

### 2. `src/GuiPanel.h` — add GUI state
```cpp
int playbackSPP = 1;
```

### 3. `src/GuiPanel.cpp` — add slider in Rendering section
```cpp
SliderIntPM("Playback SPP", &state.playbackSPP, 1, 32);
```

### 4. `src/App.cpp` — populate param before `renderer.playback()`
```cpp
lp.playbackSamplesPerPixel = guiState.playbackSPP;
```

### 5. `device/playback_programs.cu` — multi-sample raygen
- Add `#include <curand_kernel.h>`
- Initialize curandState from pixel coordinates (same pattern as capture)
- Loop `playbackSamplesPerPixel` times, jittering pixel coords by ±0.5 within the pixel
- Accumulate color and alpha, average at the end
- When SPP=1, use pixel center (no RNG overhead needed — guard with `if`)

## Files
- `src/LaunchParams.h`
- `src/GuiPanel.h`
- `src/GuiPanel.cpp`
- `src/App.cpp`
- `device/playback_programs.cu`

## Verification
1. `cd build && make -j$(nproc)`
2. Launch with SPP=1 — should look identical to before
3. Increase SPP to 8 or 16 — lens edges should appear smoother
4. Verify compositing (Scene + MLA) still works with multi-sample alpha averaging
