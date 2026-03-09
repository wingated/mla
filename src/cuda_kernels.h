#pragma once

#include <cuda_runtime.h>

// Copy accumulation buffer to emulsion surface with exposure multiplier
void launchCopyAccumToSurface(float* accumBuffer, cudaSurfaceObject_t surface,
                               int width, int height, float exposure);
