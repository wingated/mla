#pragma once

#include <optix.h>
#include <optix_stubs.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <stdexcept>
#include <cstdio>
#include <cstring>

#define OPTIX_CHECK(call)                                                   \
    do {                                                                    \
        OptixResult res = call;                                             \
        if (res != OPTIX_SUCCESS) {                                         \
            char msg[1024];                                                 \
            snprintf(msg, sizeof(msg), "OptiX error '%s' at %s:%d",         \
                     optixGetErrorName(res), __FILE__, __LINE__);           \
            throw std::runtime_error(msg);                                  \
        }                                                                   \
    } while (0)

#define OPTIX_CHECK_LOG(call)                                               \
    do {                                                                    \
        OptixResult res = call;                                             \
        if (res != OPTIX_SUCCESS) {                                         \
            char msg[4096];                                                 \
            snprintf(msg, sizeof(msg), "OptiX error '%s' at %s:%d\nLog: %s",\
                     optixGetErrorName(res), __FILE__, __LINE__, log);      \
            throw std::runtime_error(msg);                                  \
        }                                                                   \
    } while (0)

inline void optixLogCallback(unsigned int level, const char* tag, const char* message, void*) {
    fprintf(stderr, "[OptiX %u][%s]: %s\n", level, tag, message);
}

inline OptixDeviceContext createOptixContext() {
    // Initialize CUDA
    CUDA_CHECK(cudaFree(nullptr));

    // Initialize OptiX
    OPTIX_CHECK(optixInit());

    // Get CUDA context
    CUcontext cuCtx = nullptr;
    // Use current context (set by cudaFree(0) above)

    OptixDeviceContextOptions options = {};
    options.logCallbackFunction = optixLogCallback;
    options.logCallbackLevel   = 4; // 1=fatal, 2=error, 3=warning, 4=print
#ifndef NDEBUG
    options.validationMode = OPTIX_DEVICE_CONTEXT_VALIDATION_MODE_ALL;
#endif

    OptixDeviceContext context = nullptr;
    OPTIX_CHECK(optixDeviceContextCreate(cuCtx, &options, &context));

    return context;
}
