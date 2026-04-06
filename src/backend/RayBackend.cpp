#include "RayBackend.h"
#include <stdexcept>

#ifdef WLA_HAS_EMBREE
#include "embree/EmbreeBackend.h"
#endif

// #ifdef WLA_HAS_OPTIX
// #include "optix/OptixBackend.h"
// #endif

std::unique_ptr<RayBackend> RayBackend::create(const std::string& backendName) {
#ifdef WLA_HAS_EMBREE
    if (backendName == "embree" || backendName == "auto") {
        return std::make_unique<EmbreeBackend>();
    }
#endif

// #ifdef WLA_HAS_OPTIX
//     if (backendName == "optix" || backendName == "auto") {
//         return std::make_unique<OptixBackend>();
//     }
// #endif

    // List available backends in error
    std::string available;
#ifdef WLA_HAS_EMBREE
    available += " embree";
#endif
#ifdef WLA_HAS_OPTIX
    available += " optix";
#endif
    if (available.empty()) available = " (none)";

    throw std::runtime_error(
        "Unknown or unavailable backend '" + backendName + "'. Available:" + available);
}
