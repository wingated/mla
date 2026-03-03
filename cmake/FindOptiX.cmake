# FindOptiX.cmake - Locate NVIDIA OptiX SDK
#
# Sets:
#   OptiX_FOUND
#   OptiX_INCLUDE_DIR

# Check environment variable first, then common paths
find_path(OptiX_INCLUDE_DIR
    NAMES optix.h
    PATHS
        ${OptiX_INSTALL_DIR}/include
        $ENV{OptiX_INSTALL_DIR}/include
        /home/wingated/projects/hologram/NVIDIA-OptiX-SDK-8.1.0-linux64-x86_64/include
        /usr/local/optix/include
        ~/optix/include
)

include(FindPackageHandleStandardArgs)
find_package_handle_standard_args(OptiX
    REQUIRED_VARS OptiX_INCLUDE_DIR
)

if(OptiX_FOUND AND NOT TARGET OptiX::OptiX)
    add_library(OptiX::OptiX INTERFACE IMPORTED)
    set_target_properties(OptiX::OptiX PROPERTIES
        INTERFACE_INCLUDE_DIRECTORIES "${OptiX_INCLUDE_DIR}"
    )
endif()
