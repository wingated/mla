cmake_minimum_required(VERSION 3.24)
project(mla LANGUAGES C CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)

# Find bin2c
find_program(BIN2C bin2c
    PATHS ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES}/../bin
          /usr/local/cuda/bin
          /usr/local/cuda-12.3/bin
)
if(NOT BIN2C)
    message(FATAL_ERROR "bin2c not found")
endif()
message(STATUS "bin2c: ${BIN2C}")

# Find OptiX
list(APPEND CMAKE_MODULE_PATH "${CMAKE_SOURCE_DIR}/cmake")
find_package(OptiX REQUIRED)
message(STATUS "OptiX include: ${OptiX_INCLUDE_DIR}")

# Find system packages
find_package(CUDAToolkit REQUIRED)
find_package(glfw3 3.3 REQUIRED)
find_package(OpenGL REQUIRED)
find_package(GLEW REQUIRED)

# 3rd party
add_subdirectory(3rdparty)

# PTX embedding
include(embed_ptx)

embed_ptx(
    OUTPUT_TARGET device_ptx
    PTX_SOURCES
        ${CMAKE_SOURCE_DIR}/device/intersection_programs.cu
        ${CMAKE_SOURCE_DIR}/device/capture_programs.cu
        ${CMAKE_SOURCE_DIR}/device/playback_programs.cu
    INCLUDE_DIRS
        ${CMAKE_SOURCE_DIR}/src
        ${CMAKE_SOURCE_DIR}/device
        ${OptiX_INCLUDE_DIR}
        ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES}
)

# Main executable
add_executable(mla
    src/main.cpp
    src/App.cpp
    src/Renderer.cpp
    src/MLASystem.cpp
    src/Camera.cpp
    src/Scene.cpp
    src/GLDisplay.cpp
    src/GuiPanel.cpp
    src/cuda_kernels.cu
)

target_include_directories(mla PRIVATE
    ${CMAKE_SOURCE_DIR}/src
    ${CMAKE_SOURCE_DIR}/device
    ${OptiX_INCLUDE_DIR}
)

target_link_libraries(mla PRIVATE
    device_ptx
    imgui
    stb
    CUDA::cudart
    CUDA::cuda_driver
    glfw
    OpenGL::GL
    GLEW::GLEW
)
