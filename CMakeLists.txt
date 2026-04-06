cmake_minimum_required(VERSION 3.24)
project(wla LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# ---- Backend selection ----
option(WLA_BACKEND_EMBREE "Build with Embree CPU backend" ON)
option(WLA_BACKEND_OPTIX  "Build with OptiX GPU backend" OFF)
option(WLA_BACKEND_METAL  "Build with Metal GPU backend" OFF)

# ---- Common dependencies ----
find_package(glfw3 3.3 REQUIRED)
find_package(OpenGL REQUIRED)
find_package(GLEW REQUIRED)

# 3rd party
add_subdirectory(3rdparty)

# ---- Platform-independent sources ----
set(COMMON_SOURCES
    src/main.cpp
    src/App.cpp
    src/Camera.cpp
    src/Scene.cpp
    src/MLASystem.cpp
    src/GLDisplay.cpp
    src/GuiPanel.cpp
    src/backend/RayBackend.cpp
)

set(COMMON_LIBS imgui stb glfw OpenGL::GL GLEW::GLEW)
set(BACKEND_SOURCES "")
set(BACKEND_LIBS "")
set(BACKEND_DEFINES "")
set(BACKEND_INCLUDES "")

# ---- Embree backend ----
if(WLA_BACKEND_EMBREE)
    find_package(embree 4.0 REQUIRED)
    list(APPEND BACKEND_SOURCES
        src/backend/embree/EmbreeBackend.cpp
    )
    list(APPEND BACKEND_LIBS embree)
    list(APPEND BACKEND_DEFINES WLA_HAS_EMBREE)
    message(STATUS "Embree backend: ENABLED")
else()
    message(STATUS "Embree backend: disabled")
endif()

# ---- OptiX backend (future) ----
if(WLA_BACKEND_OPTIX)
    enable_language(CUDA)
    set(CMAKE_CUDA_STANDARD 17)
    find_package(CUDAToolkit REQUIRED)
    list(APPEND CMAKE_MODULE_PATH "${CMAKE_SOURCE_DIR}/cmake")
    find_package(OptiX REQUIRED)
    include(embed_ptx)

    # Find bin2c
    find_program(BIN2C bin2c
        PATHS ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES}/../bin
              /usr/local/cuda/bin
              /usr/local/cuda-12.3/bin
    )
    if(NOT BIN2C)
        message(FATAL_ERROR "bin2c not found")
    endif()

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

    # TODO: Create src/backend/optix/OptixBackend.cpp wrapping existing Renderer
    # list(APPEND BACKEND_SOURCES src/backend/optix/OptixBackend.cpp)
    list(APPEND BACKEND_LIBS device_ptx CUDA::cudart CUDA::cuda_driver)
    list(APPEND BACKEND_DEFINES WLA_HAS_OPTIX)
    list(APPEND BACKEND_INCLUDES ${OptiX_INCLUDE_DIR})
    message(STATUS "OptiX backend: ENABLED")
else()
    message(STATUS "OptiX backend: disabled")
endif()

# ---- Metal backend (future) ----
if(WLA_BACKEND_METAL)
    # TODO: Implement Metal backend
    list(APPEND BACKEND_DEFINES WLA_HAS_METAL)
    message(STATUS "Metal backend: ENABLED (stub)")
else()
    message(STATUS "Metal backend: disabled")
endif()

# ---- Main executable ----
add_executable(wla ${COMMON_SOURCES} ${BACKEND_SOURCES})

target_include_directories(wla PRIVATE
    ${CMAKE_SOURCE_DIR}/src
    ${BACKEND_INCLUDES}
)

target_link_libraries(wla PRIVATE ${COMMON_LIBS} ${BACKEND_LIBS})
target_compile_definitions(wla PRIVATE ${BACKEND_DEFINES})

# Thread support (needed for Embree backend parallelism)
find_package(Threads REQUIRED)
target_link_libraries(wla PRIVATE Threads::Threads)
