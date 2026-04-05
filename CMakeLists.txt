cmake_minimum_required(VERSION 3.16)
project(mla LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Find system packages
find_package(glfw3 3.3 REQUIRED)
find_package(OpenGL REQUIRED)
find_package(GLEW REQUIRED)

# Optional: OpenMP for parallel rendering
find_package(OpenMP)

# 3rd party
add_subdirectory(3rdparty)

# Main executable
add_executable(mla
    src/main.cpp
    src/App.cpp
    src/Raytracer.cpp
    src/MLASystem.cpp
    src/Camera.cpp
    src/Scene.cpp
    src/GLDisplay.cpp
    src/GuiPanel.cpp
)

target_include_directories(mla PRIVATE
    ${CMAKE_SOURCE_DIR}/src
)

target_link_libraries(mla PRIVATE
    imgui
    stb
    glfw
    OpenGL::GL
    GLEW::GLEW
)

if(OpenMP_CXX_FOUND)
    target_link_libraries(mla PRIVATE OpenMP::OpenMP_CXX)
    message(STATUS "OpenMP found - parallel rendering enabled")
else()
    message(STATUS "OpenMP not found - single-threaded rendering")
endif()
