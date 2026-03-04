#pragma once

#include <GL/glew.h>
#include <cuda_runtime.h>
#include <cuda_gl_interop.h>

class GLDisplay {
public:
    GLDisplay() = default;
    ~GLDisplay();

    void init(int width, int height);
    void resize(int width, int height);

    // Map PBO for CUDA to write into, returns device pointer
    float4* mapCUDA();
    void unmapCUDA();

    // Display the PBO contents as a fullscreen quad
    void display();

    // Display the PBO contents alpha-blended over whatever is already on screen
    void displayBlended();

    int getWidth()  const { return width; }
    int getHeight() const { return height; }

    // For displaying emulsion atlas as a debug texture
    void uploadTexture(const float4* data, int texW, int texH);
    GLuint getDebugTexture() const { return debugTexture; }

private:
    void cleanup();

    int width  = 0;
    int height = 0;

    GLuint pbo           = 0;
    GLuint displayTexture = 0;
    cudaGraphicsResource_t cudaResource = nullptr;

    GLuint debugTexture = 0;
};
