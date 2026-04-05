#pragma once

#include <GL/glew.h>
#include "vecmath.h"

class GLDisplay {
public:
    GLDisplay() = default;
    ~GLDisplay();

    void init(int width, int height);
    void resize(int width, int height);

    // Upload CPU framebuffer to GL texture for display
    void uploadFramebuffer(const float4* data, int w, int h);

    // Display the texture as a fullscreen quad
    void display();

    // Display alpha-blended over whatever is already on screen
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

    GLuint displayTexture = 0;
    GLuint debugTexture = 0;
};
