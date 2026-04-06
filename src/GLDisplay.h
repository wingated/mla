#pragma once

#include <GL/glew.h>
#include "MathTypes.h"

class GLDisplay {
public:
    GLDisplay() = default;
    ~GLDisplay();

    void init(int width, int height);
    void resize(int width, int height);

    // Upload framebuffer data from host memory
    void uploadFromHost(const Vec4f* data, int w, int h);

    // Display the texture as a fullscreen quad
    void display();

    // Display alpha-blended over whatever is already on screen
    void displayBlended();

    int getWidth()  const { return width; }
    int getHeight() const { return height; }

    // For displaying emulsion atlas as a debug texture
    void uploadTexture(const Vec4f* data, int texW, int texH);
    GLuint getDebugTexture() const { return debugTexture; }

private:
    void cleanup();
    void initQuad();
    void initShader();

    int width  = 0;
    int height = 0;

    GLuint pbo            = 0;
    GLuint displayTexture = 0;
    GLuint debugTexture   = 0;

    // Modern GL fullscreen quad
    GLuint quadVAO    = 0;
    GLuint quadVBO    = 0;
    GLuint shaderProg = 0;
    GLint  texLoc     = -1;
};
