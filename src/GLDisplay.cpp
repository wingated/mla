#include "GLDisplay.h"
#include <cstdio>
#include <cstdlib>

GLDisplay::~GLDisplay() {
    cleanup();
}

void GLDisplay::cleanup() {
    if (displayTexture) {
        glDeleteTextures(1, &displayTexture);
        displayTexture = 0;
    }
    if (debugTexture) {
        glDeleteTextures(1, &debugTexture);
        debugTexture = 0;
    }
}

void GLDisplay::init(int w, int h) {
    width  = w;
    height = h;

    // Create display texture
    glGenTextures(1, &displayTexture);
    glBindTexture(GL_TEXTURE_2D, displayTexture);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA32F, width, height, 0, GL_RGBA, GL_FLOAT, nullptr);
    glBindTexture(GL_TEXTURE_2D, 0);
}

void GLDisplay::resize(int w, int h) {
    if (w == width && h == height) return;
    cleanup();
    init(w, h);
}

void GLDisplay::uploadFramebuffer(const float4* data, int w, int h) {
    if (w != width || h != height) {
        resize(w, h);
    }
    glBindTexture(GL_TEXTURE_2D, displayTexture);
    glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, width, height, GL_RGBA, GL_FLOAT, data);
    glBindTexture(GL_TEXTURE_2D, 0);
}

void GLDisplay::display() {
    glEnable(GL_TEXTURE_2D);
    glBindTexture(GL_TEXTURE_2D, displayTexture);

    glMatrixMode(GL_PROJECTION);
    glLoadIdentity();
    glOrtho(0, 1, 0, 1, -1, 1);
    glMatrixMode(GL_MODELVIEW);
    glLoadIdentity();

    glBegin(GL_QUADS);
    glTexCoord2f(0, 0); glVertex2f(0, 0);
    glTexCoord2f(1, 0); glVertex2f(1, 0);
    glTexCoord2f(1, 1); glVertex2f(1, 1);
    glTexCoord2f(0, 1); glVertex2f(0, 1);
    glEnd();

    glDisable(GL_TEXTURE_2D);
}

void GLDisplay::displayBlended() {
    glEnable(GL_BLEND);
    glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA);

    glEnable(GL_TEXTURE_2D);
    glBindTexture(GL_TEXTURE_2D, displayTexture);

    glMatrixMode(GL_PROJECTION);
    glLoadIdentity();
    glOrtho(0, 1, 0, 1, -1, 1);
    glMatrixMode(GL_MODELVIEW);
    glLoadIdentity();

    glBegin(GL_QUADS);
    glTexCoord2f(0, 0); glVertex2f(0, 0);
    glTexCoord2f(1, 0); glVertex2f(1, 0);
    glTexCoord2f(1, 1); glVertex2f(1, 1);
    glTexCoord2f(0, 1); glVertex2f(0, 1);
    glEnd();

    glDisable(GL_TEXTURE_2D);
    glDisable(GL_BLEND);
}

void GLDisplay::uploadTexture(const float4* data, int texW, int texH) {
    if (!debugTexture) {
        glGenTextures(1, &debugTexture);
    }
    glBindTexture(GL_TEXTURE_2D, debugTexture);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA32F, texW, texH, 0, GL_RGBA, GL_FLOAT, data);
    glBindTexture(GL_TEXTURE_2D, 0);
}
