#include "GLDisplay.h"
#include <cstdio>
#include <cstdlib>

// Simple fullscreen-quad shaders
static const char* vsSource = R"(
#version 330 core
layout(location = 0) in vec2 aPos;
layout(location = 1) in vec2 aUV;
out vec2 vUV;
void main() {
    vUV = aUV;
    gl_Position = vec4(aPos, 0.0, 1.0);
}
)";

static const char* fsSource = R"(
#version 330 core
in vec2 vUV;
out vec4 fragColor;
uniform sampler2D uTex;
void main() {
    fragColor = texture(uTex, vUV);
}
)";

static GLuint compileShader(GLenum type, const char* src) {
    GLuint s = glCreateShader(type);
    glShaderSource(s, 1, &src, nullptr);
    glCompileShader(s);
    GLint ok;
    glGetShaderiv(s, GL_COMPILE_STATUS, &ok);
    if (!ok) {
        char log[512];
        glGetShaderInfoLog(s, sizeof(log), nullptr, log);
        fprintf(stderr, "Shader compile error: %s\n", log);
    }
    return s;
}

GLDisplay::~GLDisplay() {
    cleanup();
}

void GLDisplay::cleanup() {
    if (pbo) { glDeleteBuffers(1, &pbo); pbo = 0; }
    if (displayTexture) { glDeleteTextures(1, &displayTexture); displayTexture = 0; }
    if (debugTexture) { glDeleteTextures(1, &debugTexture); debugTexture = 0; }
    if (quadVAO) { glDeleteVertexArrays(1, &quadVAO); quadVAO = 0; }
    if (quadVBO) { glDeleteBuffers(1, &quadVBO); quadVBO = 0; }
    if (shaderProg) { glDeleteProgram(shaderProg); shaderProg = 0; }
}

void GLDisplay::initShader() {
    GLuint vs = compileShader(GL_VERTEX_SHADER, vsSource);
    GLuint fs = compileShader(GL_FRAGMENT_SHADER, fsSource);
    shaderProg = glCreateProgram();
    glAttachShader(shaderProg, vs);
    glAttachShader(shaderProg, fs);
    glLinkProgram(shaderProg);
    GLint ok;
    glGetProgramiv(shaderProg, GL_LINK_STATUS, &ok);
    if (!ok) {
        char log[512];
        glGetProgramInfoLog(shaderProg, sizeof(log), nullptr, log);
        fprintf(stderr, "Shader link error: %s\n", log);
    }
    glDeleteShader(vs);
    glDeleteShader(fs);
    texLoc = glGetUniformLocation(shaderProg, "uTex");
}

void GLDisplay::initQuad() {
    // Fullscreen quad: 2 triangles, each vertex has (x, y, u, v)
    float quadVerts[] = {
        -1, -1,  0, 0,
         1, -1,  1, 0,
         1,  1,  1, 1,

        -1, -1,  0, 0,
         1,  1,  1, 1,
        -1,  1,  0, 1,
    };

    glGenVertexArrays(1, &quadVAO);
    glGenBuffers(1, &quadVBO);
    glBindVertexArray(quadVAO);
    glBindBuffer(GL_ARRAY_BUFFER, quadVBO);
    glBufferData(GL_ARRAY_BUFFER, sizeof(quadVerts), quadVerts, GL_STATIC_DRAW);
    glEnableVertexAttribArray(0);
    glVertexAttribPointer(0, 2, GL_FLOAT, GL_FALSE, 4 * sizeof(float), (void*)0);
    glEnableVertexAttribArray(1);
    glVertexAttribPointer(1, 2, GL_FLOAT, GL_FALSE, 4 * sizeof(float), (void*)(2 * sizeof(float)));
    glBindVertexArray(0);
}

void GLDisplay::init(int w, int h) {
    width  = w;
    height = h;

    if (!shaderProg) {
        initShader();
        initQuad();
    }

    // Create PBO for efficient host-to-GPU upload
    glGenBuffers(1, &pbo);
    glBindBuffer(GL_PIXEL_UNPACK_BUFFER, pbo);
    glBufferData(GL_PIXEL_UNPACK_BUFFER, width * height * sizeof(Vec4f), nullptr, GL_STREAM_DRAW);
    glBindBuffer(GL_PIXEL_UNPACK_BUFFER, 0);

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
    // Only recreate PBO and texture, keep shader and quad
    if (pbo) { glDeleteBuffers(1, &pbo); pbo = 0; }
    if (displayTexture) { glDeleteTextures(1, &displayTexture); displayTexture = 0; }

    width  = w;
    height = h;

    glGenBuffers(1, &pbo);
    glBindBuffer(GL_PIXEL_UNPACK_BUFFER, pbo);
    glBufferData(GL_PIXEL_UNPACK_BUFFER, width * height * sizeof(Vec4f), nullptr, GL_STREAM_DRAW);
    glBindBuffer(GL_PIXEL_UNPACK_BUFFER, 0);

    glGenTextures(1, &displayTexture);
    glBindTexture(GL_TEXTURE_2D, displayTexture);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA32F, width, height, 0, GL_RGBA, GL_FLOAT, nullptr);
    glBindTexture(GL_TEXTURE_2D, 0);
}

void GLDisplay::uploadFromHost(const Vec4f* data, int w, int h) {
    if (w != width || h != height) {
        resize(w, h);
    }

    glBindBuffer(GL_PIXEL_UNPACK_BUFFER, pbo);
    glBufferSubData(GL_PIXEL_UNPACK_BUFFER, 0, w * h * sizeof(Vec4f), data);

    glBindTexture(GL_TEXTURE_2D, displayTexture);
    glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, w, h, GL_RGBA, GL_FLOAT, nullptr);

    glBindBuffer(GL_PIXEL_UNPACK_BUFFER, 0);
    glBindTexture(GL_TEXTURE_2D, 0);
}

void GLDisplay::display() {
    glUseProgram(shaderProg);
    glActiveTexture(GL_TEXTURE0);
    glBindTexture(GL_TEXTURE_2D, displayTexture);
    glUniform1i(texLoc, 0);

    glBindVertexArray(quadVAO);
    glDrawArrays(GL_TRIANGLES, 0, 6);
    glBindVertexArray(0);

    glUseProgram(0);
}

void GLDisplay::displayBlended() {
    glEnable(GL_BLEND);
    glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA);

    display();

    glDisable(GL_BLEND);
}

void GLDisplay::uploadTexture(const Vec4f* data, int texW, int texH) {
    if (!debugTexture) {
        glGenTextures(1, &debugTexture);
    }
    glBindTexture(GL_TEXTURE_2D, debugTexture);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA32F, texW, texH, 0, GL_RGBA, GL_FLOAT, data);
    glBindTexture(GL_TEXTURE_2D, 0);
}
