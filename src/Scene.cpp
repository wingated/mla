#include "Scene.h"
#include <cmath>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

// ---- Primitive generators ----

Mesh Scene::createSphere(float3 center, float radius, float3 color,
                         float reflectivity, int slices, int stacks) {
    Mesh m;
    m.color = color;
    m.reflectivity = reflectivity;

    for (int j = 0; j <= stacks; j++) {
        float phi = (float)M_PI * j / stacks;
        float sinPhi = sinf(phi);
        float cosPhi = cosf(phi);
        for (int i = 0; i <= slices; i++) {
            float theta = 2.0f * (float)M_PI * i / slices;
            float sinTheta = sinf(theta);
            float cosTheta = cosf(theta);

            float3 n = {cosTheta * sinPhi, cosPhi, sinTheta * sinPhi};
            float3 v = {center.x + radius * n.x,
                        center.y + radius * n.y,
                        center.z + radius * n.z};
            m.vertices.push_back(v);
            m.normals.push_back(n);
        }
    }

    for (int j = 0; j < stacks; j++) {
        for (int i = 0; i < slices; i++) {
            unsigned int a = j * (slices + 1) + i;
            unsigned int b = a + slices + 1;
            m.indices.push_back({a, b, a + 1});
            m.indices.push_back({a + 1, b, b + 1});
        }
    }

    return m;
}

Mesh Scene::createCylinder(float3 base, float radius, float height, float3 color,
                           float reflectivity, int slices) {
    Mesh m;
    m.color = color;
    m.reflectivity = reflectivity;

    for (int ring = 0; ring <= 1; ring++) {
        float y = base.y + ring * height;
        for (int i = 0; i <= slices; i++) {
            float theta = 2.0f * (float)M_PI * i / slices;
            float cs = cosf(theta);
            float sn = sinf(theta);
            float3 v = {base.x + radius * cs, y, base.z + radius * sn};
            float3 n = {cs, 0.0f, sn};
            m.vertices.push_back(v);
            m.normals.push_back(n);
        }
    }

    int ringSize = slices + 1;
    for (int i = 0; i < slices; i++) {
        unsigned int a = i;
        unsigned int b = i + ringSize;
        m.indices.push_back({a, b, a + 1});
        m.indices.push_back({a + 1, b, b + 1});
    }

    // Top cap
    unsigned int centerTopIdx = (unsigned int)m.vertices.size();
    float3 topCenter = {base.x, base.y + height, base.z};
    float3 upN = {0.0f, 1.0f, 0.0f};
    m.vertices.push_back(topCenter);
    m.normals.push_back(upN);
    for (int i = 0; i <= slices; i++) {
        float theta = 2.0f * (float)M_PI * i / slices;
        float3 v = {base.x + radius * cosf(theta), base.y + height, base.z + radius * sinf(theta)};
        m.vertices.push_back(v);
        m.normals.push_back(upN);
    }
    for (int i = 0; i < slices; i++) {
        m.indices.push_back({centerTopIdx, centerTopIdx + 1 + (unsigned int)i,
                             centerTopIdx + 2 + (unsigned int)i});
    }

    // Bottom cap
    unsigned int centerBotIdx = (unsigned int)m.vertices.size();
    float3 botCenter = {base.x, base.y, base.z};
    float3 downN = {0.0f, -1.0f, 0.0f};
    m.vertices.push_back(botCenter);
    m.normals.push_back(downN);
    for (int i = 0; i <= slices; i++) {
        float theta = 2.0f * (float)M_PI * i / slices;
        float3 v = {base.x + radius * cosf(theta), base.y, base.z + radius * sinf(theta)};
        m.vertices.push_back(v);
        m.normals.push_back(downN);
    }
    for (int i = 0; i < slices; i++) {
        m.indices.push_back({centerBotIdx, centerBotIdx + 2 + (unsigned int)i,
                             centerBotIdx + 1 + (unsigned int)i});
    }

    return m;
}

Mesh Scene::createCone(float3 base, float radius, float height, float3 color,
                       float reflectivity, int slices) {
    Mesh m;
    m.color = color;
    m.reflectivity = reflectivity;

    float slopeLen = sqrtf(radius * radius + height * height);
    float nY = radius / slopeLen;
    float nR = height / slopeLen;

    float3 apex = {base.x, base.y + height, base.z};

    for (int i = 0; i <= slices; i++) {
        float theta = 2.0f * (float)M_PI * i / slices;
        float cs = cosf(theta);
        float sn = sinf(theta);

        float3 v = {base.x + radius * cs, base.y, base.z + radius * sn};
        float3 n = {nR * cs, nY, nR * sn};
        m.vertices.push_back(v);
        m.normals.push_back(n);

        float thetaMid = 2.0f * (float)M_PI * (i + 0.5f) / slices;
        float3 nApex = {nR * cosf(thetaMid), nY, nR * sinf(thetaMid)};
        m.vertices.push_back(apex);
        m.normals.push_back(nApex);
    }

    for (int i = 0; i < slices; i++) {
        unsigned int baseIdx = i * 2;
        unsigned int nextBaseIdx = (i + 1) * 2;
        unsigned int apexIdx = baseIdx + 1;
        m.indices.push_back({baseIdx, nextBaseIdx, apexIdx});
    }

    // Bottom cap
    unsigned int centerIdx = (unsigned int)m.vertices.size();
    float3 downN = {0.0f, -1.0f, 0.0f};
    m.vertices.push_back(base);
    m.normals.push_back(downN);
    for (int i = 0; i <= slices; i++) {
        float theta = 2.0f * (float)M_PI * i / slices;
        float3 v = {base.x + radius * cosf(theta), base.y, base.z + radius * sinf(theta)};
        m.vertices.push_back(v);
        m.normals.push_back(downN);
    }
    for (int i = 0; i < slices; i++) {
        m.indices.push_back({centerIdx, centerIdx + 2 + (unsigned int)i,
                             centerIdx + 1 + (unsigned int)i});
    }

    return m;
}

Mesh Scene::createPlane(float3 p0, float3 p1, float3 p2, float3 p3,
                        float3 color, float reflectivity) {
    Mesh m;
    m.color = color;
    m.reflectivity = reflectivity;

    float3 e1 = p1 - p0;
    float3 e2 = p2 - p0;
    float3 n = cross(e1, e2);
    float len = length(n);
    if (len > 0.0f) n = n / len;

    m.vertices = {p0, p1, p2, p3};
    m.normals  = {n, n, n, n};
    m.indices  = {{0, 1, 2}, {0, 2, 3}};

    return m;
}

// ---- Scene creation ----

void Scene::createTestScene() {
    meshes.clear();

    // Ground plane (yellow, slightly reflective)
    meshes.push_back(createPlane(
        {-5.0f, -2.0f, -5.0f}, { 5.0f, -2.0f, -5.0f},
        { 5.0f, -2.0f,  5.0f}, {-5.0f, -2.0f,  5.0f},
        {0.9f, 0.9f, 0.2f}, 0.1f));

    // Back wall (blue, matte)
    meshes.push_back(createPlane(
        {-5.0f, -2.0f, 5.0f}, { 5.0f, -2.0f, 5.0f},
        { 5.0f,  6.0f, 5.0f}, {-5.0f,  6.0f, 5.0f},
        {0.2f, 0.2f, 0.9f}, 0.0f));

    // Shiny red sphere
    meshes.push_back(createSphere(
        {-0.5f, -0.8f, 2.5f}, 1.2f,
        {0.9f, 0.15f, 0.15f}, 0.7f));

    // Matte green sphere
    meshes.push_back(createSphere(
        {2.0f, -1.2f, 3.0f}, 0.8f,
        {0.15f, 0.85f, 0.15f}, 0.0f));

    // Chrome sphere (gray, highly reflective)
    meshes.push_back(createSphere(
        {1.0f, -1.4f, 1.5f}, 0.6f,
        {0.8f, 0.8f, 0.8f}, 0.9f));

    // Teal cylinder
    meshes.push_back(createCylinder(
        {-2.0f, -2.0f, 3.5f}, 0.5f, 2.0f,
        {0.1f, 0.7f, 0.7f}, 0.3f));

    // Orange cone
    meshes.push_back(createCone(
        {2.5f, -2.0f, 4.0f}, 0.7f, 1.8f,
        {0.95f, 0.5f, 0.1f}, 0.0f));
}
