#include "Scene.h"
#include "OptixSetup.h"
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

    // Generate vertices and normals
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

    // Generate indices
    for (int j = 0; j < stacks; j++) {
        for (int i = 0; i < slices; i++) {
            int a = j * (slices + 1) + i;
            int b = a + slices + 1;
            m.indices.push_back({(unsigned int)a, (unsigned int)b, (unsigned int)(a + 1)});
            m.indices.push_back({(unsigned int)(a + 1), (unsigned int)b, (unsigned int)(b + 1)});
        }
    }

    return m;
}

Mesh Scene::createCylinder(float3 base, float radius, float height, float3 color,
                           float reflectivity, int slices) {
    Mesh m;
    m.color = color;
    m.reflectivity = reflectivity;

    // Side vertices: two rings (bottom and top)
    for (int ring = 0; ring <= 1; ring++) {
        float y = base.y + ring * height;
        for (int i = 0; i <= slices; i++) {
            float theta = 2.0f * (float)M_PI * i / slices;
            float cs = cosf(theta);
            float sn = sinf(theta);
            float3 v = {base.x + radius * cs, y, base.z + radius * sn};
            float3 n = {cs, 0.0f, sn}; // outward radial normal
            m.vertices.push_back(v);
            m.normals.push_back(n);
        }
    }

    // Side triangles
    int ringSize = slices + 1;
    for (int i = 0; i < slices; i++) {
        int a = i;
        int b = i + ringSize;
        m.indices.push_back({(unsigned int)a, (unsigned int)b, (unsigned int)(a + 1)});
        m.indices.push_back({(unsigned int)(a + 1), (unsigned int)b, (unsigned int)(b + 1)});
    }

    // Top cap
    int centerTopIdx = (int)m.vertices.size();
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
        m.indices.push_back({(unsigned int)centerTopIdx,
                             (unsigned int)(centerTopIdx + 1 + i),
                             (unsigned int)(centerTopIdx + 2 + i)});
    }

    // Bottom cap
    int centerBotIdx = (int)m.vertices.size();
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
        m.indices.push_back({(unsigned int)centerBotIdx,
                             (unsigned int)(centerBotIdx + 2 + i),
                             (unsigned int)(centerBotIdx + 1 + i)});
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

    // Apex vertex
    float3 apex = {base.x, base.y + height, base.z};

    // Side vertices: base ring + apex copies (one per slice for smooth normals)
    for (int i = 0; i <= slices; i++) {
        float theta = 2.0f * (float)M_PI * i / slices;
        float cs = cosf(theta);
        float sn = sinf(theta);

        // Base vertex
        float3 v = {base.x + radius * cs, base.y, base.z + radius * sn};
        float3 n = {nR * cs, nY, nR * sn};
        m.vertices.push_back(v);
        m.normals.push_back(n);

        // Apex vertex (duplicated per slice for correct normals)
        // Normal at apex is average of adjacent face normals
        float thetaMid = 2.0f * (float)M_PI * (i + 0.5f) / slices;
        float3 nApex = {nR * cosf(thetaMid), nY, nR * sinf(thetaMid)};
        m.vertices.push_back(apex);
        m.normals.push_back(nApex);
    }

    // Side triangles
    for (int i = 0; i < slices; i++) {
        int baseIdx = i * 2;
        int nextBaseIdx = (i + 1) * 2;
        int apexIdx = baseIdx + 1;
        m.indices.push_back({(unsigned int)baseIdx, (unsigned int)nextBaseIdx, (unsigned int)apexIdx});
    }

    // Bottom cap
    int centerIdx = (int)m.vertices.size();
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
        m.indices.push_back({(unsigned int)centerIdx,
                             (unsigned int)(centerIdx + 2 + i),
                             (unsigned int)(centerIdx + 1 + i)});
    }

    return m;
}

Mesh Scene::createPlane(float3 p0, float3 p1, float3 p2, float3 p3,
                        float3 color, float reflectivity) {
    Mesh m;
    m.color = color;
    m.reflectivity = reflectivity;

    // Compute face normal
    float3 e1 = {p1.x - p0.x, p1.y - p0.y, p1.z - p0.z};
    float3 e2 = {p2.x - p0.x, p2.y - p0.y, p2.z - p0.z};
    float3 n = {e1.y * e2.z - e1.z * e2.y,
                e1.z * e2.x - e1.x * e2.z,
                e1.x * e2.y - e1.y * e2.x};
    float len = sqrtf(n.x * n.x + n.y * n.y + n.z * n.z);
    if (len > 0.0f) { n.x /= len; n.y /= len; n.z /= len; }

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

// ---- GAS building ----

OptixTraversableHandle Scene::buildGAS(OptixDeviceContext context) {
    // Upload mesh data
    d_vertices.resize(meshes.size());
    d_indices.resize(meshes.size());
    d_normals.resize(meshes.size());

    std::vector<OptixBuildInput> buildInputs(meshes.size());
    std::vector<CUdeviceptr> vertexPtrs(meshes.size());
    static uint32_t inputFlags[] = { OPTIX_GEOMETRY_FLAG_NONE };

    for (size_t i = 0; i < meshes.size(); i++) {
        d_vertices[i].allocAndUpload(meshes[i].vertices);
        d_indices[i].allocAndUpload(meshes[i].indices);
        if (!meshes[i].normals.empty()) {
            d_normals[i].allocAndUpload(meshes[i].normals);
        }

        vertexPtrs[i] = d_vertices[i].devicePtr();

        auto& bi = buildInputs[i];
        bi = {};
        bi.type = OPTIX_BUILD_INPUT_TYPE_TRIANGLES;
        auto& tri = bi.triangleArray;
        tri.vertexFormat        = OPTIX_VERTEX_FORMAT_FLOAT3;
        tri.vertexStrideInBytes = sizeof(float3);
        tri.numVertices         = (unsigned int)meshes[i].vertices.size();
        tri.vertexBuffers       = &vertexPtrs[i];
        tri.indexFormat          = OPTIX_INDICES_FORMAT_UNSIGNED_INT3;
        tri.indexStrideInBytes   = sizeof(uint3);
        tri.numIndexTriplets     = (unsigned int)meshes[i].indices.size();
        tri.indexBuffer          = d_indices[i].devicePtr();
        tri.flags                = inputFlags;
        tri.numSbtRecords        = 1;
    }

    // Compute memory requirements
    OptixAccelBuildOptions accelOptions = {};
    accelOptions.buildFlags = OPTIX_BUILD_FLAG_ALLOW_COMPACTION | OPTIX_BUILD_FLAG_PREFER_FAST_TRACE;
    accelOptions.operation  = OPTIX_BUILD_OPERATION_BUILD;

    OptixAccelBufferSizes bufferSizes;
    OPTIX_CHECK(optixAccelComputeMemoryUsage(
        context, &accelOptions, buildInputs.data(), (unsigned int)buildInputs.size(), &bufferSizes));

    gasTempBuffer.alloc(bufferSizes.tempSizeInBytes);
    gasBuffer.alloc(bufferSizes.outputSizeInBytes);

    OptixTraversableHandle handle = 0;
    OPTIX_CHECK(optixAccelBuild(
        context,
        0,
        &accelOptions,
        buildInputs.data(), (unsigned int)buildInputs.size(),
        gasTempBuffer.devicePtr(), gasTempBuffer.size(),
        gasBuffer.devicePtr(), gasBuffer.size(),
        &handle,
        nullptr, 0
    ));

    CUDA_CHECK(cudaDeviceSynchronize());
    return handle;
}

void Scene::fillSceneRecords(std::vector<SceneHitRecord>& records, OptixProgramGroup hitgroup) {
    records.resize(meshes.size());
    for (size_t i = 0; i < meshes.size(); i++) {
        OPTIX_CHECK(optixSbtRecordPackHeader(hitgroup, &records[i]));
        records[i].data.vertices = (float3*)d_vertices[i].rawPtr();
        records[i].data.normals  = meshes[i].normals.empty()
                                   ? nullptr
                                   : (float3*)d_normals[i].rawPtr();
        records[i].data.indices  = (uint3*)d_indices[i].rawPtr();
        records[i].data.color    = meshes[i].color;
        records[i].data.reflectivity = meshes[i].reflectivity;
    }
}
