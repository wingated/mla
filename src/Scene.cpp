#include "Scene.h"
#include "OptixSetup.h"

void Scene::createTestScene() {
    meshes.clear();

    // Red plane on the left (x = -3)
    {
        Mesh m;
        float3 p0 = {-3.0f, -2.0f, -5.0f};
        float3 p1 = {-3.0f, -2.0f,  5.0f};
        float3 p2 = {-3.0f,  4.0f,  5.0f};
        float3 p3 = {-3.0f,  4.0f, -5.0f};
        m.vertices = {p0, p1, p2, p3};
        m.indices  = {{0,1,2}, {0,2,3}};
        m.color    = {0.9f, 0.2f, 0.2f};
        meshes.push_back(m);
    }

    // Green plane on the right (x = +3)
    {
        Mesh m;
        float3 p0 = {3.0f, -2.0f, -5.0f};
        float3 p1 = {3.0f,  4.0f, -5.0f};
        float3 p2 = {3.0f,  4.0f,  5.0f};
        float3 p3 = {3.0f, -2.0f,  5.0f};
        m.vertices = {p0, p1, p2, p3};
        m.indices  = {{0,1,2}, {0,2,3}};
        m.color    = {0.2f, 0.9f, 0.2f};
        meshes.push_back(m);
    }

    // Blue plane in the back (z = +5, behind the MLA)
    {
        Mesh m;
        float3 p0 = {-5.0f, -2.0f, 5.0f};
        float3 p1 = { 5.0f, -2.0f, 5.0f};
        float3 p2 = { 5.0f,  6.0f, 5.0f};
        float3 p3 = {-5.0f,  6.0f, 5.0f};
        m.vertices = {p0, p1, p2, p3};
        m.indices  = {{0,1,2}, {0,2,3}};
        m.color    = {0.2f, 0.2f, 0.9f};
        meshes.push_back(m);
    }

    // Yellow floor plane (y = -2)
    {
        Mesh m;
        float3 p0 = {-5.0f, -2.0f, -5.0f};
        float3 p1 = { 5.0f, -2.0f, -5.0f};
        float3 p2 = { 5.0f, -2.0f,  5.0f};
        float3 p3 = {-5.0f, -2.0f,  5.0f};
        m.vertices = {p0, p1, p2, p3};
        m.indices  = {{0,1,2}, {0,2,3}};
        m.color    = {0.9f, 0.9f, 0.2f};
        meshes.push_back(m);
    }
}

OptixTraversableHandle Scene::buildGAS(OptixDeviceContext context) {
    // Upload mesh data
    d_vertices.resize(meshes.size());
    d_indices.resize(meshes.size());

    std::vector<OptixBuildInput> buildInputs(meshes.size());
    std::vector<CUdeviceptr> vertexPtrs(meshes.size());
    static uint32_t inputFlags[] = { OPTIX_GEOMETRY_FLAG_NONE };

    for (size_t i = 0; i < meshes.size(); i++) {
        d_vertices[i].allocAndUpload(meshes[i].vertices);
        d_indices[i].allocAndUpload(meshes[i].indices);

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
        records[i].data.normals  = nullptr; // computed from triangles
        records[i].data.indices  = (uint3*)d_indices[i].rawPtr();
        records[i].data.color    = meshes[i].color;
    }
}
