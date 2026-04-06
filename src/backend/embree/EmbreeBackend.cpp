#include "EmbreeBackend.h"
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <thread>
#include <atomic>

static void embreeErrorCallback(void* userPtr, RTCError code, const char* str) {
    fprintf(stderr, "Embree error %d: %s\n", code, str);
}

EmbreeBackend::~EmbreeBackend() {
    cleanup();
}

void EmbreeBackend::init() {
    embreeDevice = rtcNewDevice(nullptr);
    if (!embreeDevice) {
        throw std::runtime_error("Failed to create Embree device");
    }
    rtcSetDeviceErrorFunction(embreeDevice, embreeErrorCallback, nullptr);
    printf("Embree backend initialized (version %d.%d.%d)\n",
           RTC_VERSION_MAJOR, RTC_VERSION_MINOR, RTC_VERSION_PATCH);
}

void EmbreeBackend::cleanup() {
    if (sceneRTC) { rtcReleaseScene(sceneRTC); sceneRTC = nullptr; }
    if (mlaRTC)   { rtcReleaseScene(mlaRTC);   mlaRTC   = nullptr; }
    if (embreeDevice) { rtcReleaseDevice(embreeDevice); embreeDevice = nullptr; }
}

void EmbreeBackend::buildSceneAccel(const std::vector<Mesh>& meshes) {
    sceneMeshes = meshes;

    if (sceneRTC) { rtcReleaseScene(sceneRTC); sceneRTC = nullptr; }
    sceneRTC = rtcNewScene(embreeDevice);

    for (size_t m = 0; m < meshes.size(); m++) {
        const Mesh& mesh = meshes[m];
        RTCGeometry geom = rtcNewGeometry(embreeDevice, RTC_GEOMETRY_TYPE_TRIANGLE);

        // Vertex buffer
        float* verts = (float*)rtcSetNewGeometryBuffer(
            geom, RTC_BUFFER_TYPE_VERTEX, 0, RTC_FORMAT_FLOAT3,
            sizeof(Vec3f), mesh.vertices.size());
        memcpy(verts, mesh.vertices.data(), mesh.vertices.size() * sizeof(Vec3f));

        // Index buffer
        unsigned int* idxs = (unsigned int*)rtcSetNewGeometryBuffer(
            geom, RTC_BUFFER_TYPE_INDEX, 0, RTC_FORMAT_UINT3,
            sizeof(Vec3u), mesh.indices.size());
        memcpy(idxs, mesh.indices.data(), mesh.indices.size() * sizeof(Vec3u));

        rtcCommitGeometry(geom);
        rtcAttachGeometryByID(sceneRTC, geom, (unsigned int)m);
        rtcReleaseGeometry(geom);
    }

    rtcCommitScene(sceneRTC);
    printf("Embree: built scene accel (%zu meshes)\n", meshes.size());
}

// Sphere intersection filter/callback for MLA lenses
// We use RTC_GEOMETRY_TYPE_USER with custom bounds and intersection
struct SpherePrimData {
    Vec3f center;
    float radius;
    unsigned int lensIndex;
};

static void sphereBoundsFunc(const RTCBoundsFunctionArguments* args) {
    const SpherePrimData* data = (const SpherePrimData*)args->geometryUserPtr;
    const SpherePrimData& sp = data[args->primID];
    RTCBounds* bounds = args->bounds_o;
    bounds->lower_x = sp.center.x - sp.radius;
    bounds->lower_y = sp.center.y - sp.radius;
    bounds->lower_z = sp.center.z - sp.radius;
    bounds->upper_x = sp.center.x + sp.radius;
    bounds->upper_y = sp.center.y + sp.radius;
    bounds->upper_z = sp.center.z + sp.radius;
}

static void sphereIntersectFunc(const RTCIntersectFunctionNArguments* args) {
    const SpherePrimData* data = (const SpherePrimData*)args->geometryUserPtr;
    const SpherePrimData& sp = data[args->primID];

    RTCRayHit* rayhit = (RTCRayHit*)args->rayhit;
    RTCRay& ray = rayhit->ray;

    Vec3f origin = {ray.org_x, ray.org_y, ray.org_z};
    Vec3f dir    = {ray.dir_x, ray.dir_y, ray.dir_z};

    float tNear, tFar;
    if (!intersectSphere(origin, dir, sp.center, sp.radius, tNear, tFar))
        return;

    // Report nearest valid hit (front hemisphere)
    if (tNear > ray.tnear && tNear < ray.tfar) {
        ray.tfar = tNear;
        rayhit->hit.Ng_x = origin.x + dir.x * tNear - sp.center.x;
        rayhit->hit.Ng_y = origin.y + dir.y * tNear - sp.center.y;
        rayhit->hit.Ng_z = origin.z + dir.z * tNear - sp.center.z;
        rayhit->hit.primID = args->primID;
        rayhit->hit.geomID = args->geomID;
        rayhit->hit.instID[0] = RTC_INVALID_GEOMETRY_ID;
    }
}

void EmbreeBackend::buildMLAAccel(const std::vector<LensInfo>& lenses,
                                   const MLAParams& params) {
    mlaLenses = lenses;
    mlaParams = params;

    if (mlaRTC) { rtcReleaseScene(mlaRTC); mlaRTC = nullptr; }
    mlaRTC = rtcNewScene(embreeDevice);

    RTCGeometry geom = rtcNewGeometry(embreeDevice, RTC_GEOMETRY_TYPE_USER);

    // Allocate persistent sphere data
    SpherePrimData* sphereData = new SpherePrimData[lenses.size()];
    for (size_t i = 0; i < lenses.size(); i++) {
        sphereData[i].center = lenses[i].center;
        sphereData[i].radius = params.lensRadius;
        sphereData[i].lensIndex = (unsigned int)i;
    }

    rtcSetGeometryUserPrimitiveCount(geom, (unsigned int)lenses.size());
    rtcSetGeometryUserData(geom, sphereData);
    rtcSetGeometryBoundsFunction(geom, sphereBoundsFunc, nullptr);
    rtcSetGeometryIntersectFunction(geom, sphereIntersectFunc);

    rtcCommitGeometry(geom);
    rtcAttachGeometry(mlaRTC, geom);
    rtcReleaseGeometry(geom);

    rtcCommitScene(mlaRTC);
    printf("Embree: built MLA accel (%zu lenses)\n", lenses.size());
}

void EmbreeBackend::allocateEmulsion(int width, int height) {
    emulsionWidth  = width;
    emulsionHeight = height;
    emulsionData.resize(width * height);

    // Initialize with per-lens checkerboard
    int emResX = mlaParams.emulsionResX;
    int emResY = mlaParams.emulsionResY;
    int checkerSize = 4;

    for (int y = 0; y < height; y++) {
        int texelY = y % emResY;
        for (int x = 0; x < width; x++) {
            int texelX = x % emResX;
            bool white = ((texelX / checkerSize) + (texelY / checkerSize)) % 2 == 0;
            float v = white ? 1.0f : 0.0f;
            emulsionData[y * width + x] = {v, v, v, 1.0f};
        }
    }
}

void EmbreeBackend::freeEmulsion() {
    emulsionData.clear();
    emulsionWidth = emulsionHeight = 0;
}

void EmbreeBackend::downloadEmulsion(std::vector<Vec4f>& data) {
    data = emulsionData;
}

void EmbreeBackend::uploadEmulsion(const std::vector<Vec4f>& data) {
    emulsionData = data;
}

void EmbreeBackend::loadEnvironmentMap(const float* rgbaData, int width, int height) {
    envMapWidth  = width;
    envMapHeight = height;
    envMapData.resize(width * height);
    memcpy(envMapData.data(), rgbaData, width * height * sizeof(Vec4f));
}

void EmbreeBackend::freeEnvironmentMap() {
    envMapData.clear();
    envMapWidth = envMapHeight = 0;
}

const Vec4f* EmbreeBackend::getFramebufferData() {
    return framebuffer.data();
}

void EmbreeBackend::resizeFramebuffer(int width, int height) {
    fbWidth  = width;
    fbHeight = height;
    framebuffer.resize(width * height);
}

// ---- Shading helpers ----

Vec3f EmbreeBackend::traceSingleRay(Vec3f origin, Vec3f dir, int depth,
                                     const RenderParams& params) {
    RTCRayHit rayhit;
    rayhit.ray.org_x = origin.x;
    rayhit.ray.org_y = origin.y;
    rayhit.ray.org_z = origin.z;
    rayhit.ray.dir_x = dir.x;
    rayhit.ray.dir_y = dir.y;
    rayhit.ray.dir_z = dir.z;
    rayhit.ray.tnear  = 0.001f;
    rayhit.ray.tfar   = 1e16f;
    rayhit.ray.mask   = 0xFFFFFFFF;
    rayhit.ray.flags  = 0;
    rayhit.hit.geomID = RTC_INVALID_GEOMETRY_ID;
    rayhit.hit.instID[0] = RTC_INVALID_GEOMETRY_ID;

    rtcIntersect1(sceneRTC, &rayhit);

    if (rayhit.hit.geomID == RTC_INVALID_GEOMETRY_ID) {
        // Miss - sample environment map
        return sampleEnvMapHost(dir, envMapData.empty() ? nullptr : envMapData.data(),
                                envMapWidth, envMapHeight);
    }

    return shadeHit(rayhit, dir, depth, params);
}

Vec3f EmbreeBackend::shadeHit(const RTCRayHit& rayhit, Vec3f rayDir, int depth,
                               const RenderParams& params) {
    unsigned int geomID = rayhit.hit.geomID;
    unsigned int primID = rayhit.hit.primID;

    if (geomID >= sceneMeshes.size()) return {1, 0, 1}; // debug magenta

    const Mesh& mesh = sceneMeshes[geomID];
    Vec3u triIdx = mesh.indices[primID];

    // Compute shading normal via barycentrics
    float bu = rayhit.hit.u;
    float bv = rayhit.hit.v;
    Vec3f N;

    if (!mesh.normals.empty()) {
        Vec3f n0 = mesh.normals[triIdx.x];
        Vec3f n1 = mesh.normals[triIdx.y];
        Vec3f n2 = mesh.normals[triIdx.z];
        N = normalize(n0 * (1.0f - bu - bv) + n1 * bu + n2 * bv);
    } else {
        Vec3f v0 = mesh.vertices[triIdx.x];
        Vec3f v1 = mesh.vertices[triIdx.y];
        Vec3f v2 = mesh.vertices[triIdx.z];
        N = normalize(cross(v1 - v0, v2 - v0));
    }

    Vec3f dir = normalize(rayDir);
    if (dot(N, dir) > 0.0f) N = -N;

    Vec3f hitP = make_Vec3f(rayhit.ray.org_x, rayhit.ray.org_y, rayhit.ray.org_z)
               + dir * rayhit.ray.tfar;

    // Directional light from above-right
    Vec3f lightDir = normalize(make_Vec3f(1, 1, 1));
    float NdotL = fmaxf(dot(N, lightDir), 0.0f);
    Vec3f diffuseColor = mesh.color * (0.3f + 0.7f * NdotL);

    Vec3f finalColor = diffuseColor;
    if (mesh.reflectivity > 0.0f && depth < params.maxBounceDepth) {
        Vec3f reflDir = reflect(dir, N);
        Vec3f reflColor = traceSingleRay(hitP + N * 0.001f, reflDir, depth + 1, params);
        finalColor = diffuseColor * (1.0f - mesh.reflectivity) + reflColor * mesh.reflectivity;
    }

    return finalColor;
}

// ---- Preview ----

void EmbreeBackend::preview(const RenderParams& params) {
    if (fbWidth != params.width || fbHeight != params.height)
        resizeFramebuffer(params.width, params.height);

    const int w = params.width;
    const int h = params.height;

    // Parallel over scanlines
    auto renderLine = [&](int y) {
        for (int x = 0; x < w; x++) {
            float u = ((float)x + 0.5f) / (float)w;
            float v = ((float)y + 0.5f) / (float)h;

            Vec3f rayDir = normalize(
                params.cameraW +
                (2.0f * u - 1.0f) * params.cameraU +
                (2.0f * v - 1.0f) * params.cameraV
            );

            Vec3f color = traceSingleRay(params.cameraEye, rayDir, 0, params);
            framebuffer[y * w + x] = {color.x, color.y, color.z, 1.0f};
        }
    };

    // Simple thread pool using hardware concurrency
    unsigned int numThreads = std::thread::hardware_concurrency();
    if (numThreads == 0) numThreads = 4;

    std::atomic<int> nextLine(0);
    std::vector<std::thread> threads;
    for (unsigned int t = 0; t < numThreads; t++) {
        threads.emplace_back([&]() {
            while (true) {
                int y = nextLine.fetch_add(1);
                if (y >= h) break;
                renderLine(y);
            }
        });
    }
    for (auto& t : threads) t.join();
}

// ---- Capture ----

void EmbreeBackend::capture(const RenderParams& params) {
    if (emulsionWidth <= 0 || emulsionHeight <= 0) return;

    const int atlasW = emulsionWidth;
    const int atlasH = emulsionHeight;
    const int emResX = params.mla.emulsionResX;
    const int emResY = params.mla.emulsionResY;

    unsigned int numThreads = std::thread::hardware_concurrency();
    if (numThreads == 0) numThreads = 4;

    printf("Capture launch: %d x %d\n", atlasW, atlasH);

    std::atomic<int> nextLine(0);
    std::vector<std::thread> threads;

    for (unsigned int t = 0; t < numThreads; t++) {
        threads.emplace_back([&, t]() {
            // Per-thread simple RNG (xorshift32)
            uint32_t rngState = (uint32_t)(t * 1234567u + 42u);
            auto xorshift = [&]() -> float {
                rngState ^= rngState << 13;
                rngState ^= rngState >> 17;
                rngState ^= rngState << 5;
                return (float)(rngState & 0x00FFFFFF) / (float)0x01000000;
            };

            while (true) {
                int y = nextLine.fetch_add(1);
                if (y >= atlasH) break;

                int lensY = y / emResY;
                int texelY = y % emResY;

                for (int x = 0; x < atlasW; x++) {
                    int lensX = x / emResX;
                    int texelX = x % emResX;

                    if (lensX >= params.mla.gridResX || lensY >= params.mla.gridResY)
                        continue;

                    float u = ((float)texelX + 0.5f) / (float)emResX;
                    float v = ((float)texelY + 0.5f) / (float)emResY;

                    // Debug mode 1: UV colors
                    if (params.captureDebugMode == 1) {
                        emulsionData[y * atlasW + x] = {u, v, 0.0f, 1.0f};
                        continue;
                    }

                    // Compute lens center
                    float pitch = params.mla.lensPitch;
                    float cx = lensX * pitch + (lensY % 2) * pitch * 0.5f;
                    float cy = lensY * pitch * 0.866025f;
                    float cz = 0.0f;
                    Vec3f lensCenter = params.mla.mlaOrigin + make_Vec3f(cx, cy, cz);
                    float radius = params.mla.lensRadius;

                    Vec3f lensAxis = {0, 0, -1};
                    Vec2f uv = {u, v};
                    Vec3f backDir = emulsionUVtoDir(uv, lensAxis);
                    Vec3f emulsionPoint = lensCenter + backDir * radius;
                    Vec3f frontDir = -lensAxis;

                    // Debug mode 2: refracted direction
                    if (params.captureDebugMode == 2) {
                        Vec3f frontPoint = lensCenter + frontDir * radius;
                        Vec3f rayDir = normalize(frontPoint - emulsionPoint);
                        Vec3f outwardNormal = normalize(frontPoint - lensCenter);
                        Vec3f refractedDir;
                        if (!refract(rayDir, -outwardNormal, params.mla.ior, 1.0f, refractedDir)) {
                            emulsionData[y * atlasW + x] = {1, 0, 0, 1};
                        } else {
                            emulsionData[y * atlasW + x] = {
                                fabsf(refractedDir.x), fabsf(refractedDir.y),
                                fabsf(refractedDir.z), 1.0f
                            };
                        }
                        continue;
                    }

                    // Re-seed RNG per pixel for determinism
                    rngState = (uint32_t)(x + y * atlasW + 1) * 2654435761u;

                    Vec3f colorSum = {0, 0, 0};
                    int validSamples = 0;

                    for (int s = 0; s < params.captureNumSamples; s++) {
                        float r1 = xorshift();
                        float r2 = xorshift();

                        float sinTheta = sqrtf(1.0f - r1 * r1);
                        float phi = 2.0f * (float)M_PI * r2;

                        Vec3f up;
                        if (fabsf(frontDir.y) < 0.99f)
                            up = {0, 1, 0};
                        else
                            up = {1, 0, 0};
                        Vec3f right = normalize(cross(frontDir, up));
                        up = normalize(cross(right, frontDir));

                        Vec3f sampleDir = r1 * frontDir + sinTheta * (cosf(phi) * up + sinf(phi) * right);
                        Vec3f frontPoint = lensCenter + normalize(sampleDir) * radius;

                        Vec3f rayDir = normalize(frontPoint - emulsionPoint);
                        Vec3f outwardNormal = normalize(frontPoint - lensCenter);
                        Vec3f refractedDir;
                        if (!refract(rayDir, -outwardNormal, params.mla.ior, 1.0f, refractedDir))
                            continue;

                        Vec3f sceneColor = traceSingleRay(
                            frontPoint + outwardNormal * 0.001f,
                            refractedDir, 0, params);

                        colorSum += sceneColor;
                        validSamples++;
                    }

                    Vec4f pixel;
                    if (params.captureDebugMode == 3) {
                        float validRatio = (float)validSamples / (float)params.captureNumSamples;
                        pixel = {1.0f - validRatio, validRatio, 0.0f, 1.0f};
                    } else if (params.captureDebugMode == 4) {
                        float brightness = (float)validSamples / (float)params.captureNumSamples;
                        pixel = {brightness, brightness, brightness, 1.0f};
                    } else {
                        Vec3f finalColor;
                        if (validSamples > 0)
                            finalColor = colorSum / (float)validSamples;
                        else
                            finalColor = {0, 0, 0};
                        pixel = {finalColor.x, finalColor.y, finalColor.z, 1.0f};
                    }
                    emulsionData[y * atlasW + x] = pixel;
                }
            }
        });
    }
    for (auto& th : threads) th.join();
    printf("Capture complete.\n");
}

// ---- Playback ----

void EmbreeBackend::playback(const RenderParams& params) {
    if (fbWidth != params.width || fbHeight != params.height)
        resizeFramebuffer(params.width, params.height);

    const int w = params.width;
    const int h = params.height;

    unsigned int numThreads = std::thread::hardware_concurrency();
    if (numThreads == 0) numThreads = 4;

    std::atomic<int> nextLine(0);
    std::vector<std::thread> threads;

    for (unsigned int t = 0; t < numThreads; t++) {
        threads.emplace_back([&]() {
            while (true) {
                int y = nextLine.fetch_add(1);
                if (y >= h) break;

                for (int x = 0; x < w; x++) {
                    float u = ((float)x + 0.5f) / (float)w;
                    float v = ((float)y + 0.5f) / (float)h;

                    Vec3f rayDir = normalize(
                        params.cameraW +
                        (2.0f * u - 1.0f) * params.cameraU +
                        (2.0f * v - 1.0f) * params.cameraV
                    );
                    Vec3f rayOrigin = params.cameraEye;

                    // Trace against MLA spheres
                    RTCRayHit rayhit;
                    rayhit.ray.org_x = rayOrigin.x;
                    rayhit.ray.org_y = rayOrigin.y;
                    rayhit.ray.org_z = rayOrigin.z;
                    rayhit.ray.dir_x = rayDir.x;
                    rayhit.ray.dir_y = rayDir.y;
                    rayhit.ray.dir_z = rayDir.z;
                    rayhit.ray.tnear  = 0.001f;
                    rayhit.ray.tfar   = 1e16f;
                    rayhit.ray.mask   = 0xFFFFFFFF;
                    rayhit.ray.flags  = 0;
                    rayhit.hit.geomID = RTC_INVALID_GEOMETRY_ID;
                    rayhit.hit.instID[0] = RTC_INVALID_GEOMETRY_ID;

                    rtcIntersect1(mlaRTC, &rayhit);

                    if (rayhit.hit.geomID == RTC_INVALID_GEOMETRY_ID) {
                        // Miss
                        if (params.transparentMiss) {
                            framebuffer[y * w + x] = {0, 0, 0, 0};
                        } else {
                            Vec3f color = sampleEnvMapHost(rayDir,
                                envMapData.empty() ? nullptr : envMapData.data(),
                                envMapWidth, envMapHeight);
                            framebuffer[y * w + x] = {color.x, color.y, color.z, 1.0f};
                        }
                        continue;
                    }

                    // Hit a lens sphere
                    unsigned int lensIdx = rayhit.hit.primID;
                    if (lensIdx >= mlaLenses.size()) {
                        framebuffer[y * w + x] = {1, 0, 1, 1};
                        continue;
                    }

                    Vec3f lensCenter = mlaLenses[lensIdx].center;
                    float radius = mlaParams.lensRadius;

                    Vec3f hitP = rayOrigin + rayDir * rayhit.ray.tfar;
                    Vec3f outwardNormal = normalize(hitP - lensCenter);

                    // Refract air -> glass
                    Vec3f refractedDir;
                    if (!refract(normalize(rayDir), outwardNormal, 1.0f, mlaParams.ior, refractedDir)) {
                        framebuffer[y * w + x] = {0.05f, 0.05f, 0.05f, 1.0f};
                        continue;
                    }

                    // Find back hemisphere exit
                    float tNear, tFar;
                    if (!intersectSphere(hitP + refractedDir * 0.0001f, refractedDir,
                                         lensCenter, radius, tNear, tFar)) {
                        framebuffer[y * w + x] = {1, 0, 1, 1};
                        continue;
                    }

                    Vec3f backHitP = hitP + refractedDir * (0.0001f + tFar);
                    Vec3f localP = normalize(backHitP - lensCenter);

                    Vec3f lensAxis = {0, 0, -1};
                    if (dot(localP, lensAxis) < 0.0f) {
                        framebuffer[y * w + x] = {0.1f, 0.1f, 0.1f, 1.0f};
                        continue;
                    }

                    Vec2f emUV = emulsionUV(localP, lensAxis);

                    // Map to atlas coordinates
                    int lensIdxX = mlaLenses[lensIdx].indexX;
                    int lensIdxY = mlaLenses[lensIdx].indexY;
                    int atlasOffX = lensIdxX * mlaParams.emulsionResX;
                    int atlasOffY = lensIdxY * mlaParams.emulsionResY;

                    float atlasU = ((float)atlasOffX + emUV.x * (float)mlaParams.emulsionResX)
                                   / (float)emulsionWidth;
                    float atlasV = ((float)atlasOffY + emUV.y * (float)mlaParams.emulsionResY)
                                   / (float)emulsionHeight;

                    Vec4f texColor = sampleBilinear(emulsionData.data(),
                        emulsionWidth, emulsionHeight, atlasU, atlasV);

                    framebuffer[y * w + x] = {texColor.x, texColor.y, texColor.z, 1.0f};
                }
            }
        });
    }
    for (auto& th : threads) th.join();
}
