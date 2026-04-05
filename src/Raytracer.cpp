#include "Raytracer.h"
#include "Scene.h"
#include "MLASystem.h"
#include <cstdio>
#include <cmath>
#include <random>
#include <algorithm>

#ifdef _OPENMP
#include <omp.h>
#endif

// ---- Simple thread-local RNG ----

struct PCG32 {
    uint64_t state, inc;

    PCG32(uint64_t seed = 0, uint64_t seq = 0) {
        state = 0;
        inc = (seq << 1u) | 1u;
        next();
        state += seed;
        next();
    }

    uint32_t next() {
        uint64_t oldstate = state;
        state = oldstate * 6364136223846793005ULL + inc;
        uint32_t xorshifted = (uint32_t)(((oldstate >> 18u) ^ oldstate) >> 27u);
        uint32_t rot = (uint32_t)(oldstate >> 59u);
        return (xorshifted >> rot) | (xorshifted << ((-rot) & 31));
    }

    float uniform() {
        return (float)next() / (float)0xFFFFFFFFu;
    }
};

// ---- Initialization ----

void Raytracer::init() {
    // Nothing to initialize for CPU raytracer
}

void Raytracer::buildScene(Scene& scene) {
    triangles.clear();
    meshMaterials.clear();
    meshGeometry.clear();

    const auto& meshes = scene.getMeshes();
    for (size_t m = 0; m < meshes.size(); m++) {
        const auto& mesh = meshes[m];
        MeshMaterial mat;
        mat.color = mesh.color;
        mat.reflectivity = mesh.reflectivity;
        meshMaterials.push_back(mat);

        MeshGeometry geom;
        geom.vertices = mesh.vertices.data();
        geom.normals = mesh.normals.empty() ? nullptr : mesh.normals.data();
        geom.indices = mesh.indices.data();
        meshGeometry.push_back(geom);

        for (size_t i = 0; i < mesh.indices.size(); i++) {
            BVHTriangle tri;
            uint3 idx = mesh.indices[i];
            tri.v0 = mesh.vertices[idx.x];
            tri.v1 = mesh.vertices[idx.y];
            tri.v2 = mesh.vertices[idx.z];
            if (!mesh.normals.empty()) {
                tri.n0 = mesh.normals[idx.x];
                tri.n1 = mesh.normals[idx.y];
                tri.n2 = mesh.normals[idx.z];
            } else {
                float3 e1 = tri.v1 - tri.v0;
                float3 e2 = tri.v2 - tri.v0;
                float3 n = normalize(cross(e1, e2));
                tri.n0 = tri.n1 = tri.n2 = n;
            }
            tri.meshIndex = (int)m;
            tri.triIndex = (int)i;
            triangles.push_back(tri);
        }
    }

    sceneBVH.build(triangles);
    printf("BVH built: %d triangles from %d meshes\n",
           (int)triangles.size(), (int)meshes.size());
}

// ---- Optics (ported from common_device.h) ----

bool Raytracer::refract(float3 I, float3 N, float n1, float n2, float3& refracted) {
    float eta = n1 / n2;
    float cosI = -dot(I, N);
    float sin2T = eta * eta * (1.0f - cosI * cosI);
    if (sin2T > 1.0f) return false;
    float cosT = sqrtf(1.0f - sin2T);
    refracted = eta * I + (eta * cosI - cosT) * N;
    refracted = normalize(refracted);
    return true;
}

float Raytracer::fresnelSchlick(float cosTheta, float n1, float n2) {
    float r0 = (n1 - n2) / (n1 + n2);
    r0 = r0 * r0;
    float x = 1.0f - cosTheta;
    return r0 + (1.0f - r0) * x * x * x * x * x;
}

bool Raytracer::intersectSphere(float3 rayOrigin, float3 rayDir,
                                float3 center, float radius,
                                float& tNear, float& tFar) {
    float3 oc = rayOrigin - center;
    float a = dot(rayDir, rayDir);
    float b = 2.0f * dot(oc, rayDir);
    float c = dot(oc, oc) - radius * radius;
    float discriminant = b * b - 4.0f * a * c;
    if (discriminant < 0.0f) return false;
    float sqrtD = sqrtf(discriminant);
    tNear = (-b - sqrtD) / (2.0f * a);
    tFar  = (-b + sqrtD) / (2.0f * a);
    return true;
}

Raytracer::ConcentricLensResult Raytracer::traceConcentricLens(
    float3 entryPoint, float3 incomingDir, float3 center,
    const float* radii, const float* iors, int numShells) {
    ConcentricLensResult result;
    result.valid = false;
    result.fresnelT = 1.0f;

    float3 pos = entryPoint;
    float3 dir = incomingDir;
    float currentIOR = 1.0f;

    // Phase 1: Refract into outermost shell
    float3 normal = normalize(pos - center);
    float cosI = fabsf(dot(dir, normal));
    result.fresnelT *= (1.0f - fresnelSchlick(cosI, currentIOR, iors[0]));

    float3 newDir;
    if (!refract(dir, normal, currentIOR, iors[0], newDir)) return result;
    dir = newDir;
    currentIOR = iors[0];

    // Phase 2: Trace inward through inner shells
    int deepestShell = 0;
    for (int s = 1; s < numShells; s++) {
        float tNear, tFar;
        if (!intersectSphere(pos + dir * 0.0001f, dir, center, radii[s], tNear, tFar))
            break;
        if (tNear < 0.0f) break;

        pos = pos + dir * (0.0001f + tNear);
        normal = normalize(pos - center);
        cosI = fabsf(dot(dir, normal));
        result.fresnelT *= (1.0f - fresnelSchlick(cosI, currentIOR, iors[s]));

        if (!refract(dir, normal, currentIOR, iors[s], newDir))
            break;
        dir = newDir;
        currentIOR = iors[s];
        deepestShell = s;
    }

    // Phase 3: Trace outward from deepest shell back to outermost
    for (int s = deepestShell; s >= 0; s--) {
        float tNear, tFar;
        if (!intersectSphere(pos + dir * 0.0001f, dir, center, radii[s], tNear, tFar))
            return result;

        pos = pos + dir * (0.0001f + tFar);

        if (s > 0) {
            normal = normalize(pos - center);
            float nextIOR = iors[s - 1];
            cosI = fabsf(dot(dir, normal));
            result.fresnelT *= (1.0f - fresnelSchlick(cosI, currentIOR, nextIOR));

            if (!refract(dir, -normal, currentIOR, nextIOR, newDir))
                return result;
            dir = newDir;
            currentIOR = nextIOR;
        }
    }

    result.backHitP = pos;
    result.valid = true;
    return result;
}

float2 Raytracer::emulsionUV(float3 localP, float3 lensAxis) {
    float3 up;
    if (fabsf(lensAxis.y) < 0.99f)
        up = make_float3(0, 1, 0);
    else
        up = make_float3(1, 0, 0);

    float3 right = normalize(cross(lensAxis, up));
    up = normalize(cross(right, lensAxis));

    float cosTheta = dot(localP, lensAxis);
    float projX = dot(localP, up);
    float projY = dot(localP, right);

    float denom = 1.0f + std::max(cosTheta, 1e-6f);
    float sx = projX / denom;
    float sy = projY / denom;

    float u = 0.5f + sx * 0.5f;
    float v = 0.5f + sy * 0.5f;

    u = std::clamp(u, 0.0f, 1.0f);
    v = std::clamp(v, 0.0f, 1.0f);

    return make_float2(u, v);
}

float3 Raytracer::emulsionUVtoDir(float2 uv, float3 lensAxis) {
    float3 up;
    if (fabsf(lensAxis.y) < 0.99f)
        up = make_float3(0, 1, 0);
    else
        up = make_float3(1, 0, 0);

    float3 right = normalize(cross(lensAxis, up));
    up = normalize(cross(right, lensAxis));

    float sx = 2.0f * (uv.x - 0.5f);
    float sy = 2.0f * (uv.y - 0.5f);
    float r2 = sx * sx + sy * sy;

    if (r2 > 1.0f) {
        float s = 1.0f / sqrtf(r2);
        sx *= s;
        sy *= s;
        r2 = 1.0f;
    }

    float denom = 1.0f + r2;
    float comp_axis  = (1.0f - r2) / denom;
    float comp_up    = 2.0f * sx / denom;
    float comp_right = 2.0f * sy / denom;

    float3 dir = comp_axis * lensAxis + comp_up * up + comp_right * right;
    return normalize(dir);
}

bool Raytracer::emulsionUVinDisk(float u, float v) {
    float sx = 2.0f * (u - 0.5f);
    float sy = 2.0f * (v - 0.5f);
    return (sx * sx + sy * sy) <= 1.0f;
}

// ---- Environment map sampling ----

float3 Raytracer::sampleEnvMap(float3 rayDir, const Image* envMap) {
    if (!envMap || envMap->empty()) {
        // Default sky gradient
        float3 d = normalize(rayDir);
        float t = 0.5f * (d.y + 1.0f);
        return make_float3(1, 1, 1) * (1.0f - t) + make_float3(0.5f, 0.7f, 1.0f) * t;
    }
    float3 d = normalize(rayDir);
    float u = 0.5f + atan2f(d.z, d.x) / (2.0f * (float)M_PI);
    float v = 0.5f - asinf(std::clamp(d.y, -1.0f, 1.0f)) / (float)M_PI;
    float4 c = envMap->sampleBilinearWrapU(u, v);
    return make_float3(c.x, c.y, c.z);
}

// ---- Scene shading (replaces closesthit + miss programs) ----

float3 Raytracer::shadeHit(const HitRecord& hit, float3 rayOrigin, float3 rayDir,
                           int depth, const LaunchParams& params) {
    const BVHTriangle& tri = triangles[hit.triIndex +
        // Actually, the BVH stores triIndex as index within the mesh, but after build
        // the triangles are reordered. We need the global triangle index.
        0]; // BVH already gives us the right triangle via the reordered array

    // Interpolate normal using barycentric coordinates
    // hit.u = beta (weight of v1), hit.v = gamma (weight of v2)
    // alpha = 1 - beta - gamma (weight of v0)
    float w0 = 1.0f - hit.u - hit.v;
    float w1 = hit.u;
    float w2 = hit.v;

    // Get the actual triangle from the BVH (already reordered by build)
    // We stored normals in the BVHTriangle
    int mi = hit.meshIndex;

    // Look up the triangle in the reordered array
    // hit comes from sceneBVH.trace() which indexes into the reordered triangles array
    // We need to find the triangle. The HitRecord's triIndex is the original tri index,
    // but actually the BVH stores the mesh/tri index in BVHTriangle. After nth_element
    // reordering, the triangles vector is shuffled but each triangle carries its own
    // meshIndex. So we can look up the triangle at the position the BVH found it.
    // Actually, the BVH trace returns triIndex from BVHTriangle.triIndex, but that's
    // the *original* mesh triangle index. We need the position in the reordered array.

    // Let me re-examine. In BVH::traceNode, we iterate:
    //   const BVHTriangle& tri = (*tris)[i];
    //   closest.triIndex = tri.triIndex;
    //   closest.meshIndex = tri.meshIndex;
    // So meshIndex and triIndex come from BVHTriangle fields.
    // But the BVHTriangle stores precomputed normals n0,n1,n2 already!

    // So we don't need to look up the mesh geometry - we can interpolate from the BVHTriangle.
    // But we need to find which BVHTriangle was hit. The BVH trace doesn't tell us the
    // array position directly... Let me fix this.

    // Actually, looking at the hit record: it has meshIndex and triIndex.
    // The normals are stored in the BVHTriangle. We need the BVH to return a pointer
    // or index into the reordered triangle array.

    // Simpler approach: store the interpolated normal in the hit record, or look up the
    // triangle from the BVH. Since the BVH is a member, and traceNode stores into closest,
    // the cleanest fix is to just search. But that's slow.

    // Better: I'll use the meshGeometry lookup. The triIndex in BVHTriangle is the
    // triangle's index within its mesh. Let's use that.

    float3 N;
    const auto& geom = meshGeometry[mi];
    if (geom.normals) {
        uint3 triIdx = geom.indices[hit.triIndex];
        float3 n0 = geom.normals[triIdx.x];
        float3 n1 = geom.normals[triIdx.y];
        float3 n2 = geom.normals[triIdx.z];
        N = normalize(n0 * w0 + n1 * w1 + n2 * w2);
    } else {
        uint3 triIdx = geom.indices[hit.triIndex];
        float3 v0 = geom.vertices[triIdx.x];
        float3 v1 = geom.vertices[triIdx.y];
        float3 v2 = geom.vertices[triIdx.z];
        float3 e1 = v1 - v0;
        float3 e2 = v2 - v0;
        N = normalize(cross(e1, e2));
    }

    // Flip normal to face incoming ray
    float3 dir = normalize(rayDir);
    if (dot(N, dir) > 0.0f) N = -N;

    // Hit point
    float3 hitP = rayOrigin + dir * hit.t;

    // Simple directional light from above-right
    float3 lightDir = normalize(make_float3(1, 1, 1));
    float NdotL = std::max(dot(N, lightDir), 0.0f);
    float3 diffuseColor = meshMaterials[mi].color * (0.3f + 0.7f * NdotL);

    // Reflection
    float3 finalColor = diffuseColor;
    float refl = meshMaterials[mi].reflectivity;
    if (refl > 0.0f && depth < params.maxBounceDepth) {
        float3 reflDir = reflect(dir, N);
        float3 reflColor = shadeScene(hitP + N * 0.001f, reflDir, depth + 1, params);
        finalColor = diffuseColor * (1.0f - refl) + reflColor * refl;
    }

    return finalColor;
}

float3 Raytracer::shadeScene(float3 rayOrigin, float3 rayDir, int depth,
                             const LaunchParams& params) {
    HitRecord hit = sceneBVH.trace(rayOrigin, rayDir, 0.001f, 1e16f);
    if (hit.hit) {
        return shadeHit(hit, rayOrigin, rayDir, depth, params);
    }
    return sampleEnvMap(rayDir, params.envMap);
}

// ---- Preview rendering ----

void Raytracer::preview(const LaunchParams& params, Image& framebuffer) {
    int w = params.width;
    int h = params.height;
    framebuffer.resize(w, h);

    #pragma omp parallel for schedule(dynamic, 8) collapse(2)
    for (int y = 0; y < h; y++) {
        for (int x = 0; x < w; x++) {
            float u = ((float)x + 0.5f) / (float)w;
            float v = ((float)y + 0.5f) / (float)h;

            float3 rayDir = normalize(
                params.camera.W +
                (2.0f * u - 1.0f) * params.camera.U +
                (2.0f * v - 1.0f) * params.camera.V
            );
            float3 rayOrigin = params.camera.eye;

            float3 color = shadeScene(rayOrigin, rayDir, 0, params);
            framebuffer.at(x, y) = make_float4(color.x, color.y, color.z, 1.0f);
        }
    }
}

// ---- Capture (forward splat) ----

void Raytracer::capture(MLASystem& mla, const LaunchParams& params) {
    const MLAParams& mp = params.mla;
    int numLenses = mp.gridResX * mp.gridResY;
    int samplesPerLens = params.samplesPerLens;

    AccumBuffer* accum = params.accumBuffer;
    if (!accum) return;

    if (params.captureDebugMode != 0) {
        // Debug modes: per-texel launch
        int emResX = mp.emulsionResX;
        int emResY = mp.emulsionResY;
        int atlasW = mp.gridResX * emResX;
        int atlasH = mp.gridResY * emResY;
        Image* emulsion = params.emulsionImage;
        if (!emulsion) return;

        #pragma omp parallel for schedule(dynamic, 8) collapse(2)
        for (int ay = 0; ay < atlasH; ay++) {
            for (int ax = 0; ax < atlasW; ax++) {
                int lensX = ax / emResX;
                int lensY = ay / emResY;
                if (lensX >= mp.gridResX || lensY >= mp.gridResY) continue;

                int texelX = ax % emResX;
                int texelY = ay % emResY;
                float u = ((float)texelX + 0.5f) / (float)emResX;
                float v = ((float)texelY + 0.5f) / (float)emResY;

                if (!emulsionUVinDisk(u, v)) {
                    emulsion->at(ax, ay) = make_float4(0, 0, 0, 0);
                    continue;
                }

                if (params.captureDebugMode == 1) {
                    emulsion->at(ax, ay) = make_float4(u, v, 0.0f, 1.0f);
                    continue;
                }

                float pitch = mp.lensPitch;
                float cx = lensX * pitch + (lensY % 2) * pitch * 0.5f;
                float cy = lensY * pitch * 0.866025f;
                float3 lensCenter = mp.mlaOrigin + make_float3(cx, cy, 0.0f);
                float radius = mp.lensRadius;
                float3 lensAxis = make_float3(0, 0, -1);
                float3 frontDir = make_float3(0, 0, 1);

                float2 uv2 = make_float2(u, v);
                float3 backDir = emulsionUVtoDir(uv2, lensAxis);
                float3 emulsionPoint = lensCenter + backDir * radius;

                if (params.captureDebugMode == 2) {
                    float3 frontPoint = lensCenter + frontDir * radius;
                    float3 rayDir = normalize(frontPoint - emulsionPoint);
                    float3 outwardNormal = normalize(frontPoint - lensCenter);
                    float3 refractedDir;
                    float4 pixel;
                    if (!refract(rayDir, -outwardNormal, mp.shellIORs[0], 1.0f, refractedDir)) {
                        pixel = make_float4(1.0f, 0.0f, 0.0f, 1.0f);
                    } else {
                        pixel = make_float4(fabsf(refractedDir.x), fabsf(refractedDir.y),
                                            fabsf(refractedDir.z), 1.0f);
                    }
                    emulsion->at(ax, ay) = pixel;
                    continue;
                }

                // Modes 3-4
                PCG32 rng(ax + ay * atlasW);
                int validSamples = 0;
                int numSamples = 32;

                for (int s = 0; s < numSamples; s++) {
                    float r1 = rng.uniform();
                    float r2 = rng.uniform();
                    float sinTheta = sqrtf(1.0f - r1 * r1);
                    float phi = 2.0f * (float)M_PI * r2;

                    float3 up2 = make_float3(0, 1, 0);
                    float3 right2 = normalize(cross(frontDir, up2));
                    up2 = normalize(cross(right2, frontDir));
                    float3 sampleDir = r1 * frontDir + sinTheta * (cosf(phi) * up2 + sinf(phi) * right2);
                    float3 frontPoint = lensCenter + normalize(sampleDir) * radius;
                    float3 rayDir = normalize(frontPoint - emulsionPoint);
                    float3 outwardNormal = normalize(frontPoint - lensCenter);
                    float3 refractedDir;
                    if (refract(rayDir, -outwardNormal, mp.shellIORs[0], 1.0f, refractedDir))
                        validSamples++;
                }

                float4 pixel;
                float validRatio = (float)validSamples / (float)numSamples;
                if (params.captureDebugMode == 3)
                    pixel = make_float4(1.0f - validRatio, validRatio, 0.0f, 1.0f);
                else
                    pixel = make_float4(validRatio, validRatio, validRatio, 1.0f);
                emulsion->at(ax, ay) = pixel;
            }
        }
        return;
    }

    // Mode 0: Forward splat capture
    printf("Capture: %d samples/lens, %d lenses\n", samplesPerLens, numLenses);

    #pragma omp parallel for schedule(dynamic, 1)
    for (int lensIdx = 0; lensIdx < numLenses; lensIdx++) {
        int lensX = lensIdx % mp.gridResX;
        int lensY = lensIdx / mp.gridResX;

        float pitch = mp.lensPitch;
        float cx = lensX * pitch + (lensY % 2) * pitch * 0.5f;
        float cy = lensY * pitch * 0.866025f;
        float3 lensCenter = mp.mlaOrigin + make_float3(cx, cy, 0.0f);
        float radius = mp.lensRadius;
        float3 lensAxis = make_float3(0, 0, -1);
        float3 frontDir = make_float3(0, 0, 1);

        PCG32 rng(lensIdx * 12345ULL + 67890ULL);

        for (int s = 0; s < samplesPerLens; s++) {
            // 1. Pick a random point on the front hemisphere
            float r1 = rng.uniform();
            float r2 = rng.uniform();
            float sinTheta = sqrtf(1.0f - r1 * r1);
            float phi = 2.0f * (float)M_PI * r2;

            float3 up = make_float3(0, 1, 0);
            float3 right = normalize(cross(frontDir, up));
            up = normalize(cross(right, frontDir));

            float3 surfDir = r1 * frontDir + sinTheta * (cosf(phi) * up + sinf(phi) * right);
            float3 frontPoint = lensCenter + normalize(surfDir) * radius;
            float3 outwardNormal = normalize(frontPoint - lensCenter);

            // 2. Pick a random outgoing direction from surface point
            float d1 = rng.uniform();
            float d2 = rng.uniform();
            float dSinTheta = sqrtf(1.0f - d1 * d1);
            float dPhi = 2.0f * (float)M_PI * d2;

            float3 nUp;
            if (fabsf(outwardNormal.y) < 0.99f)
                nUp = make_float3(0, 1, 0);
            else
                nUp = make_float3(1, 0, 0);
            float3 nRight = normalize(cross(outwardNormal, nUp));
            nUp = normalize(cross(nRight, outwardNormal));

            float3 outDir = d1 * outwardNormal + dSinTheta * (cosf(dPhi) * nUp + sinf(dPhi) * nRight);
            outDir = normalize(outDir);

            // 3. Trace into scene
            float3 sceneColor = shadeScene(frontPoint + outwardNormal * 0.001f,
                                           outDir, 0, params);

            // 4. Trace through lens to emulsion
            float3 inDir = -outDir;
            ConcentricLensResult lensResult = traceConcentricLens(
                frontPoint, inDir, lensCenter,
                mp.shellRadii, mp.shellIORs, mp.numShells);
            if (!lensResult.valid) continue;

            float3 backHitP = lensResult.backHitP;
            float T = lensResult.fresnelT;
            float cosI = dot(outDir, outwardNormal);

            float3 localP = normalize(backHitP - lensCenter);
            if (dot(localP, lensAxis) < 0.0f) continue;

            float2 emUV = emulsionUV(localP, lensAxis);
            if (!emulsionUVinDisk(emUV.x, emUV.y)) continue;

            int emResX = mp.emulsionResX;
            int emResY = mp.emulsionResY;
            int atlasOffsetX = lensX * emResX;
            int atlasOffsetY = lensY * emResY;
            int texelX = atlasOffsetX + std::min((int)(emUV.x * emResX), emResX - 1);
            int texelY = atlasOffsetY + std::min((int)(emUV.y * emResY), emResY - 1);

            float weight = T * cosI;
            int bufIdx = (texelY * accum->width() + texelX) * 4;
            float* buf = accum->data();

            #pragma omp atomic
            buf[bufIdx + 0] += sceneColor.x * weight;
            #pragma omp atomic
            buf[bufIdx + 1] += sceneColor.y * weight;
            #pragma omp atomic
            buf[bufIdx + 2] += sceneColor.z * weight;
        }
    }

    printf("Capture complete.\n");
}

// ---- Playback rendering ----

void Raytracer::playback(const LaunchParams& params, Image& framebuffer) {
    int w = params.width;
    int h = params.height;
    framebuffer.resize(w, h);

    const MLAParams& mp = params.mla;
    const auto& lenses = *params.lenses;
    const Image* emulsion = params.emulsionImage;

    #pragma omp parallel for schedule(dynamic, 8) collapse(2)
    for (int y = 0; y < h; y++) {
        for (int x = 0; x < w; x++) {
            float3 rayOrigin = params.camera.eye;
            int spp = params.playbackSPP;

            float3 accum = make_float3(0, 0, 0);
            float accumAlpha = 0.0f;

            PCG32 rng(x + y * w);

            for (int s = 0; s < spp; s++) {
                float jx = (spp == 1) ? 0.5f : rng.uniform();
                float jy = (spp == 1) ? 0.5f : rng.uniform();
                float u = ((float)x + jx) / (float)w;
                float v = ((float)y + jy) / (float)h;

                float3 rayDir = normalize(
                    params.camera.W +
                    (2.0f * u - 1.0f) * params.camera.U +
                    (2.0f * v - 1.0f) * params.camera.V
                );

                // Test intersection against all lenses
                float bestT = 1e30f;
                int bestLens = -1;

                for (size_t li = 0; li < lenses.size(); li++) {
                    float3 center = lenses[li].center;
                    float tNear, tFar;
                    if (intersectSphere(rayOrigin, rayDir, center, mp.lensRadius, tNear, tFar)) {
                        if (tNear > 0.001f && tNear < bestT) {
                            bestT = tNear;
                            bestLens = (int)li;
                        }
                    }
                }

                if (bestLens < 0) {
                    // Miss
                    if (params.transparentMiss) {
                        // Alpha = 0 for compositing
                    } else {
                        float3 envColor = sampleEnvMap(rayDir, params.envMap);
                        accum += envColor;
                        accumAlpha += 1.0f;
                    }
                    continue;
                }

                // Closest-hit on MLA sphere
                const LensInfo& lens = lenses[bestLens];
                float3 hitP = rayOrigin + rayDir * bestT;

                ConcentricLensResult lensResult = traceConcentricLens(
                    hitP, normalize(rayDir), lens.center,
                    mp.shellRadii, mp.shellIORs, mp.numShells);

                if (!lensResult.valid) {
                    accum += make_float3(0.05f, 0.05f, 0.05f);
                    accumAlpha += 1.0f;
                    continue;
                }

                float fresnelT = lensResult.fresnelT;
                float3 backHitP = lensResult.backHitP;

                float3 localP = normalize(backHitP - lens.center);
                float3 lensAxis = make_float3(0, 0, -1);

                if (dot(localP, lensAxis) < 0.0f) {
                    accum += make_float3(0.1f, 0.1f, 0.1f);
                    accumAlpha += 1.0f;
                    continue;
                }

                float3 lookupP = localP;
                if (params.flipEmulsionX) lookupP.x = -lookupP.x;
                if (params.flipEmulsionY) lookupP.y = -lookupP.y;
                float2 uv = emulsionUV(lookupP, lensAxis);

                // Map to atlas coordinates
                int emResX = mp.emulsionResX;
                int emResY = mp.emulsionResY;
                int atlasOffsetX = lens.indexX * emResX;
                int atlasOffsetY = lens.indexY * emResY;
                int atlasW = mp.gridResX * emResX;
                int atlasH = mp.gridResY * emResY;

                float atlasU = ((float)atlasOffsetX + uv.x * (float)emResX) / (float)atlasW;
                float atlasV = ((float)atlasOffsetY + uv.y * (float)emResY) / (float)atlasH;

                float4 texColor = emulsion->sampleBilinear(atlasU, atlasV);

                accum += make_float3(texColor.x * fresnelT, texColor.y * fresnelT, texColor.z * fresnelT);
                accumAlpha += fresnelT;
            }

            float invSPP = 1.0f / (float)spp;
            accum = accum * invSPP;
            accumAlpha *= invSPP;

            framebuffer.at(x, y) = make_float4(accum.x, accum.y, accum.z, accumAlpha);
        }
    }
}
