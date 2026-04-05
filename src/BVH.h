#pragma once

#include "vecmath.h"
#include <vector>
#include <algorithm>
#include <limits>
#include <cmath>

// Axis-aligned bounding box
struct AABB {
    float3 lo = { 1e30f,  1e30f,  1e30f};
    float3 hi = {-1e30f, -1e30f, -1e30f};

    void expand(float3 p) {
        lo = fmin3(lo, p);
        hi = fmax3(hi, p);
    }
    void expand(const AABB& other) {
        lo = fmin3(lo, other.lo);
        hi = fmax3(hi, other.hi);
    }
    float3 center() const {
        return (lo + hi) * 0.5f;
    }
    float surfaceArea() const {
        float3 d = hi - lo;
        return 2.0f * (d.x*d.y + d.y*d.z + d.z*d.x);
    }
};

// Ray-AABB intersection (slab method)
inline bool intersectAABB(float3 rayOrigin, float3 invDir, const AABB& box,
                          float tMin, float tMax) {
    float tx1 = (box.lo.x - rayOrigin.x) * invDir.x;
    float tx2 = (box.hi.x - rayOrigin.x) * invDir.x;
    tMin = std::max(tMin, std::min(tx1, tx2));
    tMax = std::min(tMax, std::max(tx1, tx2));

    float ty1 = (box.lo.y - rayOrigin.y) * invDir.y;
    float ty2 = (box.hi.y - rayOrigin.y) * invDir.y;
    tMin = std::max(tMin, std::min(ty1, ty2));
    tMax = std::min(tMax, std::max(ty1, ty2));

    float tz1 = (box.lo.z - rayOrigin.z) * invDir.z;
    float tz2 = (box.hi.z - rayOrigin.z) * invDir.z;
    tMin = std::max(tMin, std::min(tz1, tz2));
    tMax = std::min(tMax, std::max(tz1, tz2));

    return tMax >= tMin && tMax > 0.0f;
}

// Triangle stored with precomputed data for fast intersection
struct BVHTriangle {
    float3 v0, v1, v2;     // vertices
    float3 n0, n1, n2;     // per-vertex normals
    int meshIndex;          // which mesh this triangle belongs to
    int triIndex;           // triangle index within mesh
};

// Result of a triangle intersection
struct HitRecord {
    float t = 1e30f;
    float u, v;             // barycentric coordinates
    int meshIndex = -1;
    int triIndex = -1;
    bool hit = false;
};

// BVH node (binary tree, stored flat in array)
struct BVHNode {
    AABB bounds;
    int left = -1;          // index of left child (-1 = leaf)
    int right = -1;         // index of right child
    int triStart = -1;      // first triangle index (leaf only)
    int triCount = 0;       // number of triangles (leaf only)
    bool isLeaf() const { return triCount > 0; }
};

// Simple BVH with median-split construction
class BVH {
public:
    void build(std::vector<BVHTriangle>& triangles) {
        tris = &triangles;
        nodes.clear();
        nodes.reserve(triangles.size() * 2);

        if (triangles.empty()) return;

        // Build recursively
        buildRecursive(0, (int)triangles.size(), 0);
    }

    // Trace a ray against the BVH, returning the closest hit
    HitRecord trace(float3 rayOrigin, float3 rayDir, float tMin, float tMax) const {
        if (nodes.empty()) return {};
        float3 invDir = {1.0f / rayDir.x, 1.0f / rayDir.y, 1.0f / rayDir.z};
        HitRecord closest;
        closest.t = tMax;
        traceNode(0, rayOrigin, rayDir, invDir, tMin, closest);
        return closest;
    }

private:
    std::vector<BVHTriangle>* tris = nullptr;
    std::vector<BVHNode> nodes;

    int buildRecursive(int start, int end, int depth) {
        int nodeIdx = (int)nodes.size();
        nodes.push_back({});
        BVHNode& node = nodes[nodeIdx];

        // Compute bounds
        for (int i = start; i < end; i++) {
            node.bounds.expand((*tris)[i].v0);
            node.bounds.expand((*tris)[i].v1);
            node.bounds.expand((*tris)[i].v2);
        }

        int count = end - start;
        if (count <= 4 || depth > 28) {
            // Leaf node
            node.triStart = start;
            node.triCount = count;
            return nodeIdx;
        }

        // Find split axis (largest extent)
        float3 extent = node.bounds.hi - node.bounds.lo;
        int axis = 0;
        if (extent.y > extent.x) axis = 1;
        if (extent.z > (axis == 0 ? extent.x : extent.y)) axis = 2;

        // Sort by centroid along split axis
        int mid = (start + end) / 2;
        std::nth_element(
            tris->begin() + start,
            tris->begin() + mid,
            tris->begin() + end,
            [axis](const BVHTriangle& a, const BVHTriangle& b) {
                float3 ca = (a.v0 + a.v1 + a.v2) * (1.0f/3.0f);
                float3 cb = (b.v0 + b.v1 + b.v2) * (1.0f/3.0f);
                return (axis == 0 ? ca.x : axis == 1 ? ca.y : ca.z) <
                       (axis == 0 ? cb.x : axis == 1 ? cb.y : cb.z);
            }
        );

        // Rebuild node reference since vector may have reallocated
        int leftIdx = buildRecursive(start, mid, depth + 1);
        int rightIdx = buildRecursive(mid, end, depth + 1);

        nodes[nodeIdx].left = leftIdx;
        nodes[nodeIdx].right = rightIdx;
        return nodeIdx;
    }

    // Möller–Trumbore ray-triangle intersection
    static bool intersectTriangle(float3 orig, float3 dir,
                                  float3 v0, float3 v1, float3 v2,
                                  float& t, float& u, float& v) {
        float3 e1 = v1 - v0;
        float3 e2 = v2 - v0;
        float3 pvec = cross(dir, e2);
        float det = dot(e1, pvec);

        if (fabsf(det) < 1e-8f) return false;

        float invDet = 1.0f / det;
        float3 tvec = orig - v0;
        u = dot(tvec, pvec) * invDet;
        if (u < 0.0f || u > 1.0f) return false;

        float3 qvec = cross(tvec, e1);
        v = dot(dir, qvec) * invDet;
        if (v < 0.0f || u + v > 1.0f) return false;

        t = dot(e2, qvec) * invDet;
        return t > 0.0f;
    }

    void traceNode(int nodeIdx, float3 orig, float3 dir, float3 invDir,
                   float tMin, HitRecord& closest) const {
        const BVHNode& node = nodes[nodeIdx];

        if (!intersectAABB(orig, invDir, node.bounds, tMin, closest.t))
            return;

        if (node.isLeaf()) {
            for (int i = node.triStart; i < node.triStart + node.triCount; i++) {
                const BVHTriangle& tri = (*tris)[i];
                float t, u, v;
                if (intersectTriangle(orig, dir, tri.v0, tri.v1, tri.v2, t, u, v)) {
                    if (t >= tMin && t < closest.t) {
                        closest.t = t;
                        closest.u = u;
                        closest.v = v;
                        closest.meshIndex = tri.meshIndex;
                        closest.triIndex = tri.triIndex;
                        closest.hit = true;
                    }
                }
            }
            return;
        }

        traceNode(node.left, orig, dir, invDir, tMin, closest);
        traceNode(node.right, orig, dir, invDir, tMin, closest);
    }
};
