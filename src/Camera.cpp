#include "Camera.h"
#include <cmath>

// Local vector math (host side)
static float3 make_f3(float x, float y, float z) { return {x, y, z}; }
static float3 sub(float3 a, float3 b) { return {a.x-b.x, a.y-b.y, a.z-b.z}; }
static float3 add(float3 a, float3 b) { return {a.x+b.x, a.y+b.y, a.z+b.z}; }
static float3 mul(float3 a, float s) { return {a.x*s, a.y*s, a.z*s}; }
static float  dot3(float3 a, float3 b) { return a.x*b.x+a.y*b.y+a.z*b.z; }
static float  len(float3 a) { return sqrtf(dot3(a,a)); }
static float3 norm(float3 a) { float l=len(a); return {a.x/l, a.y/l, a.z/l}; }
static float3 cross3(float3 a, float3 b) {
    return {a.y*b.z-a.z*b.y, a.z*b.x-a.x*b.z, a.x*b.y-a.y*b.x};
}

Camera::Camera() {
    state.eye    = make_f3(0, 0, 5);
    state.lookAt = make_f3(0, 0, 0);
    state.up     = make_f3(0, 1, 0);
    state.fovY   = 45.0f;
    state.aspect = 16.0f / 9.0f;
}

void Camera::setLookAt(float3 eye, float3 lookAt, float3 up) {
    state.eye    = eye;
    state.lookAt = lookAt;
    state.up     = up;
}

void Camera::setFovY(float fovDeg) { state.fovY = fovDeg; }
void Camera::setAspect(float aspect) { state.aspect = aspect; }

void Camera::orbit(float deltaTheta, float deltaPhi) {
    float3 offset = sub(state.eye, state.lookAt);
    float r = len(offset);

    // Convert to spherical
    float theta = atan2f(offset.x, offset.z);
    float phi   = asinf(fminf(fmaxf(offset.y / r, -1.0f), 1.0f));

    theta += deltaTheta;
    phi   += deltaPhi;

    // Clamp phi to avoid gimbal lock
    float limit = 89.0f * M_PI / 180.0f;
    phi = fminf(fmaxf(phi, -limit), limit);

    // Convert back to Cartesian
    state.eye.x = state.lookAt.x + r * cosf(phi) * sinf(theta);
    state.eye.y = state.lookAt.y + r * sinf(phi);
    state.eye.z = state.lookAt.z + r * cosf(phi) * cosf(theta);
}

void Camera::zoom(float delta) {
    float3 offset = sub(state.eye, state.lookAt);
    float r = len(offset);
    r *= (1.0f - delta * 0.1f);
    r = fmaxf(r, 0.1f);
    float3 dir = norm(offset);
    state.eye = add(state.lookAt, mul(dir, r));
}

void Camera::pan(float dx, float dy) {
    float3 forward = norm(sub(state.lookAt, state.eye));
    float3 right   = norm(cross3(forward, state.up));
    float3 up      = cross3(right, forward);

    float r = len(sub(state.eye, state.lookAt));
    float scale = r * 0.002f;

    float3 offset = add(mul(right, -dx * scale), mul(up, dy * scale));
    state.eye    = add(state.eye, offset);
    state.lookAt = add(state.lookAt, offset);
}

void Camera::getUVW(float3& U, float3& V, float3& W) const {
    float3 forward = sub(state.lookAt, state.eye);
    float  flen = len(forward);

    float vfov = state.fovY * M_PI / 180.0f;
    float h = tanf(vfov * 0.5f);

    W = forward; // not normalized - length = focal distance
    float3 fwd = norm(forward);
    float3 right = norm(cross3(fwd, state.up));
    float3 up    = cross3(right, fwd);

    U = mul(right, h * state.aspect * flen);
    V = mul(up, h * flen);
}
