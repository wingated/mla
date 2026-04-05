#include "Camera.h"
#include <cmath>

Camera::Camera() {
    state.eye    = {0, 0, 5};
    state.lookAt = {0, 0, 0};
    state.up     = {0, 1, 0};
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
    float3 offset = state.eye - state.lookAt;
    float r = length(offset);

    float theta = atan2f(offset.x, offset.z);
    float phi   = asinf(std::clamp(offset.y / r, -1.0f, 1.0f));

    theta += deltaTheta;
    phi   += deltaPhi;

    float limit = 89.0f * (float)M_PI / 180.0f;
    phi = std::clamp(phi, -limit, limit);

    state.eye.x = state.lookAt.x + r * cosf(phi) * sinf(theta);
    state.eye.y = state.lookAt.y + r * sinf(phi);
    state.eye.z = state.lookAt.z + r * cosf(phi) * cosf(theta);
}

void Camera::zoom(float delta) {
    float3 offset = state.eye - state.lookAt;
    float r = length(offset);
    r *= (1.0f - delta * 0.1f);
    r = std::max(r, 0.1f);
    float3 dir = normalize(offset);
    state.eye = state.lookAt + dir * r;
}

void Camera::pan(float dx, float dy) {
    float3 forward = normalize(state.lookAt - state.eye);
    float3 right   = normalize(cross(forward, state.up));
    float3 up      = cross(right, forward);

    float r = length(state.eye - state.lookAt);
    float scale = r * 0.002f;

    float3 panOffset = right * (-dx * scale) + up * (dy * scale);
    state.eye    = state.eye + panOffset;
    state.lookAt = state.lookAt + panOffset;
}

void Camera::getUVW(float3& U, float3& V, float3& W) const {
    float3 forward = state.lookAt - state.eye;
    float  flen = length(forward);

    float vfov = state.fovY * (float)M_PI / 180.0f;
    float h = tanf(vfov * 0.5f);

    W = forward;
    float3 fwd = normalize(forward);
    float3 right = normalize(cross(fwd, state.up));
    float3 up    = cross(right, fwd);

    U = right * (h * state.aspect * flen);
    V = up * (h * flen);
}
