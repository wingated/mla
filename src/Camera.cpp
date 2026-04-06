#include "Camera.h"
#include <cmath>

Camera::Camera() {
    state.eye    = {0, 0, 5};
    state.lookAt = {0, 0, 0};
    state.up     = {0, 1, 0};
    state.fovY   = 45.0f;
    state.aspect = 16.0f / 9.0f;
}

void Camera::setLookAt(Vec3f eye, Vec3f lookAt, Vec3f up) {
    state.eye    = eye;
    state.lookAt = lookAt;
    state.up     = up;
}

void Camera::setFovY(float fovDeg) { state.fovY = fovDeg; }
void Camera::setAspect(float aspect) { state.aspect = aspect; }

void Camera::orbit(float deltaTheta, float deltaPhi) {
    Vec3f offset = state.eye - state.lookAt;
    float r = length(offset);

    float theta = atan2f(offset.x, offset.z);
    float phi   = asinf(fminf(fmaxf(offset.y / r, -1.0f), 1.0f));

    theta += deltaTheta;
    phi   += deltaPhi;

    float limit = 89.0f * (float)M_PI / 180.0f;
    phi = fminf(fmaxf(phi, -limit), limit);

    state.eye.x = state.lookAt.x + r * cosf(phi) * sinf(theta);
    state.eye.y = state.lookAt.y + r * sinf(phi);
    state.eye.z = state.lookAt.z + r * cosf(phi) * cosf(theta);
}

void Camera::zoom(float delta) {
    Vec3f offset = state.eye - state.lookAt;
    float r = length(offset);
    r *= (1.0f - delta * 0.1f);
    r = fmaxf(r, 0.1f);
    Vec3f dir = normalize(offset);
    state.eye = state.lookAt + dir * r;
}

void Camera::pan(float dx, float dy) {
    Vec3f forward = normalize(state.lookAt - state.eye);
    Vec3f right   = normalize(cross(forward, state.up));
    Vec3f up      = cross(right, forward);

    float r = length(state.eye - state.lookAt);
    float scale = r * 0.002f;

    Vec3f off = right * (-dx * scale) + up * (dy * scale);
    state.eye    = state.eye + off;
    state.lookAt = state.lookAt + off;
}

void Camera::getUVW(Vec3f& U, Vec3f& V, Vec3f& W) const {
    Vec3f forward = state.lookAt - state.eye;
    float flen = length(forward);

    float vfov = state.fovY * (float)M_PI / 180.0f;
    float h = tanf(vfov * 0.5f);

    W = forward;
    Vec3f fwd = normalize(forward);
    Vec3f right = normalize(cross(fwd, state.up));
    Vec3f up    = cross(right, fwd);

    U = right * (h * state.aspect * flen);
    V = up * (h * flen);
}
