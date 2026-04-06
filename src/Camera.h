#pragma once

#include "MathTypes.h"

struct CameraState {
    Vec3f eye;
    Vec3f lookAt;
    Vec3f up;
    float fovY;      // degrees
    float aspect;
};

class Camera {
public:
    Camera();

    void setLookAt(Vec3f eye, Vec3f lookAt, Vec3f up);
    void setFovY(float fovDeg);
    void setAspect(float aspect);

    // Arcball-style orbit
    void orbit(float deltaTheta, float deltaPhi);
    void zoom(float delta);
    void pan(float dx, float dy);

    // Get camera basis vectors for ray generation
    void getUVW(Vec3f& U, Vec3f& V, Vec3f& W) const;

    Vec3f getEye()    const { return state.eye; }
    Vec3f getLookAt() const { return state.lookAt; }
    float getFovY()   const { return state.fovY; }
    float getAspect() const { return state.aspect; }

    CameraState& getState() { return state; }

private:
    CameraState state;
};
