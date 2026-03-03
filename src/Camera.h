#pragma once

#include <cuda_runtime.h>

struct CameraState {
    float3 eye;
    float3 lookAt;
    float3 up;
    float  fovY;      // degrees
    float  aspect;
};

class Camera {
public:
    Camera();

    void setLookAt(float3 eye, float3 lookAt, float3 up);
    void setFovY(float fovDeg);
    void setAspect(float aspect);

    // Arcball-style orbit
    void orbit(float deltaTheta, float deltaPhi);
    void zoom(float delta);
    void pan(float dx, float dy);

    // Get camera basis vectors for ray generation
    void getUVW(float3& U, float3& V, float3& W) const;

    float3 getEye()    const { return state.eye; }
    float3 getLookAt() const { return state.lookAt; }
    float  getFovY()   const { return state.fovY; }
    float  getAspect() const { return state.aspect; }

    CameraState& getState() { return state; }

private:
    CameraState state;
};
