#pragma once

#include <cuda.h>
#include <cuda_runtime.h>
#include <vector>
#include <stdexcept>
#include <cstring>

#define CUDA_CHECK(call)                                                    \
    do {                                                                    \
        cudaError_t rc = call;                                              \
        if (rc != cudaSuccess) {                                            \
            char msg[1024];                                                 \
            snprintf(msg, sizeof(msg), "CUDA error %s at %s:%d: %s",       \
                     cudaGetErrorName(rc), __FILE__, __LINE__,              \
                     cudaGetErrorString(rc));                               \
            throw std::runtime_error(msg);                                  \
        }                                                                   \
    } while (0)

// RAII wrapper for device memory
class CudaBuffer {
public:
    CudaBuffer() = default;
    ~CudaBuffer() { free(); }

    // Non-copyable
    CudaBuffer(const CudaBuffer&) = delete;
    CudaBuffer& operator=(const CudaBuffer&) = delete;

    // Movable
    CudaBuffer(CudaBuffer&& o) noexcept : d_ptr(o.d_ptr), sizeBytes(o.sizeBytes) {
        o.d_ptr = nullptr;
        o.sizeBytes = 0;
    }
    CudaBuffer& operator=(CudaBuffer&& o) noexcept {
        if (this != &o) {
            free();
            d_ptr = o.d_ptr;
            sizeBytes = o.sizeBytes;
            o.d_ptr = nullptr;
            o.sizeBytes = 0;
        }
        return *this;
    }

    void alloc(size_t size) {
        free();
        sizeBytes = size;
        CUDA_CHECK(cudaMalloc(&d_ptr, sizeBytes));
    }

    void free() {
        if (d_ptr) {
            cudaFree(d_ptr);
            d_ptr = nullptr;
            sizeBytes = 0;
        }
    }

    template <typename T>
    void allocAndUpload(const std::vector<T>& data) {
        alloc(data.size() * sizeof(T));
        CUDA_CHECK(cudaMemcpy(d_ptr, data.data(), sizeBytes, cudaMemcpyHostToDevice));
    }

    template <typename T>
    void upload(const T* data, size_t count) {
        size_t bytes = count * sizeof(T);
        if (bytes > sizeBytes) {
            alloc(bytes);
        }
        CUDA_CHECK(cudaMemcpy(d_ptr, data, bytes, cudaMemcpyHostToDevice));
    }

    template <typename T>
    void download(T* data, size_t count) const {
        CUDA_CHECK(cudaMemcpy(data, d_ptr, count * sizeof(T), cudaMemcpyDeviceToHost));
    }

    CUdeviceptr devicePtr() const { return (CUdeviceptr)d_ptr; }
    void*       rawPtr()    const { return d_ptr; }
    size_t      size()      const { return sizeBytes; }

private:
    void*  d_ptr     = nullptr;
    size_t sizeBytes = 0;
};
