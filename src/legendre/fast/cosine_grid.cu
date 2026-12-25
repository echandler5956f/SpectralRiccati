#include "fast/cosine_grid.hpp"

#include "fast/field_chunk.hpp"
#include "fast/window.hpp"
#include "sre/runtime/cuda_check.hpp"

#include <algorithm>
#include <cstddef>
#include <stdexcept>

namespace sre::legendre
{
    namespace
    {
        constexpr int ThreadsPerBlock = 256;
        constexpr double kPi = 3.14159265358979323846;
        constexpr double kInverseRoot2 = 0.70710678118654752440;
        // Batching cuFFT across chunk fields cuts launch overhead up to M = 2^21, above which single-field plans keep
        // cuFFT's 16-byte-per-point work area independent of batch width.
        constexpr long kBatchedPlanPoints = 1L << 21;

        void checkCufft(cufftResult status, const char *what)
        {
            if (status != CUFFT_SUCCESS) throw std::runtime_error(what);
        }

        __global__ void inverseWindow(int modes, long half_size, double normalization, double *inverse_window)
        {
            const int n = blockIdx.x * blockDim.x + threadIdx.x;
            if (n >= modes) return;
            const double shape = static_cast<double>(kWindowShape);
            const double half = 0.25 * WindowWidth * kPi * n / half_size;
            const double root = sqrt(shape * shape - half * half);
            inverse_window[n] = root * normalization / (WindowWidth * sinh(root));
        }

        struct Phases
        {
            double2 direct;
            double2 reflected;
        };

        __device__ Phases phasesAt(long k, long half_size)
        {
            double sine, cosine;
            sincospi(0.25 * k / half_size, &sine, &cosine);
            // Two complex squarings form exp(i pi k / M) from exp(i pi k / (4M)) without a second sincospi call.
            const double2 square = {fma(cosine, cosine, -sine * sine), 2.0 * cosine * sine};
            const double2 g = {fma(square.x, square.x, -square.y * square.y), 2.0 * square.x * square.y};
            const double2 turned = {fma(cosine, g.x, -sine * g.y), fma(cosine, g.y, sine * g.x)};
            return {{cosine - turned.y, sine + turned.x}, {cosine + turned.y, sine - turned.x}};
        }

        __device__ double modeScale(long n, int modes, const double *inverse_window)
        {
            return n < modes ? (n == 0 ? 1.0 : 0.5) * inverse_window[n] : 0.0;
        }

        __global__ void foldSpectrum(int modes, long half_size, int fields, const double *inverse_window, double2 *grid)
        {
            const long k = blockIdx.x * static_cast<long>(blockDim.x) + threadIdx.x, mirror = half_size - k;
            if (k > mirror) return;
            const Phases phases = phasesAt(k, half_size);
            const double own = modeScale(k, modes, inverse_window),
                         other = kInverseRoot2 * modeScale(mirror, modes, inverse_window);
            const double2 a = {own * phases.direct.x, own * phases.direct.y},
                          b = {other * (phases.reflected.x + phases.reflected.y),
                               other * (phases.reflected.y - phases.reflected.x)},
                          c = {other * (phases.direct.x + phases.direct.y),
                               other * (phases.direct.x - phases.direct.y)},
                          d = {own * phases.reflected.x, -own * phases.reflected.y};
            for (int f = 0; f < fields; ++f)
            {
                double2 *field = grid + static_cast<std::size_t>(f) * half_size;
                const double x = k < modes ? field[k].x : 0.0, y = mirror < modes ? field[mirror].x : 0.0;
                field[k] = {fma(a.x, x, b.x * y), fma(a.y, x, b.y * y)};
                if (mirror < half_size && mirror != k) field[mirror] = {fma(c.x, y, d.x * x), fma(c.y, y, d.y * x)};
            }
        }

        __global__ void unfoldSpectrum(int modes, long half_size, int fields, const double *inverse_window,
                                       double2 *grid)
        {
            const long n = blockIdx.x * static_cast<long>(blockDim.x) + threadIdx.x, mirror = half_size - n;
            if (n > mirror) return;
            const Phases phases = phasesAt(n, half_size);
            const double own = modeScale(n, modes, inverse_window),
                         other = kInverseRoot2 * modeScale(mirror, modes, inverse_window);
            const double2 a = {own * phases.direct.x, own * phases.direct.y},
                          b = {own * phases.reflected.x, -own * phases.reflected.y},
                          c = {other * (phases.direct.x + phases.direct.y),
                               other * (phases.direct.x - phases.direct.y)},
                          d = {other * (phases.reflected.x + phases.reflected.y),
                               other * (phases.reflected.y - phases.reflected.x)};
            for (int f = 0; f < fields; ++f)
            {
                double2 *field = grid + static_cast<std::size_t>(f) * half_size;
                const double2 first = field[n], second = mirror < half_size ? field[mirror] : double2{0.0, 0.0};
                if (n < modes) field[n].x = fma(a.x, first.x, a.y * first.y) + fma(b.x, second.x, b.y * second.y);
                if (mirror < modes && mirror != n)
                    field[mirror].x = fma(c.x, second.x, c.y * second.y) + fma(d.x, first.x, d.y * first.y);
            }
        }
    } // namespace

    long cosineGridHalfSize(int modes)
    {
        for (long size = modes;; ++size)
        {
            long rest = size;
            for (int prime : {2, 3, 5})
                while (rest % prime == 0) rest /= prime;
            if (rest == 1) return size;
        }
    }

    CosineGrid::CosineGrid(int modes, long half_size) : modes_(modes), half_size_(half_size), inverse_window_(modes)
    {
        std::size_t work_bytes = 0;
        const auto addPlan = [&](int batch)
        {
            cufftHandle handle;
            checkCufft(cufftCreate(&handle), "CosineGrid: cufftCreate");
            checkCufft(cufftSetAutoAllocation(handle, 0), "CosineGrid: cufftSetAutoAllocation");
            std::size_t bytes = 0;
            long long length = half_size;
            checkCufft(cufftMakePlanMany64(handle, 1, &length, nullptr, 1, length, nullptr, 1, length, CUFFT_Z2Z, batch,
                                           &bytes),
                       "CosineGrid: cufftMakePlanMany64");
            plans_.push_back({batch, handle});
            work_bytes = std::max(work_bytes, bytes);
        };
        if (half_size <= kBatchedPlanPoints)
            for (int batch : {ChunkFields, ChunkFields / 2}) addPlan(batch);
        addPlan(1);
        work_area_size_ = (work_bytes + sizeof(double2) - 1) / sizeof(double2);
        inverseWindow<<<(modes + ThreadsPerBlock - 1) / ThreadsPerBlock, ThreadsPerBlock>>>(
            modes, half_size, windowNormalization(), inverse_window_.data());
        SRE_CUDA(cudaGetLastError());
        SRE_CUDA(cudaDeviceSynchronize());
    }

    CosineGrid::~CosineGrid()
    {
        for (const Plan &plan : plans_) cufftDestroy(plan.handle);
    }

    std::size_t CosineGrid::get_device_bytes() const { return sizeof(double) * inverse_window_.size(); }

    void CosineGrid::transform(double2 *grid, int fields, int direction, double2 *work_area, cudaStream_t stream) const
    {
        const std::lock_guard lock(plans_lock_);
        int done = 0;
        for (const Plan &plan : plans_)
        {
            checkCufft(cufftSetStream(plan.handle, stream), "CosineGrid: cufftSetStream");
            if (work_area_size_ > 0)
                checkCufft(cufftSetWorkArea(plan.handle, work_area), "CosineGrid: cufftSetWorkArea");
            for (; fields - done >= plan.batch; done += plan.batch)
            {
                double2 *batch = grid + static_cast<std::size_t>(done) * half_size_;
                checkCufft(cufftExecZ2Z(plan.handle, batch, batch, direction), "CosineGrid: cufftExecZ2Z");
            }
        }
    }

    void CosineGrid::toGrid(double2 *grid, int fields, double2 *work_area, cudaStream_t stream) const
    {
        const unsigned blocks = static_cast<unsigned>((half_size_ / 2 + ThreadsPerBlock) / ThreadsPerBlock);
        foldSpectrum<<<blocks, ThreadsPerBlock, 0, stream>>>(modes_, half_size_, fields, inverse_window_.data(), grid);
        transform(grid, fields, CUFFT_INVERSE, work_area, stream);
        SRE_CUDA(cudaGetLastError());
    }

    void CosineGrid::fromGrid(double2 *grid, int fields, double2 *work_area, cudaStream_t stream) const
    {
        transform(grid, fields, CUFFT_FORWARD, work_area, stream);
        const unsigned blocks = static_cast<unsigned>((half_size_ / 2 + ThreadsPerBlock) / ThreadsPerBlock);
        unfoldSpectrum<<<blocks, ThreadsPerBlock, 0, stream>>>(modes_, half_size_, fields, inverse_window_.data(),
                                                               grid);
        SRE_CUDA(cudaGetLastError());
    }
} // namespace sre::legendre
