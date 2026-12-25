#pragma once

#include "sre/runtime/device_buffer.hpp"
#include "transform_kernels.cuh"

#include <stdexcept>
#include <string>
#include <vector>

namespace birkhoff
{
    // Batched length-2N real-to-complex cuFFTs of the even periodic extension apply the 4-component Birkhoff
    // operator B^a and its transpose on the GPU.
    class DeviceOperator
    {
    public:
        DeviceOperator(int degree, const double *weights)
            : degree_(degree), weights_(weights), inv_square_less_one_(degree + 2), inv_twice_(degree + 2),
              extension_(std::size_t(StateSize) * 2 * degree), spectrum_(std::size_t(StateSize) * (degree + 1)),
              tail_(StateSize * ReductionBlocks)
        {
            std::vector<double> table(degree + 2, 0.0);
            for (long k = 2; k <= degree + 1; ++k) table[k] = 1.0 / (double(k) * k - 1.0);
            inv_square_less_one_.upload(table);
            for (long k = 1; k <= degree + 1; ++k) table[k] = 1.0 / (2.0 * k);
            inv_twice_.upload(table);
            int length = 2 * degree;
            check(cufftPlanMany(&plan_, 1, &length, nullptr, 1, length, nullptr, 1, degree + 1, CUFFT_D2Z, StateSize));
        }
        ~DeviceOperator() { cufftDestroy(plan_); }
        DeviceOperator(const DeviceOperator &) = delete;
        DeviceOperator &operator=(const DeviceOperator &) = delete;

        void apply(const double *v, double *out, const double *minuend, const double *scale)
        {
            const long n = degree_, nn = n + 1;
            extendKernel<<<gridFor(StateSize * 2 * n), BlockThreads>>>(v, extension_.data(), n, false);
            transform();
            tailPartials<<<dim3(ReductionBlocks, StateSize), BlockThreads>>>(spectrum_.data(), n, reciprocals(),
                                                                             tail_.data());
            integrationCoefficients<<<dim3(gridFor(nn), StateSize), BlockThreads>>>(
                spectrum_.data(), tail_.data(), reciprocals(), extension_.data(), n);
            transform();
            extractB<<<gridFor(StateSize * nn), BlockThreads>>>(spectrum_.data(), minuend, scale, out, n);
        }

        void applyTranspose(const double *y, double *out, const double *boundary)
        {
            const long n = degree_, nn = n + 1;
            extendKernel<<<gridFor(StateSize * 2 * n), BlockThreads>>>(y, extension_.data(), n, true);
            transform();
            integrationCoefficientsTranspose<<<dim3(gridFor(nn), StateSize), BlockThreads>>>(
                spectrum_.data(), reciprocals(), extension_.data(), n);
            transform();
            extractBTranspose<<<gridFor(StateSize * nn), BlockThreads>>>(spectrum_.data(), weights_, boundary, out, n);
        }

    private:
        static void check(cufftResult status)
        {
            if (status != CUFFT_SUCCESS) throw std::runtime_error("cuFFT error " + std::to_string(status));
        }
        Reciprocals reciprocals() const { return {inv_square_less_one_.data(), inv_twice_.data(), 1.0 / degree_}; }
        void transform() { check(cufftExecD2Z(plan_, extension_.data(), spectrum_.data())); }

        int degree_;
        const double *weights_;
        sre::DeviceBuffer<double> inv_square_less_one_, inv_twice_;
        sre::DeviceBuffer<double> extension_;
        sre::DeviceBuffer<cufftDoubleComplex> spectrum_;
        sre::DeviceBuffer<double> tail_;
        cufftHandle plan_ = 0;
    };
} // namespace birkhoff
