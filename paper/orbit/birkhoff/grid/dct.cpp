#include "dct.hpp"

#include <fftw3.h>

#include <stdexcept>

namespace birkhoff
{
    DctI::DctI(int num_points)
        : buffer_(num_points),
          plan_(fftw_plan_r2r_1d(num_points, buffer_.data(), buffer_.data(), FFTW_REDFT00, FFTW_ESTIMATE))
    {
        if (plan_ == nullptr) throw std::runtime_error("oneMKL could not plan a DCT-I");
    }

    DctI::~DctI() { fftw_destroy_plan(plan_); }

    void DctI::transform() { fftw_execute(plan_); }
} // namespace birkhoff
