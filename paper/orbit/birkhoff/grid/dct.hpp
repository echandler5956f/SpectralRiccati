#pragma once

#include "../linalg/blasfeo_storage.hpp"

struct fftw_plan_s;

namespace birkhoff
{
    class DctI
    {
    public:
        explicit DctI(int num_points);
        ~DctI();
        DctI(const DctI &) = delete;
        DctI &operator=(const DctI &) = delete;

        int size() const { return buffer_.size(); }
        double *data() { return buffer_.data(); }
        void transform();

    private:
        Vector buffer_;
        fftw_plan_s *plan_;
    };
} // namespace birkhoff
