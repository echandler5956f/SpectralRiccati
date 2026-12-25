#pragma once

#include <cstddef>
#include <vector>

namespace birkhoff
{
    class HessenbergLeastSquares
    {
    public:
        explicit HessenbergLeastSquares(int max_columns);

        void start(double beta);
        double append(const double *column);
        const std::vector<double> &solve();

    private:
        double &entry(int i, int j) { return hessenberg_[std::size_t(j) * (max_columns_ + 1) + i]; }

        int max_columns_;
        int columns_ = 0;
        std::vector<double> hessenberg_, rotated_rhs_, cosines_, sines_, solution_;
    };
} // namespace birkhoff
