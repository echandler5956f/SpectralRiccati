#include "hessenberg_least_squares.hpp"

#include <algorithm>
#include <cmath>

namespace birkhoff
{
    HessenbergLeastSquares::HessenbergLeastSquares(int max_columns)
        : max_columns_(max_columns), hessenberg_(std::size_t(max_columns + 1) * max_columns, 0.0),
          rotated_rhs_(max_columns + 1), cosines_(max_columns), sines_(max_columns), solution_(max_columns)
    {
    }

    void HessenbergLeastSquares::start(double beta)
    {
        columns_ = 0;
        std::fill(rotated_rhs_.begin(), rotated_rhs_.end(), 0.0);
        rotated_rhs_[0] = beta;
    }

    double HessenbergLeastSquares::append(const double *column)
    {
        const int k = columns_++;
        for (int i = 0; i <= k; ++i) entry(i, k) = column[i];
        const double subdiagonal = column[k + 1];
        for (int i = 0; i < k; ++i)
        {
            const double upper = entry(i, k);
            const double lower = entry(i + 1, k);
            entry(i, k) = cosines_[i] * upper + sines_[i] * lower;
            entry(i + 1, k) = -sines_[i] * upper + cosines_[i] * lower;
        }
        const double diagonal = entry(k, k);
        if (subdiagonal == 0.0)
        {
            cosines_[k] = 1.0;
            sines_[k] = 0.0;
        }
        else if (std::abs(subdiagonal) > std::abs(diagonal))
        {
            const double ratio = diagonal / subdiagonal;
            sines_[k] = 1.0 / std::sqrt(1.0 + ratio * ratio);
            cosines_[k] = ratio * sines_[k];
        }
        else
        {
            const double ratio = subdiagonal / diagonal;
            cosines_[k] = 1.0 / std::sqrt(1.0 + ratio * ratio);
            sines_[k] = ratio * cosines_[k];
        }
        entry(k, k) = cosines_[k] * diagonal + sines_[k] * subdiagonal;
        rotated_rhs_[k + 1] = -sines_[k] * rotated_rhs_[k];
        rotated_rhs_[k] = cosines_[k] * rotated_rhs_[k];
        return std::abs(rotated_rhs_[k + 1]);
    }

    const std::vector<double> &HessenbergLeastSquares::solve()
    {
        for (int i = columns_ - 1; i >= 0; --i)
        {
            double sum = rotated_rhs_[i];
            for (int j = i + 1; j < columns_; ++j) sum -= entry(i, j) * solution_[j];
            solution_[i] = sum / entry(i, i);
        }
        return solution_;
    }
} // namespace birkhoff
