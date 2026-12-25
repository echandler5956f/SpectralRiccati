#include "projected_residuals.hpp"

#include <algorithm>
#include <cmath>

namespace birkhoff
{
    namespace
    {
        constexpr double kOrthogonalityTolerance = 0.5;
        constexpr double kMaxOrthogonalityCorrection = 1.0;

        double distanceFromIdentity(const Matrix &a)
        {
            double max_column = 0.0;
            for (int j = 0; j < a.cols(); ++j)
            {
                double column = 0.0;
                for (int i = 0; i < a.rows(); ++i)
                    column += std::abs(BLASFEO_DMATEL(a.get_dmat(), i, j) - (i == j ? 1.0 : 0.0));
                max_column = std::max(max_column, column);
            }
            return max_column;
        }

        void invert(const Matrix &a, Matrix &lu, Matrix &out)
        {
            const int size = a.rows();
            std::vector<int> pivots(size);
            blasfeo_dgetrf_rp(size, size, a.get_dmat(), 0, 0, lu.get_dmat(), 0, 0, pivots.data());
            blasfeo_dgese(size, size, 0.0, out.get_dmat(), 0, 0);
            blasfeo_ddiare(size, 1.0, out.get_dmat(), 0, 0);
            blasfeo_drowpe(size, pivots.data(), out.get_dmat());
            blasfeo_dtrsm_llnu(size, size, 1.0, lu.get_dmat(), 0, 0, out.get_dmat(), 0, 0, out.get_dmat(), 0, 0);
            blasfeo_dtrsm_lunn(size, size, 1.0, lu.get_dmat(), 0, 0, out.get_dmat(), 0, 0, out.get_dmat(), 0, 0);
        }
    } // namespace

    bool ProjectedResiduals::lostOrthogonality(const ScaledSpaces &spaces) const
    {
        const int size = int(residuals.size());
        Matrix t(size, size);
        for (int i = 0; i < size; ++i)
            for (int j = 0; j < size; ++j)
                BLASFEO_DMATEL(t.get_dmat(), i, j) =
                    spaces.dotPrimal(projections[i], residuals[j]) / (projection_norms[i] * projection_norms[j]);
        if (distanceFromIdentity(t) < kOrthogonalityTolerance) return false;
        Matrix lu(size, size), inverse(size, size);
        invert(t, lu, inverse);
        return distanceFromIdentity(inverse) > kMaxOrthogonalityCorrection;
    }
} // namespace birkhoff
