#include "fast/window.hpp"

#include "host/legendre_series.hpp"

#include <cmath>
#include <cstddef>

namespace sre::legendre
{
    namespace
    {
        constexpr long double kSeriesTolerance = 1e-21L;
        constexpr int Terms = WindowDegree + 1;

        long double besselSeries(long double u)
        {
            long double term = 1.0L, sum = 1.0L;
            for (int k = 1; term > kSeriesTolerance * sum; ++k)
            {
                term *= u / (static_cast<long double>(k) * k);
                sum += term;
            }
            return sum;
        }

        constexpr long double kQuarterShapeSquared = 0.25L * kWindowShape * kWindowShape;

        long double unscaledWindow(long double x)
        {
            const long double z = 2.0L * x / WindowWidth;
            return std::fabs(z) > 1.0L ? 0.0L : besselSeries(kQuarterShapeSquared * (1.0L - z * z));
        }

        std::vector<double> buildWindowTable()
        {
            const long double normalization = besselSeries(kQuarterShapeSquared);
            std::vector<double> table(static_cast<std::size_t>(WindowPieces) * WindowWidth * Terms);
            for (int piece = 0; piece < WindowPieces; ++piece)
                for (int tap = 0; tap < WindowWidth; ++tap)
                {
                    long double chebyshev[Terms] = {};
                    for (int a = 0; a < Terms; ++a)
                    {
                        const long double angle = kPi * (a + 0.5L) / Terms;
                        const long double value =
                            unscaledWindow((piece + 0.5L + 0.5L * std::cos(angle)) / WindowPieces + WindowReach - tap) /
                            normalization;
                        for (int n = 0; n < Terms; ++n)
                            chebyshev[n] += (n == 0 ? 1.0L : 2.0L) / Terms * value * std::cos(n * angle);
                    }
                    long double t0[Terms] = {1.0L}, t1[Terms] = {0.0L, 1.0L}, monomial[Terms] = {};
                    for (int n = 0; n < Terms; ++n)
                    {
                        if (n >= 2)
                        {
                            long double t2[Terms];
                            for (int r = 0; r < Terms; ++r) t2[r] = (r > 0 ? 2.0L * t1[r - 1] : 0.0L) - t0[r];
                            for (int r = 0; r < Terms; ++r) t0[r] = t1[r], t1[r] = t2[r];
                        }
                        const long double *basis = n == 0 ? t0 : t1;
                        for (int r = 0; r < Terms; ++r) monomial[r] += chebyshev[n] * basis[r];
                    }
                    for (int r = 0; r < Terms; ++r)
                        table[(static_cast<std::size_t>(piece) * WindowWidth + tap) * Terms + r] =
                            static_cast<double>(monomial[r]);
                }
            return table;
        }
    } // namespace

    const std::vector<double> &windowTable()
    {
        static const std::vector<double> table = buildWindowTable();
        return table;
    }

    DeviceBuffer<double> deviceWindowTable()
    {
        const std::vector<double> &table = windowTable();
        DeviceBuffer<double> device(table.size());
        device.upload(table);
        return device;
    }

    double windowNormalization() { return static_cast<double>(besselSeries(kQuarterShapeSquared)); }
} // namespace sre::legendre
