#include "birkhoff_operator.hpp"

#include <algorithm>
#include <cmath>
#include <numbers>
#include <stdexcept>

namespace birkhoff
{
    namespace
    {
        constexpr int MinDegree = 3;

        double alternatingSign(int k) { return k % 2 == 0 ? 1.0 : -1.0; }
    } // namespace

    BirkhoffOperator::BirkhoffOperator(int degree)
        : degree_(degree), dct_(degree + 1), modal_(degree + 1), nodes_(degree + 1), weights_(degree + 1)
    {
        if (degree < MinDegree) throw std::invalid_argument("BirkhoffOperator needs degree >= 3");

        // Using sin(pi * (2j - N) / (2N)) instead of -cos(j * pi / N) preserves exact odd symmetry and +-1 endpoints.
        for (int j = 0; j <= degree; ++j) nodes_[j] = std::sin(std::numbers::pi * (2 * j - degree) / (2.0 * degree));

        Vector last_row_selector(degree + 1);
        setZero(last_row_selector);
        last_row_selector[degree] = 1.0;
        applyBTranspose(last_row_selector.data(), weights_.data());
    }

    void BirkhoffOperator::applyB(const double *v, double *out)
    {
        const int n = degree_;
        double *buffer = dct_.data();
        double *a = modal_.data();

        std::copy(v, v + n + 1, buffer);
        dct_.transform();
        for (int k = 0; k <= n; ++k) a[k] = alternatingSign(k) * buffer[k] / n;
        a[0] *= 0.5;
        a[n] *= 0.5;

        double tail = 0.0;
        for (int k = 2; k <= n; ++k) tail += alternatingSign(k) * a[k] / (static_cast<double>(k) * k - 1.0);
        buffer[0] = a[0] - 0.25 * a[1] - tail;
        buffer[1] = -0.5 * (a[0] - 0.5 * a[2]);
        for (int k = 2; k < n; ++k) buffer[k] = alternatingSign(k) * 0.5 * (a[k - 1] - a[k + 1]) / (2.0 * k);
        buffer[n - 1] += alternatingSign(n - 1) * 0.5 * a[n] / (2.0 * (n + 1));
        buffer[n] = alternatingSign(n) * a[n - 1] / (2.0 * n);

        dct_.transform();
        std::copy(buffer, buffer + n + 1, out);
    }

    void BirkhoffOperator::applyBTranspose(const double *y, double *out)
    {
        // The unnormalized DCT-I satisfies R^T = D R D^-1 with interior node weights doubled in D.
        // Transposing B^a = R S_2 C S_1 R absorbs those weights into (-1)^k / (2N) before the synthesis transform.
        const int n = degree_;
        double *buffer = dct_.data();
        double *z = modal_.data();

        buffer[0] = y[0];
        for (int k = 1; k < n; ++k) buffer[k] = 0.5 * y[k];
        buffer[n] = y[n];
        dct_.transform();
        for (int k = 0; k <= n; ++k) z[k] = alternatingSign(k) * buffer[k];

        const double half_inv_n = 0.5 / n;
        buffer[0] = half_inv_n * (z[0] + z[1]);
        buffer[1] = -half_inv_n * 0.25 * (z[2] - z[0]);
        for (int k = 2; k <= n; ++k)
        {
            double column =
                -alternatingSign(k) * z[0] / (static_cast<double>(k) * k - 1.0) - z[k - 1] / (2.0 * (k - 1));
            if (k < n) column += z[k + 1] / (2.0 * (k + 1));
            buffer[k] = alternatingSign(k) * half_inv_n * column;
        }
        buffer[n] += alternatingSign(n) * half_inv_n * z[n - 1] / (2.0 * (n + 1));

        dct_.transform();
        out[0] = buffer[0];
        for (int k = 1; k < n; ++k) out[k] = 2.0 * buffer[k];
        out[n] = buffer[n];
    }
} // namespace birkhoff
