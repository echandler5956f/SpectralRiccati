#pragma once

#include <Eigen/Dense>

#include <cmath>
#include <random>
#include <vector>

namespace sre::test
{
    using Dense = Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;

    enum class Curvature
    {
        Definite,
        Indefinite,
        Singular
    };

    struct BandedView
    {
        double tau = 1;
        std::vector<Dense> modes;
    };

    inline BandedView makeBandedView(int n, int rho, double stiffness, Curvature curvature, unsigned seed)
    {
        std::mt19937 generator(seed);
        std::normal_distribution<double> normal;
        auto random = [&]
        {
            Dense m(n, n);
            for (int i = 0; i < m.size(); ++i) m.data()[i] = normal(generator);
            return m;
        };
        auto hamiltonian = [n](const Dense &a, const Dense &authority, const Dense &curvature_block)
        {
            Dense h(2 * n, 2 * n);
            h << a, -authority, -curvature_block, -a.transpose();
            return h;
        };
        const Dense b = random(), c = random();
        Dense q = Dense::Identity(n, n) + 0.5 * c.transpose() * c / n;
        if (curvature == Curvature::Indefinite) q(0, 0) = -q(0, 0);
        BandedView v;
        v.modes.push_back(hamiltonian(random() / std::sqrt(n), Dense::Identity(n, n) + 0.5 * b * b.transpose() / n, q));
        for (int k = 1; k < rho; ++k)
        {
            const Dense nk = random(), qk = random();
            v.modes.push_back(std::pow(0.4, k) * hamiltonian(random() / std::sqrt(n), 0.2 * (nk + nk.transpose()),
                                                             0.2 * (qk + qk.transpose())));
        }
        const double scale = stiffness / v.modes[0].norm();
        for (Dense &h : v.modes)
        {
            h *= scale;
            if (curvature == Curvature::Singular)
            {
                h.row(2 * n - 1).head(n).setZero();
                h.block(n, n - 1, n, 1).setZero();
            }
        }
        return v;
    }

    inline std::vector<double> modeBlocks(const BandedView &v)
    {
        const int n = int(v.modes[0].rows()) / 2;
        std::vector<double> out;
        for (const Dense &h : v.modes)
        {
            const Dense a = h.topLeftCorner(n, n), authority = -h.topRightCorner(n, n), q = -h.bottomLeftCorner(n, n);
            for (const Dense *block : {&a, &authority, &q}) out.insert(out.end(), block->data(), block->data() + n * n);
        }
        return out;
    }

    // Spectral decomposition of the s x s Jacobi matrix J in (41) evaluates the matrix polynomials P_k of J directly.
    inline std::vector<Dense> jacobiPolynomials(int s, int rho)
    {
        Dense j = Dense::Zero(s, s);
        for (int m = 0; m < s; ++m)
        {
            j(m, m) = 0.5;
            if (m + 1 < s) j(m, m + 1) = j(m + 1, m) = (m + 1) * 0.5 / std::sqrt(4.0 * (m + 1) * (m + 1) - 1);
        }
        const Eigen::SelfAdjointEigenSolver<Dense> eigen(j);
        std::vector<Dense> out;
        for (int k = 0; k < rho; ++k)
        {
            Eigen::VectorXd values(s);
            for (int i = 0; i < s; ++i)
            {
                const double x = 2 * eigen.eigenvalues()(i) - 1;
                double previous = 1, current = x;
                for (int d = 1; d < k; ++d)
                {
                    const double next = ((2 * d + 1) * x * current - d * previous) / (d + 1);
                    previous = current;
                    current = next;
                }
                values(i) = std::sqrt(2.0 * k + 1) * (k == 0 ? 1.0 : current);
            }
            out.push_back(eigen.eigenvectors() * values.asDiagonal() * eigen.eigenvectors().transpose());
        }
        return out;
    }

    struct ViewClosure
    {
        Dense effective, maps;
    };

    inline ViewClosure closureOf(const std::vector<double> &effective, const std::vector<double> &maps, int n)
    {
        const Eigen::Map<const Dense> a(effective.data(), n, n), authority(effective.data() + n * n, n, n),
            q(effective.data() + 2 * n * n, n, n);
        ViewClosure out{Dense(2 * n, 2 * n), Eigen::Map<const Dense>(maps.data(), 2 * n, long(maps.size()) / (2 * n))};
        out.effective << a, -authority, -q, -a.transpose();
        return out;
    }

    // This dense 2ns x 2ns LU solve forms an independent oracle for the banded convolution system (42) at zero
    // terminal curvature.
    inline ViewClosure denseClosure(const BandedView &v, int s)
    {
        const int rho = int(v.modes.size()), pair = int(v.modes[0].rows()), n = pair / 2;
        const std::vector<Dense> p = jacobiPolynomials(s, rho);
        auto hcal = [&](int m, int l)
        {
            Dense out = Dense::Zero(pair, pair);
            for (int k = 0; k < rho; ++k) out += p[k](m, l) * v.modes[k];
            return out;
        };
        auto weight = [](int k) { return 0.5 / std::sqrt(4.0 * k * k - 1); };
        Dense system = Dense::Zero(s * pair, s * pair), rhs = Dense::Zero(s * pair, pair * (1 + rho));
        for (int m = 0; m < s; ++m)
        {
            for (int l = 0; l < s; ++l)
            {
                Dense block = double(m == l) * Dense::Identity(pair, pair);
                if (l >= 1) block += v.tau * weight(l) * hcal(m, l - 1);
                if (l + 1 < s) block -= v.tau * weight(l + 1) * hcal(m, l + 1);
                if (l == 0)
                {
                    const Dense h = hcal(m, 0);
                    block.leftCols(n) -= 0.5 * v.tau * h.leftCols(n);
                    block.rightCols(n) += 0.5 * v.tau * h.rightCols(n);
                }
                system.block(m * pair, l * pair, pair, pair) = block;
            }
            rhs.block(m * pair, 0, pair, pair) = hcal(m, 0);
            for (int k = 0; k < rho; ++k)
                rhs.block(m * pair, pair * (1 + k), pair, pair) = p[k](m, 0) * Dense::Identity(pair, pair);
        }
        const Dense solution = system.partialPivLu().solve(rhs);
        return {solution.topLeftCorner(pair, pair), solution.topRightCorner(pair, pair * rho)};
    }

    // Equations (47) and (48) combine the backward Riccati update across one view with the closed-loop primal and dual
    // forcing offsets. Here sigma and omega hold tau N_breve_0 and tau Q_breve_0, while a and b hold the forcing maps.
    inline Dense closedAt(const ViewClosure &c, double tau, const Dense &p)
    {
        const int n = int(p.rows());
        const Dense f = Dense::Identity(n, n) + tau * c.effective.topLeftCorner(n, n),
                    sigma = -tau * c.effective.topRightCorner(n, n), omega = -tau * c.effective.bottomLeftCorner(n, n),
                    a = tau * c.maps.topRows(n), b = -tau * c.maps.bottomRows(n);
        const Eigen::PartialPivLU<Dense> resolvent(Dense::Identity(n, n) + sigma * p);
        const Dense phi = resolvent.solve(f);
        Dense out(2 * n, n + a.cols());
        out << omega + f.transpose() * p * phi, b + phi.transpose() * p * a, Dense::Zero(n, n), resolvent.solve(a);
        return out;
    }

    inline Dense representativeHessian(int n, unsigned seed)
    {
        std::mt19937 generator(seed);
        std::normal_distribution<double> normal;
        Dense g(n, n);
        for (int i = 0; i < g.size(); ++i) g.data()[i] = normal(generator);
        return Dense::Identity(n, n) + g * g.transpose() / n;
    }

    inline double relativeError(const Dense &x, const Dense &y) { return (x - y).norm() / y.norm(); }
} // namespace sre::test
