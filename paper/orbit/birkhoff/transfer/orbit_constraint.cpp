#include "orbit_constraint.hpp"

#include <algorithm>

namespace birkhoff
{
    OrbitConstraint::OrbitConstraint(BirkhoffOperator &op, OrbitDynamics dynamics, double final_time)
        : op_(op), layout_{op.get_num_nodes()}, dynamics_(dynamics), final_time_(final_time),
          work_(StateSize * op.get_num_nodes())
    {
    }

    void OrbitConstraint::linearize(const Vector &x, Linearization &lin) const
    {
        const int nn = layout_.num_nodes;
        const double half_time = 0.5 * final_time_;
        const double *w = op_.get_weights().data();
        double *blocks = lin.state_jacobian.get_dmat()->pA;
        double y[StateSize], f[StateSize], fy[BlockEntries], fu[StateSize];
        for (int k = 0; k < nn; ++k)
        {
            for (int c = 0; c < StateSize; ++c) y[c] = x[c * nn + k];
            const double u = x[layout_.controlOffset() + k];
            dynamics_.evaluate(y, u, f);
            dynamics_.jacobian(y, u, fy, fu);
            for (int c = 0; c < StateSize; ++c)
            {
                lin.dynamics[c * nn + k] = f[c];
                lin.control_jacobian[c * nn + k] = half_time * fu[c];
            }
            for (int i = 0; i < BlockEntries; ++i) blocks[BlockEntries * k + i] = half_time * fy[i];
        }
        Matrix pivot(StateSize, StateSize), inverse(StateSize, StateSize);
        for (int k = 0; k < nn; ++k)
        {
            blasfeo_dgecpsc(StateSize, StateSize, -0.5 * w[k], lin.state_jacobian.get_dmat(), 0, StateSize * k,
                            pivot.get_dmat(), 0, 0);
            blasfeo_ddiare(StateSize, 1.0, pivot.get_dmat(), 0, 0);
            invertBlock(pivot, inverse);
            blasfeo_dgecp(StateSize, StateSize, inverse.get_dmat(), 0, 0, lin.substitution_blocks.get_dmat(), 0,
                          StateSize * k);
        }
    }

    double OrbitConstraint::quadrature(int comp) const
    {
        const int nn = layout_.num_nodes;
        const double *w = op_.get_weights().data();
        double sum = 0.0;
        for (int k = 0; k < nn; ++k) sum += w[k] * work_[comp * nn + k];
        return sum;
    }

    void OrbitConstraint::evaluate(const Vector &x, const Linearization &lin, Vector &c)
    {
        const int nn = layout_.num_nodes;
        const double half_time = 0.5 * final_time_;
        for (int i = 0; i < StateSize * nn; ++i) work_[i] = half_time * lin.dynamics[i];
        for (int comp = 0; comp < StateSize; ++comp)
        {
            op_.applyB(work_.data() + comp * nn, c.data() + comp * nn);
            for (int k = 0; k < nn; ++k) c[comp * nn + k] = x[comp * nn + k] - InitialState[comp] - c[comp * nn + k];
        }
        for (int comp = 0; comp < StateSize; ++comp)
            c[layout_.boundaryOffset() + comp] =
                x[layout_.finalStateOffset() + comp] - InitialState[comp] - quadrature(comp);
    }

    void OrbitConstraint::applyJacobian(const Linearization &lin, const Vector &v, Vector &jv)
    {
        const int nn = layout_.num_nodes;
        const double *v_control = v.data() + layout_.controlOffset();
        blockMultiply(lin.state_jacobian, v.data(), work_.data(), nn);
        for (int comp = 0; comp < StateSize; ++comp)
        {
            double *g = work_.data() + comp * nn;
            const double *gu = lin.control_jacobian.data() + comp * nn;
            for (int k = 0; k < nn; ++k) g[k] += gu[k] * v_control[k];
            op_.applyB(g, jv.data() + comp * nn);
        }
        for (int i = 0; i < StateSize * nn; ++i) jv[i] = v[i] - jv[i];
        for (int comp = 0; comp < StateSize; ++comp)
            jv[layout_.boundaryOffset() + comp] = v[layout_.finalStateOffset() + comp] - quadrature(comp);
    }

    void OrbitConstraint::applyAdjointJacobian(const Linearization &lin, const Vector &l, Vector &ajl)
    {
        const int nn = layout_.num_nodes;
        double *mu = work_.data();
        multiplierWeights(l, mu);
        blockMultiplyTranspose(lin.state_jacobian, mu, ajl.data(), nn);
        for (int i = 0; i < StateSize * nn; ++i) ajl[i] = l[i] - ajl[i];
        for (int comp = 0; comp < StateSize; ++comp)
            ajl[layout_.finalStateOffset() + comp] = l[layout_.boundaryOffset() + comp];

        double *ajl_control = ajl.data() + layout_.controlOffset();
        std::fill_n(ajl_control, nn, 0.0);
        for (int comp = 0; comp < StateSize; ++comp)
        {
            const double *gu = lin.control_jacobian.data() + comp * nn;
            const double *mu_c = mu + comp * nn;
            for (int k = 0; k < nn; ++k) ajl_control[k] -= gu[k] * mu_c[k];
        }
    }

    void OrbitConstraint::applyAdjointHessian(const Vector &x, const Vector &l, const Vector &v, Vector &ahv)
    {
        const int nn = layout_.num_nodes, control = layout_.controlOffset();
        double *mu = work_.data();
        multiplierWeights(l, mu);
        const double half_time = 0.5 * final_time_;
        double y[StateSize], mu_k[StateSize], dy[StateSize], hy[StateSize];
        for (int k = 0; k < nn; ++k)
        {
            for (int c = 0; c < StateSize; ++c)
            {
                y[c] = x[c * nn + k];
                mu_k[c] = mu[c * nn + k];
                dy[c] = v[c * nn + k];
            }
            double hu = 0.0;
            dynamics_.hessianContraction(y, x[control + k], mu_k, dy, v[control + k], hy, hu);
            for (int d = 0; d < StateSize; ++d) ahv[d * nn + k] = -half_time * hy[d];
            ahv[control + k] = -half_time * hu;
        }
        for (int comp = 0; comp < StateSize; ++comp) ahv[layout_.finalStateOffset() + comp] = 0.0;
    }

    void OrbitConstraint::multiplierWeights(const Vector &l, double *mu)
    {
        const int nn = layout_.num_nodes;
        const double *w = op_.get_weights().data();
        for (int comp = 0; comp < StateSize; ++comp)
        {
            op_.applyBTranspose(l.data() + comp * nn, mu + comp * nn);
            const double boundary = l[layout_.boundaryOffset() + comp];
            for (int k = 0; k < nn; ++k) mu[comp * nn + k] += w[k] * boundary;
        }
    }
} // namespace birkhoff
