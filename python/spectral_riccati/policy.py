"""Continuous-time spectral feedback policy (38) and rational HJB gain chart (49)."""

import numpy as np

# Two-point Gauss-Legendre nodes on [0, 1] integrate cubic feedforward segments exactly over an actuator hold.
AVERAGING_NODES = (1 + np.array([-1, 1]) / np.sqrt(3)) / 2


class FeedbackPolicy:
    """Evaluate u(c) + K(c) (x - x(c)) in physical time t on [start, start + horizon], where c = (t - start) / horizon.

    At each Gauss node, the lattice forms the dual-chart coordinates X_i = (I + Sigma_i P_i)^{-1} and Y_i = P_i X_i of
    (35) and stores X_i alongside the control-projected numerator -R_i^{-1} (B_i^T Y_i + S_i^T X_i), as described below
    (49) with the cross-term shift of Section II-A undone. Right-dividing the interpolated numerator by X^poly(c)
    places denominator poles on the complex conjugate points of Proposition 1 so K^SRE(c) converges superexponentially.
    """

    def __init__(self, interpolation, start, horizon, initial_state, states, controls, chart):
        self.interpolation, self.start, self.horizon = interpolation, start, horizon
        self.states = np.column_stack([initial_state, states])
        self.controls, self.chart = controls, chart

    def normalized(self, t):
        return (np.asarray(t, float) - self.start) / self.horizon

    def state(self, t):
        return self.interpolation.evaluate(self.states, self.normalized(t), with_start=True)

    def control(self, t):
        return self.interpolation.evaluate(self.controls, self.normalized(t))

    def gain(self, t):
        """Evaluate the m x n rational HJB gain matrix K(c) at scalar or vector time t."""
        if self.chart.size == 0:
            raise ValueError("gains were not stored for this solve (pass gains=True)")
        n, m = self.states.shape[0], self.controls.shape[0]
        chart = self.interpolation.evaluate(self.chart, self.normalized(t)).T
        denominator = chart[..., :n * n].reshape(*np.shape(t), n, n)
        numerator = chart[..., n * n:].reshape(*np.shape(t), m, n)
        return np.linalg.solve(denominator.swapaxes(-1, -2), numerator.swapaxes(-1, -2)).swapaxes(-1, -2)

    def __call__(self, t, x, hold=0.0):
        """Evaluate u(c) + K(c) (x - x(c)) at time t and state x, averaging feedforward control over [t, t + hold].

        Averaging u(c) across a zero-order hold interval removes the half-step phase lag of point sampling at t.
        """
        planned = self.control(t + hold * AVERAGING_NODES).mean(axis=-1)
        return planned + self.gain(t) @ (np.asarray(x, float) - self.state(t))
