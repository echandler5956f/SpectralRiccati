"""Continuous-time spectral feedback policy (38) and rational HJB gain chart (49)."""

import numpy as np

# Two-point Gauss-Legendre nodes on [0, 1] integrate cubic feedforward segments exactly over an actuator hold.
AVERAGING_NODES = (1 + np.array([-1, 1]) / np.sqrt(3)) / 2


class FeedbackPolicy:
    """Evaluate u(c) + K(c) (x - x(c)) at normalized time c = (t - start) / horizon.

    Dividing the interpolated dual-chart coordinates G^poly(c) X^poly(c)^{-1} in (49) cancels the complex
    conjugate-point poles of Proposition 1 and recovers continuous-time HJB gains superexponentially fast.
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
