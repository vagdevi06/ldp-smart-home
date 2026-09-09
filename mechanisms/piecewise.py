"""
Piecewise Mechanism (PM)
========================
LDP mechanism for continuous-valued sensor data.
Input must be normalized to [-1, 1] before use.

Achieves lower expected squared error than the Laplace
and Duchi mechanisms for continuous data.

Suitable for: temperature, humidity, energy consumption.

Reference:
    Wang et al. (2019). Collecting and Analyzing Multidimensional
    Data with Local Differential Privacy. ICDE 2019.
"""

import numpy as np


class PiecewiseMechanism:

    def __init__(self, epsilon):
        if epsilon <= 0:
            raise ValueError("epsilon must be > 0")
        self.epsilon = epsilon
        exp_h = np.exp(epsilon / 2)
        self.C = (exp_h + 1) / (exp_h - 1)
        self.p_center = exp_h / (exp_h + 1)

    def privatize(self, value, rng=None):
        """Privatize a single value in [-1, 1]."""
        if not (-1.0 <= value <= 1.0):
            raise ValueError(f"Value {value:.4f} not in [-1, 1]. Normalize first.")
        rng = rng or np.random.default_rng()
        return self._sample(value, rng)

    def privatize_batch(self, values, seed=None):
        """Privatize an array of values in [-1, 1]."""
        values = np.asarray(values, dtype=float)
        if values.min() < -1.0 or values.max() > 1.0:
            raise ValueError("All values must be in [-1, 1]. Normalize first.")
        rng = np.random.default_rng(seed)
        return np.array([self._sample(v, rng) for v in values])

    def _sample(self, v, rng):
        C = self.C
        l_v = (C + 1) / 2 * v - (C - 1) / 2
        r_v = (C + 1) / 2 * v + (C - 1) / 2

        if rng.random() < self.p_center:
            return float(rng.uniform(l_v, r_v))

        lo = -(C + 1) / 2
        hi =  (C + 1) / 2
        left_len  = l_v - lo
        right_len = hi  - r_v
        total     = left_len + right_len
        u = rng.uniform(0, total)
        if u < left_len:
            return float(lo + u)
        else:
            return float(r_v + (u - left_len))

    @staticmethod
    def normalize(values, vmin=None, vmax=None):
        """Scale values to [-1, 1]. Returns (normalized, vmin, vmax)."""
        values = np.asarray(values, dtype=float)
        vmin = vmin if vmin is not None else values.min()
        vmax = vmax if vmax is not None else values.max()
        if vmax == vmin:
            return np.zeros_like(values), vmin, vmax
        return 2 * (values - vmin) / (vmax - vmin) - 1, vmin, vmax

    @staticmethod
    def denormalize(values, vmin, vmax):
        """Invert normalization back to original scale."""
        return (np.asarray(values) + 1) / 2 * (vmax - vmin) + vmin

    def __repr__(self):
        return f"PiecewiseMechanism(epsilon={self.epsilon}, C={self.C:.3f})"
