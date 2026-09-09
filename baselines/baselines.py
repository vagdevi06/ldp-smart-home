"""
Baseline Privacy Mechanisms
============================
Three baselines compared against our LDP mechanisms:

1. RawSharing    — No privacy at all. Establishes the utility ceiling.
2. CentralizedDP — Laplace noise added at the server (not on-device).
                   Requires trusting the cloud — weaker than LDP.
3. KAnonymity    — Groups similar values together (generalization).
                   No formal mathematical privacy guarantee.
"""

import numpy as np


class RawSharing:
    """No privacy. Data sent exactly as collected."""
    name = "Raw"

    def privatize_batch(self, values, **kwargs):
        return np.asarray(values, dtype=float)

    def __repr__(self):
        return "RawSharing()"


class CentralizedDP:
    """
    Laplace mechanism applied at the server after receiving raw data.
    This is weaker than LDP because the server sees true values first.

    Parameters
    ----------
    epsilon    : privacy budget
    sensitivity: how much one record can change the output (default 1.0)
    """
    name = "CentralizedDP"

    def __init__(self, epsilon, sensitivity=1.0):
        if epsilon <= 0:
            raise ValueError("epsilon must be > 0")
        self.epsilon = epsilon
        self.sensitivity = sensitivity
        self.scale = sensitivity / epsilon

    def privatize_batch(self, values, seed=None):
        rng = np.random.default_rng(seed)
        return np.asarray(values, dtype=float) + rng.laplace(0, self.scale, len(values))

    def __repr__(self):
        return f"CentralizedDP(epsilon={self.epsilon}, scale={self.scale:.4f})"


class KAnonymity:
    """
    k-Anonymity via equal-width binning.
    Each value is replaced by its bin midpoint so at least
    k records share the same generalized value.

    WARNING: No formal differential privacy guarantee.

    Parameters
    ----------
    k         : anonymity parameter (min group size)
    vmin, vmax: domain bounds
    """
    name = "kAnonymity"

    def __init__(self, k, vmin=0.0, vmax=1.0):
        if k < 2:
            raise ValueError("k must be >= 2")
        self.k = k
        self.vmin = vmin
        self.vmax = vmax

    def privatize_batch(self, values, n_bins=None):
        values = np.asarray(values, dtype=float)
        n_bins = n_bins or max(1, len(values) // self.k)
        edges = np.linspace(self.vmin, self.vmax, n_bins + 1)
        idx = np.clip(np.digitize(values, edges, right=True), 1, n_bins)
        midpoints = (edges[:-1] + edges[1:]) / 2
        return midpoints[idx - 1]

    def __repr__(self):
        return f"KAnonymity(k={self.k}, [{self.vmin}, {self.vmax}])"
