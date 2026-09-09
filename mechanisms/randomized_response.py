"""
Randomized Response (RR)
========================
LDP mechanism for binary-valued sensor data.

Satisfies epsilon-LDP by construction:
    P(output = true_bit) = e^eps / (e^eps + 1)
    P(output = flipped)  = 1     / (e^eps + 1)

Suitable for: motion sensors, door contacts, occupancy flags.

Reference:
    Warner (1965). Randomized Response: A Survey Technique
    for Eliminating Evasive Answer Bias. JASA.
"""

import numpy as np


class RandomizedResponse:

    def __init__(self, epsilon):
        if epsilon <= 0:
            raise ValueError("epsilon must be > 0")
        self.epsilon = epsilon
        self.p_keep = np.exp(epsilon) / (np.exp(epsilon) + 1)
        self.p_flip = 1.0 - self.p_keep

    def privatize(self, value, rng=None):
        """Privatize a single binary value (0 or 1)."""
        if value not in (0, 1):
            raise ValueError("Value must be 0 or 1")
        rng = rng or np.random.default_rng()
        return value if rng.random() < self.p_keep else 1 - value

    def privatize_batch(self, values, seed=None):
        """Privatize an array of binary values."""
        values = np.asarray(values, dtype=int)
        rng = np.random.default_rng(seed)
        flip = rng.random(len(values)) > self.p_keep
        return np.where(flip, 1 - values, values).astype(int)

    def estimate_frequency(self, noisy):
        """
        Unbiased frequency estimator.
        Recovers the true P(value=1) from noisy reports.
        Formula: p_hat = (mean - p_flip) / (p_keep - p_flip)
        """
        mean = float(np.mean(noisy))
        p_hat = (mean - self.p_flip) / (self.p_keep - self.p_flip)
        return float(np.clip(p_hat, 0.0, 1.0))

    def __repr__(self):
        return (f"RandomizedResponse(epsilon={self.epsilon}, "
                f"p_keep={self.p_keep:.3f}, p_flip={self.p_flip:.3f})")
