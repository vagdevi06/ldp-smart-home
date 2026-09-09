"""
RAPPOR
======
LDP mechanism for categorical data frequency estimation.

Two-phase randomization:
    1. PRR (Permanent): stable per-user noise on one-hot encoding
    2. IRR (Instantaneous): per-report noise for snapshot privacy

Suitable for: activity labels, device usage modes, room states.

Reference:
    Erlingsson et al. (2014). RAPPOR: Randomized Aggregatable
    Privacy-Preserving Ordinal Response. ACM CCS 2014.
"""

import numpy as np


class RAPPOR:

    def __init__(self, categories, epsilon):
        if epsilon <= 0:
            raise ValueError("epsilon must be > 0")
        self.categories = list(categories)
        self.k = len(categories)
        self.epsilon = epsilon
        self.cat_idx = {c: i for i, c in enumerate(categories)}

        exp_h = np.exp(epsilon / 2)
        self.f = 2 / (exp_h + 1)       # PRR flip probability
        self.q = exp_h / (exp_h + 1)   # IRR: P(report 1 | PRR bit = 1)
        self.p = 1 - self.q            # IRR: P(report 1 | PRR bit = 0)

    def privatize(self, category, rng=None):
        """Full RAPPOR pipeline for a single category report."""
        if category not in self.cat_idx:
            raise ValueError(f"Unknown category: {category}")
        rng = rng or np.random.default_rng()

        # Step 1: one-hot encode
        one_hot = np.zeros(self.k, dtype=int)
        one_hot[self.cat_idx[category]] = 1

        # Step 2: PRR — stable noise layer
        prr = np.where(
            one_hot == 1,
            (rng.random(self.k) < (1 - self.f / 2)).astype(int),
            (rng.random(self.k) < self.f / 2).astype(int),
        )

        # Step 3: IRR — per-report noise layer
        irr = np.where(
            prr == 1,
            (rng.random(self.k) < self.q).astype(int),
            (rng.random(self.k) < self.p).astype(int),
        )
        return irr

    def privatize_batch(self, categories, seed=None):
        """Apply RAPPOR to a list of categories. Returns (n, k) matrix."""
        rng = np.random.default_rng(seed)
        return np.array([self.privatize(c, rng) for c in categories])

    def estimate_frequencies(self, reports):
        """
        Unbiased frequency estimator from aggregated noisy reports.
        Applies RAPPOR correction then normalizes to valid probabilities.
        """
        mean_bits = reports.mean(axis=0)
        f_hat = (mean_bits - self.p) / (self.q - self.p)
        f_hat = np.clip(f_hat, 0, None)
        total = f_hat.sum()
        if total > 0:
            f_hat /= total
        return {cat: float(f_hat[i]) for i, cat in enumerate(self.categories)}

    def __repr__(self):
        return (f"RAPPOR(k={self.k}, epsilon={self.epsilon}, "
                f"f={self.f:.3f}, q={self.q:.3f}, p={self.p:.3f})")
