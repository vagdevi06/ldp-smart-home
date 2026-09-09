"""
Unit Tests for LDP Mechanisms
==============================
Run with: python -m pytest tests/ -v
"""

import numpy as np
import pytest
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from mechanisms.randomized_response import RandomizedResponse
from mechanisms.piecewise import PiecewiseMechanism
from mechanisms.rappor import RAPPOR


# ── Randomized Response ───────────────────────────────────────────────────────

class TestRandomizedResponse:

    def test_output_is_binary(self):
        rr = RandomizedResponse(epsilon=1.0)
        out = rr.privatize_batch(np.ones(100, dtype=int), seed=0)
        assert set(out).issubset({0, 1})

    def test_flip_prob_decreases_with_epsilon(self):
        p1 = RandomizedResponse(epsilon=0.1).p_flip
        p2 = RandomizedResponse(epsilon=1.0).p_flip
        p3 = RandomizedResponse(epsilon=5.0).p_flip
        assert p1 > p2 > p3

    def test_frequency_estimator_unbiased(self):
        data = np.random.default_rng(0).binomial(1, 0.7, size=50000)
        rr   = RandomizedResponse(epsilon=1.0)
        noisy = rr.privatize_batch(data, seed=99)
        est   = rr.estimate_frequency(noisy)
        assert abs(est - 0.7) < 0.02

    def test_invalid_epsilon(self):
        with pytest.raises(ValueError):
            RandomizedResponse(epsilon=-1.0)

    def test_invalid_input(self):
        rr = RandomizedResponse(epsilon=1.0)
        with pytest.raises(ValueError):
            rr.privatize(5)


# ── Piecewise Mechanism ───────────────────────────────────────────────────────

class TestPiecewiseMechanism:

    def test_normalize_denormalize_roundtrip(self):
        vals = np.array([15.0, 20.0, 25.0, 30.0])
        norm, vmin, vmax = PiecewiseMechanism.normalize(vals)
        recovered = PiecewiseMechanism.denormalize(norm, vmin, vmax)
        np.testing.assert_allclose(vals, recovered, atol=1e-10)

    def test_mean_preservation(self):
        vals = np.random.default_rng(0).normal(21.0, 2.0, size=10000)
        norm, vmin, vmax = PiecewiseMechanism.normalize(vals)
        pm = PiecewiseMechanism(epsilon=2.0)
        noisy_n = pm.privatize_batch(norm, seed=0)
        noisy   = PiecewiseMechanism.denormalize(noisy_n, vmin, vmax)
        assert abs(noisy.mean() - vals.mean()) < 0.5

    def test_out_of_range_raises(self):
        pm = PiecewiseMechanism(epsilon=1.0)
        with pytest.raises(ValueError):
            pm.privatize(1.5)

    def test_invalid_epsilon(self):
        with pytest.raises(ValueError):
            PiecewiseMechanism(epsilon=0)


# ── RAPPOR ────────────────────────────────────────────────────────────────────

class TestRAPPOR:

    CATS = ["sleeping", "cooking", "eating", "working", "watching_tv"]

    def test_output_shape(self):
        rappor  = RAPPOR(categories=self.CATS, epsilon=1.0)
        reports = rappor.privatize_batch(self.CATS * 10, seed=0)
        assert reports.shape == (50, len(self.CATS))

    def test_output_is_binary(self):
        rappor  = RAPPOR(categories=self.CATS, epsilon=1.0)
        reports = rappor.privatize_batch(self.CATS * 10, seed=0)
        assert set(reports.flatten()).issubset({0, 1})

    def test_frequencies_sum_to_one(self):
        rappor = RAPPOR(categories=self.CATS, epsilon=1.0)
        data   = ["sleeping"] * 600 + ["cooking"] * 400
        reports = rappor.privatize_batch(data, seed=42)
        est     = rappor.estimate_frequencies(reports)
        assert abs(sum(est.values()) - 1.0) < 1e-6

    def test_dominant_category_recovered(self):
        rappor  = RAPPOR(categories=self.CATS, epsilon=3.0)
        data    = ["sleeping"] * 9000 + ["cooking"] * 1000
        reports = rappor.privatize_batch(data, seed=42)
        est     = rappor.estimate_frequencies(reports)
        assert max(est, key=est.get) == "sleeping"

    def test_unknown_category_raises(self):
        rappor = RAPPOR(categories=self.CATS, epsilon=1.0)
        with pytest.raises(ValueError):
            rappor.privatize("flying")
