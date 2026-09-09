"""
Evaluation Metrics
==================
Measures performance across four dimensions:

1. Utility  — how much data quality is lost after privatization
2. Privacy  — verifies the epsilon guarantee holds empirically
3. Latency  — how fast the mechanism runs per sample
4. Overhead — extra communication cost vs raw transmission
"""

import time
import numpy as np
from sklearn.metrics import f1_score


# ── 1. Utility ────────────────────────────────────────────────────────────────

def mae(true, noisy):
    """Mean Absolute Error between true and privatized values."""
    return float(np.mean(np.abs(np.asarray(true) - np.asarray(noisy))))

def normalized_mae(true, noisy, vmin, vmax):
    """
    MAE as a fraction of the sensor range.
    0.15 means 15% degradation — our target is to stay below this.
    """
    return mae(true, noisy) / (vmax - vmin)

def frequency_error(true_freq, est_freq):
    """Absolute error between true and estimated binary frequency."""
    return abs(true_freq - est_freq)

def total_variation_distance(true_freqs, est_freqs):
    """
    TVD between true and estimated category distributions.
    Measures how wrong the frequency estimates are overall.
    TVD = 0 means perfect, TVD = 1 means completely wrong.
    """
    cats = list(true_freqs.keys())
    return 0.5 * sum(abs(true_freqs[c] - est_freqs.get(c, 0)) for c in cats)

def weighted_f1(true_labels, pred_labels):
    """F1-score for activity classification. Target: >= 0.75 at epsilon=1.0"""
    return float(f1_score(true_labels, pred_labels,
                          average="weighted", zero_division=0))


# ── 2. Privacy ────────────────────────────────────────────────────────────────

def empirical_epsilon(mechanism_fn, x, x_neighbor, n_trials=10000, seed=42):
    """
    Empirically estimates the true privacy loss of a mechanism.
    Compares outputs on two neighboring inputs x and x_neighbor.
    If empirical epsilon <= claimed epsilon, the guarantee holds.
    """
    rng = np.random.default_rng(seed)
    out_x  = [mechanism_fn(x)          for _ in range(n_trials)]
    out_xp = [mechanism_fn(x_neighbor) for _ in range(n_trials)]

    all_out = list(set(out_x + out_xp))
    max_ratio = 0.0
    for o in all_out:
        p1 = (out_x.count(o)  + 1) / (n_trials + 2)
        p2 = (out_xp.count(o) + 1) / (n_trials + 2)
        max_ratio = max(max_ratio, abs(np.log(p1 / p2)))

    return {"empirical_epsilon": round(max_ratio, 4)}


# ── 3. Latency ────────────────────────────────────────────────────────────────

def benchmark_latency(fn, sample_input, n_warmup=500, n_measure=5000):
    """
    Measures how long the mechanism takes per sample in milliseconds.
    Target: under 10ms per sample on a Raspberry Pi 4.
    """
    for _ in range(n_warmup):
        fn(sample_input)

    times = []
    for _ in range(n_measure):
        t0 = time.perf_counter()
        fn(sample_input)
        times.append((time.perf_counter() - t0) * 1000)

    t = np.array(times)
    return {
        "mean_ms": round(float(t.mean()), 4),
        "std_ms":  round(float(t.std()),  4),
        "p95_ms":  round(float(np.percentile(t, 95)), 4),
        "p99_ms":  round(float(np.percentile(t, 99)), 4),
    }


# ── 4. Communication Overhead ─────────────────────────────────────────────────

def comm_overhead(raw_bits, ldp_bits):
    """
    Compares how many bits are needed to transmit LDP output
    versus raw sensor data.
    """
    return {
        "raw_bits":    raw_bits,
        "ldp_bits":    ldp_bits,
        "extra_bits":  ldp_bits - raw_bits,
        "overhead_pct": round((ldp_bits - raw_bits) / raw_bits * 100, 2),
    }
