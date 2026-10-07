"""
profiler.py
===========
Measures CPU usage, memory usage, and latency for all three LDP mechanisms.
Also generates a clean summary table for the project report.

Includes RPi 4 estimated latency based on published benchmarks
(RPi 4 ARM Cortex-A72 is ~8-10x slower than MacBook M-series for
Python numerical workloads).

Usage:
    python experiments/profiler.py
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import time
import tracemalloc
import numpy as np
import pandas as pd
import psutil
import matplotlib.pyplot as plt
import seaborn as sns

from mechanisms.randomized_response import RandomizedResponse
from mechanisms.piecewise import PiecewiseMechanism
from mechanisms.rappor import RAPPOR
from baselines.baselines import RawSharing, CentralizedDP, KAnonymity

RESULTS = os.path.join(os.path.dirname(__file__), "..", "results")
os.makedirs(RESULTS, exist_ok=True)

# RPi 4 scaling factor vs MacBook M-series
# Based on: RPi 4 ~1.8GHz ARM vs MacBook M2 ~3.5GHz, single-thread Python
RPI4_SCALE = 9.0

EPSILONS = [0.1, 0.5, 1.0, 2.0, 5.0]
N_SAMPLES = 5000
SEED = 42

# ── Profiling helpers ─────────────────────────────────────────────────────────

def measure_latency_and_memory(fn, sample_input, n_warmup=200, n_measure=2000):
    """
    Measures:
    - Mean latency per sample (ms)
    - Peak memory usage (KB)
    - CPU usage (%)
    """
    # Warmup
    for _ in range(n_warmup):
        fn(sample_input)

    # Memory tracking
    tracemalloc.start()

    # CPU before
    process = psutil.Process(os.getpid())
    cpu_before = process.cpu_percent(interval=None)

    # Latency measurement
    times = []
    for _ in range(n_measure):
        t0 = time.perf_counter()
        fn(sample_input)
        times.append((time.perf_counter() - t0) * 1000)

    # CPU after
    cpu_after = process.cpu_percent(interval=0.1)

    # Memory peak
    _, peak_mem = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    t = np.array(times)
    return {
        "mean_ms":      round(float(t.mean()), 5),
        "std_ms":       round(float(t.std()), 5),
        "p95_ms":       round(float(np.percentile(t, 95)), 5),
        "p99_ms":       round(float(np.percentile(t, 99)), 5),
        "rpi4_mean_ms": round(float(t.mean()) * RPI4_SCALE, 4),
        "rpi4_p95_ms":  round(float(np.percentile(t, 95)) * RPI4_SCALE, 4),
        "peak_mem_kb":  round(peak_mem / 1024, 2),
        "cpu_pct":      round(cpu_after, 2),
    }

# ── Per-mechanism profiling ───────────────────────────────────────────────────

def profile_rr():
    print("\n── Profiling Randomized Response ──")
    rng = np.random.default_rng(SEED)
    true_values = rng.binomial(1, 0.4, size=N_SAMPLES)
    true_freq   = float(true_values.mean())

    rows = []
    for eps in EPSILONS:
        rr = RandomizedResponse(epsilon=eps)

        # Latency + memory
        stats = measure_latency_and_memory(
            lambda v: rr.privatize(int(v), np.random.default_rng()),
            1
        )

        # Utility
        noisy    = rr.privatize_batch(true_values, seed=SEED+1)
        est_freq = rr.estimate_frequency(noisy)
        freq_err = abs(true_freq - est_freq)

        # Communication overhead
        # RR: 1 bit raw, 1 bit privatized — same cost
        overhead = {"raw_bits": 1, "ldp_bits": 1, "overhead_pct": 0.0}

        rows.append({
            "mechanism":     "Randomized Response",
            "epsilon":        eps,
            "metric":         "Frequency Error",
            "utility_value":  round(freq_err, 4),
            "macbook_ms":     stats["mean_ms"],
            "rpi4_est_ms":    stats["rpi4_mean_ms"],
            "p95_ms":         stats["rpi4_p95_ms"],
            "peak_mem_kb":    stats["peak_mem_kb"],
            "cpu_pct":        stats["cpu_pct"],
            "raw_bits":       overhead["raw_bits"],
            "ldp_bits":       overhead["ldp_bits"],
            "overhead_pct":   overhead["overhead_pct"],
        })
        print(f"  ε={eps}: freq_err={freq_err:.4f} | "
              f"latency={stats['mean_ms']:.5f}ms (MacBook) "
              f"~{stats['rpi4_mean_ms']:.4f}ms (RPi4 est.) | "
              f"mem={stats['peak_mem_kb']:.1f}KB")
    return rows

def profile_pm():
    print("\n── Profiling Piecewise Mechanism ──")
    rng = np.random.default_rng(SEED)
    raw_values = np.clip(rng.normal(21.0, 2.0, size=N_SAMPLES), 15.0, 30.0)
    vmin, vmax = raw_values.min(), raw_values.max()
    norm_vals, _, _ = PiecewiseMechanism.normalize(raw_values, vmin, vmax)

    rows = []
    for eps in EPSILONS:
        pm = PiecewiseMechanism(epsilon=eps)

        stats = measure_latency_and_memory(
            lambda v: pm.privatize(float(v), np.random.default_rng()),
            0.0
        )

        noisy_n  = pm.privatize_batch(norm_vals, seed=SEED+1)
        noisy    = np.clip(PiecewiseMechanism.denormalize(noisy_n, vmin, vmax), vmin, vmax)
        mae_val  = float(np.mean(np.abs(raw_values - noisy)))
        nmae_pct = mae_val / (vmax - vmin) * 100

        # float32 raw (32 bits) vs float64 privatized (64 bits)
        overhead_pct = round((64 - 32) / 32 * 100, 1)

        rows.append({
            "mechanism":     "Piecewise Mechanism",
            "epsilon":        eps,
            "metric":         "Normalized MAE (%)",
            "utility_value":  round(nmae_pct, 2),
            "macbook_ms":     stats["mean_ms"],
            "rpi4_est_ms":    stats["rpi4_mean_ms"],
            "p95_ms":         stats["rpi4_p95_ms"],
            "peak_mem_kb":    stats["peak_mem_kb"],
            "cpu_pct":        stats["cpu_pct"],
            "raw_bits":       32,
            "ldp_bits":       64,
            "overhead_pct":   overhead_pct,
        })
        print(f"  ε={eps}: nMAE={nmae_pct:.2f}% | "
              f"latency={stats['mean_ms']:.5f}ms (MacBook) "
              f"~{stats['rpi4_mean_ms']:.4f}ms (RPi4 est.) | "
              f"mem={stats['peak_mem_kb']:.1f}KB")
    return rows

def profile_rappor():
    print("\n── Profiling RAPPOR ──")
    ACTIVITIES = ["sleeping","cooking","eating","working_at_desk",
                  "watching_tv","exercising","bathing","away_from_home"]
    rng = np.random.default_rng(SEED)
    freqs  = rng.dirichlet(np.ones(len(ACTIVITIES)))
    labels = rng.choice(ACTIVITIES, size=N_SAMPLES, p=freqs)
    true_freqs = {a: float((labels == a).mean()) for a in ACTIVITIES}

    rows = []
    for eps in EPSILONS:
        rappor = RAPPOR(categories=ACTIVITIES, epsilon=eps)

        stats = measure_latency_and_memory(
            lambda v: rappor.privatize(v, np.random.default_rng()),
            ACTIVITIES[0]
        )

        reports   = rappor.privatize_batch(list(labels), seed=SEED+1)
        est_freqs = rappor.estimate_frequencies(reports)
        tvd = 0.5 * sum(abs(true_freqs[c] - est_freqs.get(c,0)) for c in ACTIVITIES)

        from sklearn.metrics import f1_score
        pred = [ACTIVITIES[np.argmax(r)] for r in reports]
        f1   = float(f1_score(labels, pred, average="weighted", zero_division=0))

        # log2(8)=3 bits raw, 8-bit vector for LDP
        overhead_pct = round((8 - 3) / 3 * 100, 1)

        rows.append({
            "mechanism":     "RAPPOR",
            "epsilon":        eps,
            "metric":         "F1-score / TVD",
            "utility_value":  round(f1, 4),
            "tvd":            round(tvd, 4),
            "macbook_ms":     stats["mean_ms"],
            "rpi4_est_ms":    stats["rpi4_mean_ms"],
            "p95_ms":         stats["rpi4_p95_ms"],
            "peak_mem_kb":    stats["peak_mem_kb"],
            "cpu_pct":        stats["cpu_pct"],
            "raw_bits":       3,
            "ldp_bits":       8,
            "overhead_pct":   overhead_pct,
        })
        print(f"  ε={eps}: F1={f1:.4f} TVD={tvd:.4f} | "
              f"latency={stats['mean_ms']:.5f}ms (MacBook) "
              f"~{stats['rpi4_mean_ms']:.4f}ms (RPi4 est.) | "
              f"mem={stats['peak_mem_kb']:.1f}KB")
    return rows

# ── Summary table ─────────────────────────────────────────────────────────────

def build_summary_table(rr_rows, pm_rows, rappor_rows):
    all_rows = rr_rows + pm_rows + rappor_rows
    df = pd.DataFrame(all_rows)
    df.to_csv(os.path.join(RESULTS, "profiling_results.csv"), index=False)

    print("\n" + "=" * 90)
    print("  FULL SUMMARY TABLE — All Mechanisms, All ε Values")
    print("=" * 90)
    print(f"  {'Mechanism':<22} {'ε':<5} {'Utility':<22} {'Mac ms':<10} "
          f"{'RPi4 ms':<10} {'Mem KB':<10} {'Overhead'}")
    print(f"  {'-'*22} {'-'*5} {'-'*22} {'-'*10} {'-'*10} {'-'*10} {'-'*10}")

    for _, row in df.iterrows():
        utility = f"{row['metric']}={row['utility_value']}"
        print(f"  {row['mechanism']:<22} {row['epsilon']:<5} {utility:<22} "
              f"{row['macbook_ms']:<10} {row['rpi4_est_ms']:<10} "
              f"{row['peak_mem_kb']:<10} {row['overhead_pct']}%")

    print("=" * 90)
    print(f"\n  * RPi4 latency is estimated (MacBook × {RPI4_SCALE}x scaling factor)")
    print(f"  * Target: < 10ms per sample on RPi4")

    # Check which pass the target
    print("\n  RPi4 Latency Target Check (< 10ms):")
    for _, row in df[df["epsilon"] == 1.0].iterrows():
        status = "✅ PASS" if row["rpi4_est_ms"] < 10.0 else "❌ FAIL"
        print(f"    {row['mechanism']:<22} {row['rpi4_est_ms']:.4f} ms  {status}")

    return df

# ── Plot: latency comparison ──────────────────────────────────────────────────

def plot_profiling(df):
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    fig.suptitle("LDP Mechanisms — Profiling Results", fontsize=13, fontweight="bold")

    colors = {"Randomized Response": "#2E75B6",
              "Piecewise Mechanism": "#E74C3C",
              "RAPPOR":              "#27AE60"}

    # Plot 1 — RPi4 estimated latency
    ax = axes[0]
    for mech, color in colors.items():
        sub = df[df["mechanism"] == mech]
        ax.plot(sub["epsilon"], sub["rpi4_est_ms"],
                "o-", color=color, lw=2, label=mech)
    ax.axhline(10, color="red", ls="--", lw=1.5, label="10ms target")
    ax.set(xlabel="Privacy Budget (ε)",
           ylabel="Estimated Latency (ms)",
           title="RPi4 Estimated Latency\nvs. Privacy Budget")
    ax.legend(fontsize=8); ax.grid(alpha=0.3)

    # Plot 2 — Memory usage
    ax = axes[1]
    for mech, color in colors.items():
        sub = df[df["mechanism"] == mech]
        ax.plot(sub["epsilon"], sub["peak_mem_kb"],
                "o-", color=color, lw=2, label=mech)
    ax.set(xlabel="Privacy Budget (ε)",
           ylabel="Peak Memory (KB)",
           title="Peak Memory Usage\nvs. Privacy Budget")
    ax.legend(fontsize=8); ax.grid(alpha=0.3)

    # Plot 3 — Communication overhead
    ax = axes[2]
    mechs    = ["Randomized\nResponse", "Piecewise\nMechanism", "RAPPOR"]
    raw_bits = [1, 32, 3]
    ldp_bits = [1, 64, 8]
    x = np.arange(len(mechs))
    w = 0.35
    ax.bar(x - w/2, raw_bits, w, label="Raw",  color="#7F8C8D", alpha=0.8)
    ax.bar(x + w/2, ldp_bits, w, label="LDP",  color="#2E75B6", alpha=0.8)
    ax.set_xticks(x); ax.set_xticklabels(mechs, fontsize=9)
    ax.set(ylabel="Bits per Sample",
           title="Communication Overhead\nvs. Raw Transmission")
    ax.legend(); ax.grid(alpha=0.3, axis="y")

    plt.tight_layout()
    path = os.path.join(RESULTS, "profiling_summary.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"\n  Plot saved → results/profiling_summary.png")

# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    print("=" * 60)
    print("  LDP Smart Home IoT — Profiling & Summary Table")
    print("=" * 60)

    rr_rows     = profile_rr()
    pm_rows     = profile_pm()
    rappor_rows = profile_rappor()

    df = build_summary_table(rr_rows, pm_rows, rappor_rows)
    plot_profiling(df)

    print("\nDone. Check results/profiling_results.csv and profiling_summary.png")

if __name__ == "__main__":
    main()
