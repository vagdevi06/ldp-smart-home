"""
rappor_frequency_eval.py
========================
Evaluates RAPPOR correctly as a frequency estimator,
not a per-sample classifier. RAPPOR is designed for
population-level frequency estimation, not individual
label recovery.

Metrics:
  - Mean Absolute Error on frequency estimates
  - Total Variation Distance
  - Per-category frequency accuracy

Usage:
    python experiments/rappor_frequency_eval.py
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from tqdm import tqdm

from mechanisms.rappor import RAPPOR

RESULTS  = os.path.join(os.path.dirname(__file__), "..", "results")
EPSILONS = [0.1, 0.5, 1.0, 2.0, 5.0]
SEED     = 42

ACTIVITIES = ["sleeping", "cooking", "eating", "working_at_desk",
              "watching_tv", "exercising", "bathing", "away_from_home"]

def run():
    print("=" * 60)
    print("  RAPPOR — Correct Frequency Estimation Evaluation")
    print("=" * 60)

    rng = np.random.default_rng(SEED)

    true_freqs_arr = np.array([0.30, 0.10, 0.10, 0.15,
                                0.15, 0.05, 0.05, 0.10])
    true_freqs_arr /= true_freqs_arr.sum()
    true_freqs = {a: float(true_freqs_arr[i])
                  for i, a in enumerate(ACTIVITIES)}

    rows = []
    for n_samples in [5000, 20000, 50000]:
        labels = rng.choice(ACTIVITIES, size=n_samples, p=true_freqs_arr)
        print(f"\n── N = {n_samples:,} samples ──")

        for eps in tqdm(EPSILONS, desc="  ε sweep"):
            rappor    = RAPPOR(categories=ACTIVITIES, epsilon=eps)
            reports   = rappor.privatize_batch(list(labels), seed=SEED+1)
            est_freqs = rappor.estimate_frequencies(reports)

            # TVD — overall distribution error
            tvd = 0.5 * sum(abs(true_freqs[c] - est_freqs.get(c, 0))
                            for c in ACTIVITIES)

            # MAE on frequencies
            freq_mae = float(np.mean([
                abs(true_freqs[c] - est_freqs.get(c, 0))
                for c in ACTIVITIES
            ]))

            # Per-category accuracy: is the rank order preserved?
            true_rank = sorted(ACTIVITIES,
                               key=lambda c: true_freqs[c], reverse=True)
            est_rank  = sorted(ACTIVITIES,
                               key=lambda c: est_freqs.get(c, 0), reverse=True)
            top3_match = len(set(true_rank[:3]) & set(est_rank[:3]))

            rows.append({
                "n_samples":  n_samples,
                "epsilon":    eps,
                "tvd":        round(tvd, 4),
                "freq_mae":   round(freq_mae, 4),
                "top3_match": top3_match,
            })
            print(f"  ε={eps}: TVD={tvd:.4f}  "
                  f"Freq-MAE={freq_mae:.4f}  "
                  f"Top-3 match={top3_match}/3")

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(RESULTS, "results_rappor_freq.csv"), index=False)
    print(f"\nSaved → results/results_rappor_freq.csv")

    # Plot
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    fig.suptitle(
        "RAPPOR — Population Frequency Estimation Accuracy",
        fontsize=13, fontweight="bold"
    )
    colors = {5000: "#E74C3C", 20000: "#E67E22", 50000: "#27AE60"}

    for n in [5000, 20000, 50000]:
        sub = df[df["n_samples"] == n]
        axes[0].plot(EPSILONS, sub["tvd"], "o-",
                     color=colors[n], lw=2, label=f"N={n:,}")
        axes[1].plot(EPSILONS, sub["freq_mae"], "o-",
                     color=colors[n], lw=2, label=f"N={n:,}")
        axes[2].plot(EPSILONS, sub["top3_match"], "o-",
                     color=colors[n], lw=2, label=f"N={n:,}")

    axes[0].set(xlabel="Privacy Budget (ε)",
                ylabel="Total Variation Distance",
                title="TVD vs. ε\n(lower is better)")
    axes[0].legend(); axes[0].grid(alpha=0.3)

    axes[1].set(xlabel="Privacy Budget (ε)",
                ylabel="Mean Absolute Error",
                title="Frequency MAE vs. ε\n(lower is better)")
    axes[1].legend(); axes[1].grid(alpha=0.3)

    axes[2].set(xlabel="Privacy Budget (ε)",
                ylabel="Top-3 Categories Matched",
                title="Top-3 Rank Accuracy vs. ε\n(higher is better)")
    axes[2].set_yticks([0, 1, 2, 3])
    axes[2].legend(); axes[2].grid(alpha=0.3)

    plt.tight_layout()
    path = os.path.join(RESULTS, "rappor_frequency_eval.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Plot saved → results/rappor_frequency_eval.png")

    # Final summary
    print("\n── Summary at ε = 1.0, N = 50,000 ──")
    row = df[(df["n_samples"] == 50000) & (df["epsilon"] == 1.0)].iloc[0]
    print(f"  TVD       : {row['tvd']:.4f}  (0=perfect, 1=worst)")
    print(f"  Freq MAE  : {row['freq_mae']:.4f}")
    print(f"  Top-3 match: {row['top3_match']}/3 categories correctly ranked")

if __name__ == "__main__":
    run()
