"""
improve_rappor.py
=================
Improved RAPPOR evaluation with:
1. Larger sample size (50,000 instead of 5,000)
2. Frequency-based decoding instead of argmax on noisy bits
3. Results saved to results/results_rappor_improved.csv

Usage:
    python experiments/improve_rappor.py
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm
from sklearn.metrics import f1_score

from mechanisms.rappor import RAPPOR

RESULTS  = os.path.join(os.path.dirname(__file__), "..", "results")
EPSILONS = [0.1, 0.5, 1.0, 2.0, 5.0]
SEED     = 42

ACTIVITIES = ["sleeping", "cooking", "eating", "working_at_desk",
              "watching_tv", "exercising", "bathing", "away_from_home"]

def run():
    print("=" * 60)
    print("  Improved RAPPOR Evaluation")
    print("=" * 60)

    rng = np.random.default_rng(SEED)

    # Use realistic unequal activity frequencies
    true_freqs_arr = np.array([0.30, 0.10, 0.10, 0.15,
                                0.15, 0.05, 0.05, 0.10])
    true_freqs_arr /= true_freqs_arr.sum()
    true_freqs = {a: float(true_freqs_arr[i]) for i, a in enumerate(ACTIVITIES)}

    rows = []
    for n_samples in [5000, 20000, 50000]:
        labels = rng.choice(ACTIVITIES, size=n_samples, p=true_freqs_arr)

        print(f"\n── N = {n_samples:,} samples ──")
        for eps in tqdm(EPSILONS, desc="  ε sweep"):
            rappor  = RAPPOR(categories=ACTIVITIES, epsilon=eps)
            reports = rappor.privatize_batch(list(labels), seed=SEED+1)

            # Frequency-based decoding
            est_freqs = rappor.estimate_frequencies(reports)

            # Assign each report the category with highest estimated frequency
            # weighted by the report's bit pattern
            pred = []
            for r in reports:
                scores = {cat: est_freqs[cat] * r[i]
                          for i, cat in enumerate(ACTIVITIES)}
                # Fall back to most frequent if all zeros
                if sum(scores.values()) == 0:
                    pred.append(max(est_freqs, key=est_freqs.get))
                else:
                    pred.append(max(scores, key=scores.get))

            f1  = float(f1_score(labels, pred, average="weighted", zero_division=0))
            tvd = 0.5 * sum(abs(true_freqs[c] - est_freqs.get(c, 0))
                            for c in ACTIVITIES)

            rows.append({
                "n_samples": n_samples,
                "epsilon":   eps,
                "f1_score":  round(f1, 4),
                "tvd":       round(tvd, 4),
            })
            print(f"  ε={eps}: F1={f1:.4f}  TVD={tvd:.4f}")

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(RESULTS, "results_rappor_improved.csv"), index=False)
    print(f"\nSaved → results/results_rappor_improved.csv")

    # Plot
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    fig.suptitle("RAPPOR — Improved Evaluation (Effect of Sample Size)",
                 fontsize=13, fontweight="bold")

    colors = {5000: "#E74C3C", 20000: "#E67E22", 50000: "#27AE60"}

    for n in [5000, 20000, 50000]:
        sub = df[df["n_samples"] == n]
        axes[0].plot(EPSILONS, sub["f1_score"], "o-",
                     color=colors[n], lw=2, label=f"N={n:,}")
        axes[1].plot(EPSILONS, sub["tvd"], "o-",
                     color=colors[n], lw=2, label=f"N={n:,}")

    axes[0].axhline(0.75, color="red", ls="--", lw=1.5, label="0.75 target")
    axes[0].set(xlabel="Privacy Budget (ε)", ylabel="F1-score",
                title="F1-score vs. ε")
    axes[0].legend(); axes[0].grid(alpha=0.3)

    axes[1].set(xlabel="Privacy Budget (ε)", ylabel="Total Variation Distance",
                title="TVD vs. ε")
    axes[1].legend(); axes[1].grid(alpha=0.3)

    plt.tight_layout()
    path = os.path.join(RESULTS, "rappor_improved.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Plot saved → results/rappor_improved.png")

    # Summary at epsilon=1.0
    print("\n── Summary at ε = 1.0 ──")
    for n in [5000, 20000, 50000]:
        row = df[(df["n_samples"] == n) & (df["epsilon"] == 1.0)].iloc[0]
        print(f"  N={n:,}: F1={row['f1_score']:.4f}  TVD={row['tvd']:.4f}")

if __name__ == "__main__":
    run()
