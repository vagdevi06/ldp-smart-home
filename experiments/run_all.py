"""
run_all.py
==========
Main experiment pipeline for the LDP Smart Home IoT framework.

Runs all three LDP mechanisms across epsilon values 0.1 to 5.0,
compares against baselines, saves results to CSV, and generates plots.

Usage:
    python experiments/run_all.py
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
from tqdm import tqdm

from data.casas_simulator import CASASSimulator, ACTIVITIES
from data.preprocessor import Preprocessor
from mechanisms.randomized_response import RandomizedResponse
from mechanisms.piecewise import PiecewiseMechanism
from mechanisms.rappor import RAPPOR
from baselines.baselines import RawSharing, CentralizedDP, KAnonymity
from evaluation.metrics import (
    mae, normalized_mae, frequency_error,
    total_variation_distance, weighted_f1,
    benchmark_latency
)

# ── Configuration ─────────────────────────────────────────────────────────────

EPSILONS = [0.1, 0.5, 1.0, 2.0, 5.0]
N_DAYS   = 30
SEED     = 42
RESULTS  = os.path.join(os.path.dirname(__file__), "..", "results")
os.makedirs(RESULTS, exist_ok=True)

sns.set_theme(style="whitegrid", font_scale=1.1)
COLORS = {
    "RR":           "#2E75B6",
    "PM":           "#E74C3C",
    "RAPPOR":       "#27AE60",
    "Raw":          "#7F8C8D",
    "CentralizedDP":"#E67E22",
    "kAnonymity":   "#8E44AD",
}

# ── Load Data ─────────────────────────────────────────────────────────────────

def load_data():
    sim  = CASASSimulator(n_days=N_DAYS, seed=SEED)
    data = sim.generate()
    prep = Preprocessor()
    return data, prep

# ── Experiment 1: Randomized Response ─────────────────────────────────────────

def run_rr(data, prep):
    print("\n── Experiment 1: Randomized Response (Binary Sensors) ──")
    binary_df = data["binary"]
    motion    = prep.extract_binary(binary_df, "motion_bedroom")
    true_freq = float(motion.mean())

    rows = []
    for eps in tqdm(EPSILONS, desc="  epsilon sweep"):
        rr    = RandomizedResponse(epsilon=eps)
        noisy = rr.privatize_batch(motion, seed=SEED + 1)
        est   = rr.estimate_frequency(noisy)
        ferr  = frequency_error(true_freq, est)
        lat   = benchmark_latency(
            lambda v: rr.privatize(int(v), np.random.default_rng()),
            1, n_warmup=200, n_measure=2000
        )
        rows.append({
            "mechanism":   "RR",
            "epsilon":      eps,
            "true_freq":    round(true_freq, 4),
            "est_freq":     round(est, 4),
            "freq_error":   round(ferr, 4),
            "flip_prob":    round(rr.p_flip, 4),
            "latency_ms":   lat["mean_ms"],
            "latency_p95":  lat["p95_ms"],
        })

    # Baselines
    cdp   = CentralizedDP(epsilon=1.0, sensitivity=1.0)
    cdp_v = np.clip(cdp.privatize_batch(motion.astype(float), seed=SEED), 0, 1)
    rows.append({"mechanism": "Raw",          "epsilon": None,
                 "freq_error": 0.0,           "true_freq": round(true_freq, 4)})
    rows.append({"mechanism": "CentralizedDP","epsilon": 1.0,
                 "freq_error": round(frequency_error(true_freq, float(cdp_v.mean())), 4),
                 "true_freq":  round(true_freq, 4)})

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(RESULTS, "results_rr.csv"), index=False)
    print(f"  Saved results_rr.csv")
    return df

# ── Experiment 2: Piecewise Mechanism ─────────────────────────────────────────

def run_pm(data, prep):
    print("\n── Experiment 2: Piecewise Mechanism (Continuous Sensors) ──")
    cont_df    = data["continuous"]
    raw_values = prep.extract_continuous(cont_df, "temp_living")
    vmin, vmax = raw_values.min(), raw_values.max()
    norm_vals, _, _ = PiecewiseMechanism.normalize(raw_values, vmin, vmax)

    rows = []
    for eps in tqdm(EPSILONS, desc="  epsilon sweep"):
        pm      = PiecewiseMechanism(epsilon=eps)
        noisy_n = pm.privatize_batch(norm_vals, seed=SEED + 1)
        noisy   = np.clip(PiecewiseMechanism.denormalize(noisy_n, vmin, vmax), vmin, vmax)

        mae_val  = mae(raw_values, noisy)
        nmae_val = normalized_mae(raw_values, noisy, vmin, vmax)
        lat = benchmark_latency(
            lambda v: pm.privatize(float(v), np.random.default_rng()),
            0.0, n_warmup=200, n_measure=2000
        )
        rows.append({
            "mechanism":     "PM",
            "epsilon":        eps,
            "mae":            round(mae_val, 4),
            "normalized_mae": round(nmae_val, 4),
            "nmae_pct":       round(nmae_val * 100, 2),
            "latency_ms":     lat["mean_ms"],
            "latency_p95":    lat["p95_ms"],
        })

    # Baselines
    cdp   = CentralizedDP(epsilon=1.0, sensitivity=float(vmax - vmin))
    cdp_v = np.clip(cdp.privatize_batch(raw_values, seed=SEED), vmin, vmax)
    kan5  = KAnonymity(k=5,  vmin=vmin, vmax=vmax)
    kan10 = KAnonymity(k=10, vmin=vmin, vmax=vmax)

    rows.append({"mechanism": "Raw",          "epsilon": None,
                 "mae": 0.0, "normalized_mae": 0.0, "nmae_pct": 0.0})
    rows.append({"mechanism": "CentralizedDP","epsilon": 1.0,
                 "mae": round(mae(raw_values, cdp_v), 4),
                 "normalized_mae": round(normalized_mae(raw_values, cdp_v, vmin, vmax), 4),
                 "nmae_pct": round(normalized_mae(raw_values, cdp_v, vmin, vmax) * 100, 2)})
    rows.append({"mechanism": "kAnonymity-5", "epsilon": None,
                 "mae": round(mae(raw_values, kan5.privatize_batch(raw_values)), 4),
                 "nmae_pct": round(normalized_mae(raw_values, kan5.privatize_batch(raw_values), vmin, vmax) * 100, 2)})
    rows.append({"mechanism": "kAnonymity-10","epsilon": None,
                 "mae": round(mae(raw_values, kan10.privatize_batch(raw_values)), 4),
                 "nmae_pct": round(normalized_mae(raw_values, kan10.privatize_batch(raw_values), vmin, vmax) * 100, 2)})

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(RESULTS, "results_pm.csv"), index=False)
    print(f"  Saved results_pm.csv")
    return df

# ── Experiment 3: RAPPOR ──────────────────────────────────────────────────────

def run_rappor(data, prep):
    print("\n── Experiment 3: RAPPOR (Activity Categories) ──")
    events     = data["events"]
    labels     = prep.extract_activities(events)
    true_freqs = {c: float((labels == c).mean()) for c in ACTIVITIES}

    rows = []
    for eps in tqdm(EPSILONS, desc="  epsilon sweep"):
        rappor    = RAPPOR(categories=ACTIVITIES, epsilon=eps)
        reports   = rappor.privatize_batch(list(labels), seed=SEED + 1)
        est_freqs = rappor.estimate_frequencies(reports)
        tvd       = total_variation_distance(true_freqs, est_freqs)
        pred      = [ACTIVITIES[np.argmax(r)] for r in reports]
        f1        = weighted_f1(list(labels), pred)
        lat = benchmark_latency(
            lambda v: rappor.privatize(v, np.random.default_rng()),
            ACTIVITIES[0], n_warmup=100, n_measure=1000
        )
        rows.append({
            "mechanism":  "RAPPOR",
            "epsilon":     eps,
            "tvd":         round(tvd, 4),
            "f1_score":    round(f1, 4),
            "latency_ms":  lat["mean_ms"],
            "latency_p95": lat["p95_ms"],
        })

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(RESULTS, "results_rappor.csv"), index=False)
    print(f"  Saved results_rappor.csv")
    return df

# ── Plots ─────────────────────────────────────────────────────────────────────

def plot_results(rr_df, pm_df, rappor_df):
    fig = plt.figure(figsize=(16, 10))
    fig.suptitle(
        "LDP Smart Home Framework — Privacy-Utility-Latency Evaluation",
        fontsize=14, fontweight="bold"
    )
    gs = gridspec.GridSpec(2, 3, figure=fig, hspace=0.42, wspace=0.35)

    # Plot 1 — RR Frequency Error
    ax = fig.add_subplot(gs[0, 0])
    ldp = rr_df[rr_df["mechanism"] == "RR"]
    ax.plot(EPSILONS, ldp["freq_error"], "o-",
            color=COLORS["RR"], lw=2, label="RR (LDP)")
    ax.axhline(0, color=COLORS["Raw"], ls="--", lw=1.5, label="Raw")
    cdp_row = rr_df[rr_df["mechanism"] == "CentralizedDP"]
    if not cdp_row.empty:
        ax.axhline(cdp_row["freq_error"].iloc[0],
                   color=COLORS["CentralizedDP"], ls="-.", lw=1.5, label="Centralized DP")
    ax.set(xlabel="Privacy Budget (ε)", ylabel="Frequency Estimation Error",
           title="Randomized Response\n(Binary Sensors)")
    ax.legend(fontsize=8); ax.grid(alpha=0.3)

    # Plot 2 — PM Normalized MAE
    ax = fig.add_subplot(gs[0, 1])
    ldp = pm_df[pm_df["mechanism"] == "PM"]
    ax.plot(EPSILONS, ldp["nmae_pct"], "o-",
            color=COLORS["PM"], lw=2, label="PM (LDP)")
    ax.axhline(15, color="red", ls="--", lw=1.5, alpha=0.7, label="15% target")
    for mech, col in [("CentralizedDP", COLORS["CentralizedDP"]),
                      ("kAnonymity-5",  COLORS["kAnonymity"])]:
        row = pm_df[pm_df["mechanism"] == mech]
        if not row.empty:
            ax.axhline(row["nmae_pct"].iloc[0], color=col,
                       ls="-.", lw=1.5, label=mech)
    ax.set(xlabel="Privacy Budget (ε)", ylabel="Normalized MAE (%)",
           title="Piecewise Mechanism\n(Temperature Sensor)")
    ax.legend(fontsize=7); ax.grid(alpha=0.3)

    # Plot 3 — RAPPOR TVD + F1
    ax = fig.add_subplot(gs[0, 2])
    ldp = rappor_df[rappor_df["mechanism"] == "RAPPOR"]
    ax.plot(EPSILONS, ldp["tvd"], "o-",
            color=COLORS["RAPPOR"], lw=2, label="TVD")
    ax2 = ax.twinx()
    ax2.plot(EPSILONS, ldp["f1_score"], "s--",
             color="#117A65", lw=2, label="F1-score")
    ax2.axhline(0.75, color="#117A65", ls=":", lw=1.2, alpha=0.6)
    ax2.set_ylabel("F1-score", color="#117A65")
    ax.set(xlabel="Privacy Budget (ε)", ylabel="Total Variation Distance",
           title="RAPPOR\n(Activity Categories)")
    lines1, labs1 = ax.get_legend_handles_labels()
    lines2, labs2 = ax2.get_legend_handles_labels()
    ax.legend(lines1 + lines2, labs1 + labs2, fontsize=8)
    ax.grid(alpha=0.3)

    # Plot 4 — Latency
    ax = fig.add_subplot(gs[1, :2])
    for df, name, col in [
        (rr_df[rr_df["mechanism"] == "RR"],           "RR",     COLORS["RR"]),
        (pm_df[pm_df["mechanism"] == "PM"],           "PM",     COLORS["PM"]),
        (rappor_df[rappor_df["mechanism"] == "RAPPOR"],"RAPPOR", COLORS["RAPPOR"]),
    ]:
        if "latency_ms" in df.columns:
            ax.plot(EPSILONS[:len(df)], df["latency_ms"],
                    "o-", color=col, lw=2, label=name)
    ax.axhline(10, color="red", ls="--", lw=1.5, label="10ms RPi 4 target")
    ax.set(xlabel="Privacy Budget (ε)", ylabel="Mean Latency (ms)",
           title="Per-Sample Latency vs. Privacy Budget")
    ax.legend(); ax.grid(alpha=0.3)

    # Plot 5 — Communication Overhead
    ax = fig.add_subplot(gs[1, 2])
    labels_bar = ["RR\n(binary)", "PM\n(float)", "RAPPOR\n(k=8)"]
    raw_b = [1, 32, 3]
    ldp_b = [1, 64, 8]
    x = np.arange(len(labels_bar))
    w = 0.35
    ax.bar(x - w/2, raw_b, w, label="Raw",  color=COLORS["Raw"])
    ax.bar(x + w/2, ldp_b, w, label="LDP",  color=COLORS["RR"])
    ax.set_xticks(x); ax.set_xticklabels(labels_bar, fontsize=9)
    ax.set(ylabel="Bits per Sample", title="Communication Overhead\nvs. Raw Transmission")
    ax.legend(); ax.grid(alpha=0.3, axis="y")

    path = os.path.join(RESULTS, "evaluation_summary.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"\n  Plot saved → results/evaluation_summary.png")

# ── Summary ───────────────────────────────────────────────────────────────────

def print_summary(rr_df, pm_df, rappor_df):
    print("\n" + "=" * 60)
    print("  RESULTS SUMMARY  —  epsilon = 1.0")
    print("=" * 60)

    rr = rr_df[(rr_df["mechanism"] == "RR") & (rr_df["epsilon"] == 1.0)]
    if not rr.empty:
        print(f"  Randomized Response")
        print(f"    Frequency Error : {rr['freq_error'].iloc[0]:.4f}")
        print(f"    Latency         : {rr['latency_ms'].iloc[0]:.4f} ms")

    pm = pm_df[(pm_df["mechanism"] == "PM") & (pm_df["epsilon"] == 1.0)]
    if not pm.empty:
        print(f"  Piecewise Mechanism")
        print(f"    Normalized MAE  : {pm['nmae_pct'].iloc[0]:.2f}%")
        print(f"    Latency         : {pm['latency_ms'].iloc[0]:.4f} ms")

    rp = rappor_df[(rappor_df["mechanism"] == "RAPPOR") & (rappor_df["epsilon"] == 1.0)]
    if not rp.empty:
        print(f"  RAPPOR")
        print(f"    TVD             : {rp['tvd'].iloc[0]:.4f}")
        print(f"    F1-score        : {rp['f1_score'].iloc[0]:.4f}")
        print(f"    Latency         : {rp['latency_ms'].iloc[0]:.4f} ms")

    print("=" * 60)

# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    print("=" * 60)
    print("  LDP Smart Home IoT — Full Experiment Pipeline")
    print("=" * 60)

    data, prep = load_data()
    rr_df      = run_rr(data, prep)
    pm_df      = run_pm(data, prep)
    rappor_df  = run_rappor(data, prep)

    print("\nGenerating plots...")
    plot_results(rr_df, pm_df, rappor_df)
    print_summary(rr_df, pm_df, rappor_df)
    print("\nDone. Check the results/ folder.")

if __name__ == "__main__":
    main()
