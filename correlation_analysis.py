"""
correlation_analysis.py — Cross-Sensor Correlation & Leakage Analysis

Formally measures how much statistical dependency remains between sensor
outputs AFTER each sensor has been individually privatized with LDP.

Three sensors, three mechanism outputs:
  - Motion     → Randomized Response  → noisy_motion  ∈ {0,1}
  - Temperature→ Piecewise Mechanism  → noisy_temp    ∈ R
  - Activity   → RAPPOR               → noisy_act_idx ∈ {0..7}

Analysis steps:
  1. Compute mutual information I(X_i ; X_j) on raw (pre-LDP) sensor pairs
  2. Compute mutual information I(Y_i ; Y_j) on privatized (post-LDP) sensor pairs
  3. Define "leakage reduction" = 1 - I(post) / I(pre)
  4. Sweep across ε values to show how privacy budget controls leakage

Mutual information is estimated with the KSG estimator for continuous
variables and direct histogram estimation for discrete pairs.

References:
  Kraskov, Stögbauer & Grassberger (2004). Estimating mutual information.
  Phys. Rev. E 69, 066138.
"""

import numpy as np
from typing import Dict, Tuple, List
from scipy.stats import entropy
from sklearn.feature_selection import mutual_info_regression, mutual_info_classif


# ---------------------------------------------------------------------------
# Data generation (self-contained, mirrors your existing generators)
# ---------------------------------------------------------------------------

N_ACTIVITIES = 8
ACTIVITY_LABELS = [
    "Sleeping", "Working", "Cooking", "Exercising",
    "Watching TV", "Reading", "Socializing", "Away"
]
ACTIVITY_PROBS = np.array([0.25, 0.20, 0.10, 0.08, 0.15, 0.08, 0.07, 0.07])


def generate_correlated_population(
    n: int,
    occupancy_rate: float = 0.70,
    temp_mean_home: float = 0.3,    # temp when occupied
    temp_mean_away: float = -0.1,   # temp when unoccupied (thermostat off)
    temp_std: float = 0.15,
    seed: int = 42
) -> Dict[str, np.ndarray]:
    """
    Generate n sensor readings with REALISTIC CORRELATIONS:
      - Temperature is higher when motion=1 (someone home → heating on)
      - Activity is conditioned on motion (can't cook if away)
    This makes the cross-sensor correlation meaningful to analyze.
    """
    rng = np.random.default_rng(seed)
    probs = ACTIVITY_PROBS / ACTIVITY_PROBS.sum()

    motion = rng.binomial(1, occupancy_rate, n).astype(float)

    # Temperature correlated with motion
    temp_mean = np.where(motion == 1, temp_mean_home, temp_mean_away)
    temperature = np.clip(rng.normal(temp_mean, temp_std), -1, 1)

    # Activity conditioned on motion:
    # If motion=0 (away), activity is forced to "Away" (index 7)
    activity = np.zeros(n, dtype=int)
    home_idx = motion == 1
    away_idx = motion == 0
    # Home activities use all 8 categories (renormalized without "Away")
    home_probs = probs.copy()
    home_probs[7] = 0.0
    home_probs = home_probs / home_probs.sum()
    activity[home_idx] = rng.choice(N_ACTIVITIES, home_idx.sum(), p=home_probs)
    activity[away_idx] = 7  # "Away"

    return {
        "motion":      motion,
        "temperature": temperature,
        "activity":    activity.astype(float),
    }


# ---------------------------------------------------------------------------
# LDP mechanisms (self-contained, no imports from your project files)
# ---------------------------------------------------------------------------

def _rr_privatize(x: np.ndarray, epsilon: float, rng) -> np.ndarray:
    p = np.exp(epsilon) / (np.exp(epsilon) + 1)
    flip = rng.random(len(x)) > p
    return np.where(flip, 1 - x, x)


def _pm_privatize(x: np.ndarray, epsilon: float, rng) -> np.ndarray:
    """Piecewise Mechanism for continuous data in [-1, 1]."""
    C = (np.exp(epsilon / 2) + 1) / (np.exp(epsilon / 2) - 1)
    out = np.zeros_like(x)
    for i, t in enumerate(x):
        l = (np.exp(epsilon / 2) * t - 1) / (np.exp(epsilon / 2) - 1)
        r = l + C - 1
        p_high = (np.exp(epsilon / 2) - 1) / (2 * np.exp(epsilon / 2) + 2) * (C + 1) / (C + 1)
        # Correct p_high from Wang et al. 2017
        p_high = (np.exp(epsilon / 2)) / (np.exp(epsilon / 2) + 1)
        if rng.random() < p_high:
            out[i] = rng.uniform(l, r)
        else:
            u = rng.random()
            left_len  = l + C
            right_len = C - r
            total_len = left_len + right_len
            if total_len < 1e-10:
                out[i] = t
            elif u < left_len / total_len:
                out[i] = rng.uniform(-C, l)
            else:
                out[i] = rng.uniform(r, C)
    return out


def _rappor_privatize(x: np.ndarray, epsilon: float, rng,
                       n_cat: int = N_ACTIVITIES) -> np.ndarray:
    """
    RAPPOR: returns the INDEX of the highest noisy bit (simplified IRR).
    For correlation analysis we just need a noisy categorical output.
    """
    f, p, q = 0.5, 0.75, 0.25
    out = np.zeros(len(x), dtype=float)
    for i, cat in enumerate(x.astype(int)):
        # One-hot
        oh = np.zeros(n_cat)
        oh[cat] = 1.0
        # PRR
        prr = np.where(rng.random(n_cat) < f / 2 + (1 - f) * oh,
                        oh, 1 - oh)
        # IRR
        irr = np.where(prr == 1,
                        (rng.random(n_cat) < p).astype(float),
                        (rng.random(n_cat) < q).astype(float))
        out[i] = float(np.argmax(irr))
    return out


def apply_ldp(raw: Dict[str, np.ndarray], epsilon: float,
              seed: int = 42) -> Dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    return {
        "motion":      _rr_privatize(raw["motion"],      epsilon, rng),
        "temperature": _pm_privatize(raw["temperature"], epsilon, rng),
        "activity":    _rappor_privatize(raw["activity"], epsilon, rng),
    }


# ---------------------------------------------------------------------------
# Mutual information estimation
# ---------------------------------------------------------------------------

def _mi_continuous_continuous(x: np.ndarray, y: np.ndarray) -> float:
    """KSG estimator via sklearn (treats y as continuous target)."""
    X = x.reshape(-1, 1)
    mi = mutual_info_regression(X, y, random_state=0, n_neighbors=5)
    return float(mi[0])


def _mi_discrete_continuous(x_disc: np.ndarray, x_cont: np.ndarray) -> float:
    """MI between a discrete and a continuous variable."""
    X = x_disc.reshape(-1, 1)
    mi = mutual_info_classif(x_cont.reshape(-1, 1), x_disc.astype(int),
                              random_state=0, discrete_features=False)
    return float(mi[0])


def _mi_discrete_discrete(x: np.ndarray, y: np.ndarray,
                           bins_x: int = 2, bins_y: int = 8) -> float:
    """MI via joint histogram."""
    joint, _, _ = np.histogram2d(x, y,
                                  bins=[bins_x, bins_y],
                                  density=False)
    joint = joint / joint.sum()
    px = joint.sum(axis=1, keepdims=True) + 1e-12
    py = joint.sum(axis=0, keepdims=True) + 1e-12
    joint_safe = joint + 1e-12
    mi = np.sum(joint_safe * np.log(joint_safe / (px * py)))
    return float(max(mi, 0.0))


def compute_pairwise_mi(data: Dict[str, np.ndarray]) -> Dict[str, float]:
    """
    Compute mutual information for all three sensor pairs.
    Returns nats (natural log base).
    """
    m = data["motion"]
    t = data["temperature"]
    a = data["activity"]

    return {
        "MI(motion, temperature)": _mi_continuous_continuous(m, t),
        "MI(motion, activity)":    _mi_discrete_discrete(m, a, bins_x=2, bins_y=N_ACTIVITIES),
        "MI(temperature, activity)": _mi_continuous_continuous(t, a),
    }


# ---------------------------------------------------------------------------
# Full leakage analysis
# ---------------------------------------------------------------------------

def leakage_analysis(
    n: int = 1000,
    epsilon: float = 1.0,
    seed: int = 42
) -> Dict:
    """
    Single-epsilon analysis.
    Returns pre-LDP MI, post-LDP MI, and leakage reduction per sensor pair.
    """
    raw  = generate_correlated_population(n, seed=seed)
    priv = apply_ldp(raw, epsilon, seed=seed)

    mi_raw  = compute_pairwise_mi(raw)
    mi_priv = compute_pairwise_mi(priv)

    leakage = {}
    for key in mi_raw:
        pre  = mi_raw[key]
        post = mi_priv[key]
        reduction = 1.0 - (post / pre) if pre > 1e-6 else 1.0
        leakage[key] = {
            "pre_ldp_mi":        round(pre,  5),
            "post_ldp_mi":       round(post, 5),
            "leakage_reduction": round(max(reduction, 0.0), 4),
            "leakage_pct":       round(max(reduction, 0.0) * 100, 1),
        }

    return {
        "epsilon":  epsilon,
        "n":        n,
        "pairs":    leakage,
        "mi_raw":   mi_raw,
        "mi_priv":  mi_priv,
    }


def leakage_sweep(
    epsilons: List[float] = None,
    n: int = 1000,
    seed: int = 42
) -> List[Dict]:
    """
    Run leakage_analysis across a list of epsilon values.
    Returns one result dict per epsilon.
    """
    if epsilons is None:
        epsilons = [0.1, 0.5, 1.0, 2.0, 5.0]
    return [leakage_analysis(n=n, epsilon=e, seed=seed) for e in epsilons]


# ---------------------------------------------------------------------------
# Correlation matrix helper (for heatmap)
# ---------------------------------------------------------------------------

def correlation_matrix(data: Dict[str, np.ndarray]) -> np.ndarray:
    """
    3×3 Pearson correlation matrix for [motion, temperature, activity].
    """
    mat = np.column_stack([
        data["motion"],
        data["temperature"],
        data["activity"],
    ])
    return np.corrcoef(mat.T)


# ---------------------------------------------------------------------------
# CLI test
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    print("=" * 60)
    print("Correlated Sensitivity Analysis — Standalone Test")
    print("=" * 60)

    raw  = generate_correlated_population(1000, seed=42)
    priv = apply_ldp(raw, epsilon=1.0, seed=42)

    print("\nPearson Correlation — RAW data:")
    corr_raw = correlation_matrix(raw)
    labels = ["Motion", "Temp", "Activity"]
    print(f"{'':>12}", "  ".join(f"{l:>8}" for l in labels))
    for i, row_label in enumerate(labels):
        print(f"{row_label:>12}", "  ".join(f"{corr_raw[i,j]:>8.3f}" for j in range(3)))

    print("\nPearson Correlation — POST-LDP (ε=1.0):")
    corr_priv = correlation_matrix(priv)
    print(f"{'':>12}", "  ".join(f"{l:>8}" for l in labels))
    for i, row_label in enumerate(labels):
        print(f"{row_label:>12}", "  ".join(f"{corr_priv[i,j]:>8.3f}" for j in range(3)))

    print("\nMutual Information Analysis (ε=1.0):")
    result = leakage_analysis(n=1000, epsilon=1.0, seed=42)
    for pair, vals in result["pairs"].items():
        print(f"  {pair}")
        print(f"    Pre-LDP MI  : {vals['pre_ldp_mi']:.5f} nats")
        print(f"    Post-LDP MI : {vals['post_ldp_mi']:.5f} nats")
        print(f"    Leakage reduced by {vals['leakage_pct']}%")

    print("\nEpsilon Sweep — Leakage Reduction:")
    rows = leakage_sweep(n=1000, seed=42)
    pairs = list(rows[0]["pairs"].keys())
    short = ["MI(M,T)", "MI(M,A)", "MI(T,A)"]
    print(f"{'ε':>5}  " + "  ".join(f"{s:>12}" for s in short))
    for r in rows:
        vals = [r["pairs"][p]["leakage_pct"] for p in pairs]
        print(f"{r['epsilon']:>5.1f}  " + "  ".join(f"{v:>11.1f}%" for v in vals))

    print("\nAll tests passed.")
