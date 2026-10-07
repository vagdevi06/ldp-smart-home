"""
LDP Smart Home IoT — Interactive Demo
======================================
Shows a smart home sensor reading being privatized by an LDP mechanism
in real time. User can select sensor type, mechanism, and epsilon.

Run with:
    streamlit run demo.py
"""

import sys
import os
sys.path.insert(0, os.path.dirname(__file__))

import numpy as np
import streamlit as st
import matplotlib.pyplot as plt
import time

from mechanisms.randomized_response import RandomizedResponse
from mechanisms.piecewise import PiecewiseMechanism
from mechanisms.rappor import RAPPOR

# ── Page config ───────────────────────────────────────────────────────────────

st.set_page_config(
    page_title="LDP Smart Home Demo",
    page_icon="🏠",
    layout="wide"
)

st.title("🏠 LDP Smart Home IoT — Privacy Demo")
st.markdown("""
**Masters Project** | Local Differential Privacy at the Edge

This demo shows a smart home sensor reading entering an edge device,
being privatized by an LDP mechanism, and sent as private data to the cloud.
""")

st.divider()

# ── Sidebar controls ──────────────────────────────────────────────────────────

st.sidebar.title("⚙️ Controls")

sensor_type = st.sidebar.selectbox(
    "Select Sensor Type",
    ["Motion Sensor (Binary)",
     "Temperature Sensor (Continuous)",
     "Humidity Sensor (Continuous)",
     "Activity Label (Categorical)"]
)

epsilon = st.sidebar.slider(
    "Privacy Budget (ε)",
    min_value=0.1,
    max_value=5.0,
    value=1.0,
    step=0.1,
    help="Lower ε = stronger privacy but more noise. Higher ε = weaker privacy but better utility."
)

n_samples = st.sidebar.slider(
    "Number of Samples",
    min_value=10,
    max_value=500,
    value=100,
    step=10
)

seed = st.sidebar.number_input("Random Seed", value=42, step=1)

st.sidebar.divider()
st.sidebar.markdown("### Privacy Budget Guide")
if epsilon <= 0.5:
    st.sidebar.error(f"ε = {epsilon} → Very Strong Privacy")
elif epsilon <= 1.0:
    st.sidebar.warning(f"ε = {epsilon} → Strong Privacy ⭐ Target")
elif epsilon <= 2.0:
    st.sidebar.info(f"ε = {epsilon} → Moderate Privacy")
else:
    st.sidebar.success(f"ε = {epsilon} → Weak Privacy (high utility)")

# ── Main content ──────────────────────────────────────────────────────────────

ACTIVITIES = ["sleeping", "cooking", "eating", "working_at_desk",
              "watching_tv", "exercising", "bathing", "away_from_home"]

rng = np.random.default_rng(int(seed))

# ── Binary Sensor ─────────────────────────────────────────────────────────────
if sensor_type == "Motion Sensor (Binary)":
    st.header("🚶 Motion Sensor — Randomized Response")

    col1, col2, col3 = st.columns(3)

    # Generate true values
    true_values = rng.binomial(1, 0.4, size=n_samples)
    true_freq   = float(true_values.mean())

    # Apply RR
    rr = RandomizedResponse(epsilon=epsilon)
    t0 = time.perf_counter()
    noisy = rr.privatize_batch(true_values, seed=int(seed)+1)
    latency_ms = (time.perf_counter() - t0) / n_samples * 1000

    est_freq = rr.estimate_frequency(noisy)
    freq_err = abs(true_freq - est_freq)

    with col1:
        st.metric("True Frequency (motion=1)", f"{true_freq:.3f}")
        st.metric("Flip Probability", f"{rr.p_flip:.3f}")

    with col2:
        st.metric("Estimated Frequency", f"{est_freq:.3f}",
                  delta=f"{est_freq - true_freq:+.3f} error")
        st.metric("Frequency Error", f"{freq_err:.4f}")

    with col3:
        st.metric("Latency per sample", f"{latency_ms:.4f} ms")
        st.metric("Privacy Guarantee", f"ε = {epsilon}")

    st.divider()

    # Single sample walkthrough
    st.subheader("🔍 Single Sample Walkthrough")
    sample_val = int(rng.binomial(1, 0.4))
    privatized = rr.privatize(sample_val, np.random.default_rng(int(seed)+99))

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.markdown("### 🏠 Sensor")
    c1.markdown(f"**Motion detected:** {'Yes ✅' if sample_val == 1 else 'No ❌'}")
    c1.markdown(f"True value: `{sample_val}`")

    c2.markdown("### ➡️")
    c2.markdown(" ")
    c2.markdown("**Edge Device**")

    c3.markdown("### 🔒 LDP Layer")
    c3.markdown(f"**Mechanism:** RR")
    c3.markdown(f"**ε:** {epsilon}")
    c3.markdown(f"**Flip prob:** {rr.p_flip:.3f}")

    c4.markdown("### ➡️")
    c4.markdown(" ")
    c4.markdown("**Cloud**")

    c5.markdown("### ☁️ Private Output")
    c5.markdown(f"**Privatized:** {'Yes ✅' if privatized == 1 else 'No ❌'}")
    c5.markdown(f"Private value: `{privatized}`")
    if sample_val != privatized:
        c5.markdown("⚡ **Value was flipped**")
    else:
        c5.markdown("✓ **Value preserved**")

    st.divider()

    # Plot
    st.subheader("📊 True vs Privatized Values")
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    axes[0].bar(["True=0", "True=1"],
                [np.sum(true_values==0), np.sum(true_values==1)],
                color=["#2E75B6", "#E74C3C"])
    axes[0].set_title("True Sensor Values")
    axes[0].set_ylabel("Count")

    axes[1].bar(["Private=0", "Private=1"],
                [np.sum(noisy==0), np.sum(noisy==1)],
                color=["#2E75B6", "#E74C3C"])
    axes[1].set_title(f"Privatized Values (ε={epsilon})")
    axes[1].set_ylabel("Count")

    plt.tight_layout()
    st.pyplot(fig)
    plt.close()

# ── Continuous Sensor ─────────────────────────────────────────────────────────
elif sensor_type in ["Temperature Sensor (Continuous)", "Humidity Sensor (Continuous)"]:
    is_temp = "Temperature" in sensor_type
    label   = "Temperature (°C)" if is_temp else "Humidity (%RH)"
    mean    = 21.0 if is_temp else 45.0
    std     = 2.0  if is_temp else 8.0
    vmin    = 15.0 if is_temp else 20.0
    vmax    = 30.0 if is_temp else 80.0
    icon    = "🌡️" if is_temp else "💧"

    st.header(f"{icon} {label} — Piecewise Mechanism")

    # Generate true values
    true_values = np.clip(rng.normal(mean, std, size=n_samples), vmin, vmax)
    norm_vals, _, _ = PiecewiseMechanism.normalize(true_values, vmin, vmax)

    # Apply PM
    pm = PiecewiseMechanism(epsilon=epsilon)
    t0 = time.perf_counter()
    noisy_n = pm.privatize_batch(norm_vals, seed=int(seed)+1)
    latency_ms = (time.perf_counter() - t0) / n_samples * 1000
    noisy = np.clip(PiecewiseMechanism.denormalize(noisy_n, vmin, vmax), vmin, vmax)

    mae_val  = float(np.mean(np.abs(true_values - noisy)))
    nmae_pct = mae_val / (vmax - vmin) * 100

    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("True Mean", f"{true_values.mean():.2f}")
        st.metric("True Std", f"{true_values.std():.2f}")
    with col2:
        st.metric("Privatized Mean", f"{noisy.mean():.2f}",
                  delta=f"{noisy.mean()-true_values.mean():+.2f}")
        st.metric("MAE", f"{mae_val:.4f}")
    with col3:
        st.metric("Normalized MAE", f"{nmae_pct:.2f}%",
                  delta="✅ Good" if nmae_pct < 15 else "⚠️ High noise")
        st.metric("Latency per sample", f"{latency_ms:.4f} ms")

    st.divider()

    # Single sample walkthrough
    st.subheader("🔍 Single Sample Walkthrough")
    sample_val = float(np.clip(rng.normal(mean, std), vmin, vmax))
    norm_sample = float(2 * (sample_val - vmin) / (vmax - vmin) - 1)
    priv_norm   = pm.privatize(norm_sample, np.random.default_rng(int(seed)+99))
    priv_val    = float(np.clip((priv_norm + 1) / 2 * (vmax - vmin) + vmin, vmin, vmax))

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.markdown("### 🏠 Sensor")
    c1.markdown(f"**{label}**")
    c1.markdown(f"True: `{sample_val:.2f}`")

    c2.markdown("### ➡️")
    c2.markdown("**Edge Device**")

    c3.markdown("### 🔒 LDP Layer")
    c3.markdown(f"**Mechanism:** PM")
    c3.markdown(f"**ε:** {epsilon}")
    c3.markdown(f"Normalized: `{norm_sample:.3f}`")

    c4.markdown("### ➡️")
    c4.markdown("**Cloud**")

    c5.markdown("### ☁️ Private Output")
    c5.markdown(f"**Privatized:** `{priv_val:.2f}`")
    c5.markdown(f"**Error:** `{abs(sample_val - priv_val):.2f}`")

    st.divider()

    # Plot
    st.subheader("📊 True vs Privatized Distribution")
    fig, axes = plt.subplots(1, 2, figsize=(14, 4))

    axes[0].hist(true_values, bins=30, color="#2E75B6", alpha=0.7, label="True")
    axes[0].hist(noisy, bins=30, color="#E74C3C", alpha=0.7, label="Privatized")
    axes[0].set_title(f"{label} Distribution (ε={epsilon})")
    axes[0].set_xlabel(label); axes[0].set_ylabel("Count")
    axes[0].legend()

    axes[1].scatter(range(min(100, n_samples)), true_values[:100],
                    color="#2E75B6", s=10, alpha=0.7, label="True")
    axes[1].scatter(range(min(100, n_samples)), noisy[:100],
                    color="#E74C3C", s=10, alpha=0.5, label="Privatized")
    axes[1].set_title("True vs Privatized (first 100 samples)")
    axes[1].set_xlabel("Sample Index"); axes[1].set_ylabel(label)
    axes[1].legend()

    plt.tight_layout()
    st.pyplot(fig)
    plt.close()

# ── Categorical Sensor ────────────────────────────────────────────────────────
elif sensor_type == "Activity Label (Categorical)":
    st.header("🏃 Activity Labels — RAPPOR")

    # Generate true labels
    true_freqs_arr = rng.dirichlet(np.ones(len(ACTIVITIES)))
    true_labels    = rng.choice(ACTIVITIES, size=n_samples, p=true_freqs_arr)
    true_freqs     = {a: float((true_labels == a).mean()) for a in ACTIVITIES}

    # Apply RAPPOR
    rappor = RAPPOR(categories=ACTIVITIES, epsilon=epsilon)
    t0 = time.perf_counter()
    reports = rappor.privatize_batch(list(true_labels), seed=int(seed)+1)
    latency_ms = (time.perf_counter() - t0) / n_samples * 1000
    est_freqs  = rappor.estimate_frequencies(reports)

    tvd  = 0.5 * sum(abs(true_freqs[c] - est_freqs.get(c, 0)) for c in ACTIVITIES)
    pred = [ACTIVITIES[np.argmax(r)] for r in reports]

    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Total Variation Distance", f"{tvd:.4f}")
    with col2:
        st.metric("Latency per sample", f"{latency_ms:.4f} ms")
    with col3:
        st.metric("Privacy Guarantee", f"ε = {epsilon}")

    st.divider()

    # Single sample walkthrough
    st.subheader("🔍 Single Sample Walkthrough")
    sample_cat = str(rng.choice(ACTIVITIES))
    priv_bits  = rappor.privatize(sample_cat, np.random.default_rng(int(seed)+99))

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.markdown("### 🏠 Sensor")
    c1.markdown(f"**Activity:**")
    c1.markdown(f"`{sample_cat}`")

    c2.markdown("### ➡️")
    c2.markdown("**Edge Device**")

    c3.markdown("### 🔒 LDP Layer")
    c3.markdown(f"**Mechanism:** RAPPOR")
    c3.markdown(f"**ε:** {epsilon}")
    c3.markdown(f"**k:** {len(ACTIVITIES)} categories")

    c4.markdown("### ➡️")
    c4.markdown("**Cloud**")

    c5.markdown("### ☁️ Private Output")
    c5.markdown(f"**Bit vector:**")
    c5.markdown(f"`{list(priv_bits)}`")
    c5.markdown(f"*(category hidden)*")

    st.divider()

    # Plot
    st.subheader("📊 True vs Estimated Activity Frequencies")
    fig, ax = plt.subplots(figsize=(12, 5))
    x = np.arange(len(ACTIVITIES))
    w = 0.35
    ax.bar(x - w/2, [true_freqs[a] for a in ACTIVITIES],
           w, label="True", color="#2E75B6", alpha=0.8)
    ax.bar(x + w/2, [est_freqs.get(a, 0) for a in ACTIVITIES],
           w, label="Estimated (LDP)", color="#E74C3C", alpha=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels([a.replace("_", "\n") for a in ACTIVITIES], fontsize=9)
    ax.set_ylabel("Frequency")
    ax.set_title(f"Activity Frequency Estimation via RAPPOR (ε={epsilon})")
    ax.legend()
    plt.tight_layout()
    st.pyplot(fig)
    plt.close()

# ── Footer ────────────────────────────────────────────────────────────────────
st.divider()
st.markdown("""
**How to interpret ε:**
- **ε = 0.1** → Very strong privacy, high noise, low utility
- **ε = 1.0** → Balanced — recommended operating point ⭐
- **ε = 5.0** → Weak privacy, low noise, high utility

*Masters Project — Privacy-Preserving Data Sharing for Smart Home IoT Using LDP at the Edge*
""")
