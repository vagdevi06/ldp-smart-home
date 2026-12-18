"""
LDP Smart Home IoT — Interactive Demo (Enhanced)
=================================================
Masters Project: Privacy-Preserving Data Sharing for Smart Home IoT
Devices Using Local Differential Privacy at the Edge

Run with:
    streamlit run demo.py
"""

import sys
import os
sys.path.insert(0, os.path.dirname(__file__))

import numpy as np
import streamlit as st
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import pandas as pd
import time
import io

from mechanisms.randomized_response import RandomizedResponse
from mechanisms.piecewise import PiecewiseMechanism
from mechanisms.rappor import RAPPOR

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="LDP Smart Home — Privacy Demo",
    page_icon="🔐",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
/* Main background */
.main { background-color: #0f1117; }

/* Force heading black */
h1, h1 *, .stMarkdown h1, [data-testid="stMarkdownContainer"] h1 {
    color: #000000 !important;
}


/* Metric cards */
div[data-testid="metric-container"] {
    background: linear-gradient(135deg, #1e2130, #252a3a);
    border: 1px solid #2e3550;
    border-radius: 12px;
    padding: 16px;
    box-shadow: 0 4px 12px rgba(0,0,0,0.3);
}

/* Pipeline step cards */
.pipeline-card {
    background: linear-gradient(135deg, #1a1f35, #1e2540);
    border: 1px solid #3a4060;
    border-radius: 14px;
    padding: 18px 12px;
    text-align: center;
    box-shadow: 0 4px 16px rgba(0,0,0,0.4);
    min-height: 140px;
}

.pipeline-highlight {
    background: linear-gradient(135deg, #1a2f4a, #1e3d5a);
    border: 2px solid #4a9eff;
    border-radius: 14px;
    padding: 18px 12px;
    text-align: center;
    box-shadow: 0 4px 20px rgba(74,158,255,0.25);
    min-height: 140px;
}

.formula-box {
    background: linear-gradient(135deg, #0d1f0d, #112211);
    border: 1px solid #2a5a2a;
    border-radius: 10px;
    padding: 14px 20px;
    font-family: 'Courier New', monospace;
    font-size: 0.9em;
    color: #7fff7f;
    margin: 8px 0;
}

.section-header {
    background: linear-gradient(90deg, #1a2f4a, transparent);
    border-left: 4px solid #4a9eff;
    padding: 10px 16px;
    border-radius: 0 8px 8px 0;
    margin: 20px 0 12px 0;
}

/* Sidebar styling */
.css-1d391kg { background-color: #161b2e; }

/* Tab styling */
.stTabs [data-baseweb="tab-list"] {
    background: #1a1f35;
    border-radius: 10px;
    padding: 4px;
}
.stTabs [data-baseweb="tab"] {
    border-radius: 8px;
    color: #aab0c8;
    font-weight: 500;
}
.stTabs [aria-selected="true"] {
    background: #2e4a7a !important;
    color: #ffffff !important;
}

/* Info boxes */
.info-box {
    background: #0d1f35;
    border: 1px solid #1e4a7a;
    border-radius: 10px;
    padding: 12px 16px;
    margin: 8px 0;
    font-size: 0.88em;
    color: #a0b8d8;
}
</style>
""", unsafe_allow_html=True)

# ── Constants ─────────────────────────────────────────────────────────────────
ACTIVITIES  = ["sleeping", "cooking", "eating", "working_at_desk",
               "watching_tv", "exercising", "bathing", "away_from_home"]
EPSILONS    = [0.1, 0.5, 1.0, 2.0, 5.0]
RPI4_SCALE  = 9.0
COLORS      = {"true": "#4a9eff", "ldp": "#ff6b6b", "raw": "#ff9f43",
               "cdp": "#a29bfe", "kanon": "#55efc4", "accent": "#ffd32a"}

# ── Header ────────────────────────────────────────────────────────────────────
col_title, col_badge = st.columns([4, 1])
with col_title:
    st.markdown("""
    <h1 style='margin-bottom:0; color:#000000 !important; font-size:2.2em; font-weight:900; letter-spacing:-0.5px;'>
    🔐 LDP Smart Home IoT — Privacy Demo
    </h1>
    <p style='color:#333333; margin-top:4px; font-size:0.95em;'>
    Privacy-Preserving Data Sharing for Smart Home IoT Devices Using Local Differential Privacy at the Edge
    </p>
    """, unsafe_allow_html=True)
with col_badge:
    st.markdown("""
    <div style='background:#1e2a4a;border:1px solid #3a5a8a;border-radius:10px;
    padding:10px;text-align:center;margin-top:10px;'>
    <div style='color:#4a9eff;font-size:0.75em;font-weight:600;'>MASTERS PROJECT</div>
    <div style='color:#aabbd8;font-size:0.7em;'>CS / Data Privacy</div>
    </div>
    """, unsafe_allow_html=True)

st.divider()

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## ⚙️ Configuration")

    sensor_type = st.selectbox(
        "Sensor Type",
        ["🚶 Motion Sensor (Binary)",
         "🌡️ Temperature Sensor (Continuous)",
         "💧 Humidity Sensor (Continuous)",
         "🏃 Activity Labels (Categorical)"]
    )

    epsilon = st.slider(
        "Privacy Budget (ε)",
        min_value=0.1, max_value=5.0, value=1.0, step=0.1,
        help="ε controls the privacy-utility tradeoff. Lower = more private."
    )

    n_samples = st.slider("Sample Size (N)", 50, 2000, 500, 50)
    seed = st.number_input("Random Seed", value=42, step=1)

    st.divider()

    # Privacy meter
    st.markdown("### 🔒 Privacy Level")
    priv_pct = max(0, min(100, int((5.0 - epsilon) / 4.9 * 100)))
    if epsilon <= 0.5:
        color, label, desc = "#ff6b6b", "🔴 Very Strong", "Maximum noise added"
    elif epsilon <= 1.0:
        color, label, desc = "#ffd32a", "🟡 Strong ⭐", "Recommended range"
    elif epsilon <= 2.0:
        color, label, desc = "#ff9f43", "🟠 Moderate", "Balanced tradeoff"
    else:
        color, label, desc = "#55efc4", "🟢 Weak", "High utility, less private"

    st.markdown(f"""
    <div style='background:#1a1f35;border-radius:10px;padding:12px;'>
    <div style='display:flex;justify-content:space-between;margin-bottom:6px;'>
        <span style='color:#aabbd8;font-size:0.85em;'>ε = {epsilon}</span>
        <span style='color:{color};font-weight:600;font-size:0.85em;'>{label}</span>
    </div>
    <div style='background:#0d1020;border-radius:6px;height:10px;'>
        <div style='background:linear-gradient(90deg,#4a9eff,{color});width:{priv_pct}%;height:10px;border-radius:6px;'></div>
    </div>
    <div style='color:#7a8aaa;font-size:0.75em;margin-top:6px;'>{desc}</div>
    </div>
    """, unsafe_allow_html=True)

    st.divider()
    st.markdown("""
    <div style='color:#5a6a8a;font-size:0.75em;'>
    <b style='color:#8a9abc;'>LDP Mechanisms:</b><br>
    • Randomized Response (binary)<br>
    • Piecewise Mechanism (continuous)<br>
    • RAPPOR (categorical)<br><br>
    <b style='color:#8a9abc;'>Target:</b> ε ≤ 1.0 with &lt;15% utility loss
    </div>
    """, unsafe_allow_html=True)

# ── Shared setup ──────────────────────────────────────────────────────────────
rng = np.random.default_rng(int(seed))

# ── TAB LAYOUT ────────────────────────────────────────────────────────────────
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "🔍 Live Demo",
    "📊 ε Sweep Analysis",
    "⚖️ Baseline Comparison",
    "📐 Theory & Formulas",
    "🔗 Cross-Sensor Leakage"
])

# ══════════════════════════════════════════════════════════════════════════════
# TAB 1 — LIVE DEMO
# ══════════════════════════════════════════════════════════════════════════════
with tab1:

    # ── Animated Pipeline Diagram ─────────────────────────────────────────────
    st.markdown('<div class="section-header"><b>🏠 → 🔒 → ☁️ &nbsp; Edge-to-Cloud LDP Pipeline</b></div>',
                unsafe_allow_html=True)

    p1, p2, p3, p4, p5, p6, p7 = st.columns([2, 0.6, 2, 0.6, 2, 0.6, 2])

    with p1:
        st.markdown("""
        <div class="pipeline-card">
        <div style='font-size:1.8em;'>🏠</div>
        <div style='color:#4a9eff;font-weight:700;font-size:0.9em;margin:6px 0;'>Smart Home</div>
        <div style='color:#7a8aaa;font-size:0.75em;'>PIR sensors<br>Thermostat<br>Door contacts</div>
        <div style='color:#aabbd8;font-size:0.8em;margin-top:8px;'>Raw sensor data</div>
        </div>""", unsafe_allow_html=True)
    with p2:
        st.markdown("<div style='text-align:center;padding-top:50px;font-size:1.5em;color:#4a9eff;'>→</div>",
                    unsafe_allow_html=True)
    with p3:
        st.markdown(f"""
        <div class="pipeline-highlight">
        <div style='font-size:1.8em;'>🔒</div>
        <div style='color:#4a9eff;font-weight:700;font-size:0.9em;margin:6px 0;'>Edge Device (RPi4)</div>
        <div style='color:#7abaff;font-size:0.75em;'>LDP Perturbation<br>ε = {epsilon}<br>On-device noise</div>
        <div style='color:#ffd32a;font-size:0.78em;margin-top:8px;'>⚡ &lt;1ms latency</div>
        </div>""", unsafe_allow_html=True)
    with p4:
        st.markdown("<div style='text-align:center;padding-top:50px;font-size:1.5em;color:#4a9eff;'>→</div>",
                    unsafe_allow_html=True)
    with p5:
        st.markdown("""
        <div class="pipeline-card">
        <div style='font-size:1.8em;'>📡</div>
        <div style='color:#4a9eff;font-weight:700;font-size:0.9em;margin:6px 0;'>Network</div>
        <div style='color:#7a8aaa;font-size:0.75em;'>Encrypted<br>transmission<br>Private data only</div>
        <div style='color:#55efc4;font-size:0.78em;margin-top:8px;'>✓ ε-LDP guaranteed</div>
        </div>""", unsafe_allow_html=True)
    with p6:
        st.markdown("<div style='text-align:center;padding-top:50px;font-size:1.5em;color:#4a9eff;'>→</div>",
                    unsafe_allow_html=True)
    with p7:
        st.markdown("""
        <div class="pipeline-card">
        <div style='font-size:1.8em;'>☁️</div>
        <div style='color:#4a9eff;font-weight:700;font-size:0.9em;margin:6px 0;'>Cloud Aggregator</div>
        <div style='color:#7a8aaa;font-size:0.75em;'>Receives only<br>private outputs<br>No raw data access</div>
        <div style='color:#a29bfe;font-size:0.78em;margin-top:8px;'>Honest-but-curious</div>
        </div>""", unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # ── Mechanism-specific content ────────────────────────────────────────────
    if "Motion" in sensor_type:
        st.markdown('<div class="section-header"><b>🚶 Randomized Response — Binary Sensor</b></div>',
                    unsafe_allow_html=True)

        true_values = rng.binomial(1, 0.4, size=n_samples)
        rr = RandomizedResponse(epsilon=epsilon)
        t0 = time.perf_counter()
        noisy = rr.privatize_batch(true_values, seed=int(seed)+1)
        latency_ms = (time.perf_counter() - t0) / n_samples * 1000
        true_freq = float(true_values.mean())
        est_freq  = rr.estimate_frequency(noisy)
        freq_err  = abs(true_freq - est_freq)

        m1, m2, m3, m4, m5 = st.columns(5)
        m1.metric("True Frequency", f"{true_freq:.3f}")
        m2.metric("Estimated Frequency", f"{est_freq:.3f}", delta=f"{est_freq-true_freq:+.3f}")
        m3.metric("Frequency Error", f"{freq_err:.4f}")
        m4.metric("Flip Probability", f"{rr.p_flip:.3f}")
        m5.metric("Latency (MacBook)", f"{latency_ms:.3f} ms")

        # Single sample walkthrough
        st.markdown('<div class="section-header"><b>🔍 Single Sample Walkthrough</b></div>',
                    unsafe_allow_html=True)
        sample_val = int(rng.binomial(1, 0.4))
        privatized = rr.privatize(sample_val, np.random.default_rng(int(seed)+99))
        flipped = sample_val != privatized

        w1, w2, w3, w4, w5 = st.columns(5)
        with w1:
            st.markdown(f"""<div class='pipeline-card'>
            <div style='font-size:1.5em;'>{"✅" if sample_val==1 else "❌"}</div>
            <div style='color:#4a9eff;font-weight:600;font-size:0.85em;'>TRUE VALUE</div>
            <div style='color:#e0e8ff;font-size:1.1em;margin:6px 0;'><b>{sample_val}</b></div>
            <div style='color:#7a8aaa;font-size:0.75em;'>{'Motion detected' if sample_val else 'No motion'}</div>
            </div>""", unsafe_allow_html=True)
        with w2:
            st.markdown("<div style='text-align:center;padding-top:50px;font-size:1.5em;color:#4a9eff;'>→</div>",
                        unsafe_allow_html=True)
        with w3:
            st.markdown(f"""<div class='pipeline-highlight'>
            <div style='font-size:1.5em;'>🎲</div>
            <div style='color:#4a9eff;font-weight:600;font-size:0.85em;'>RR MECHANISM</div>
            <div style='color:#7abaff;font-size:0.75em;margin:4px 0;'>Keep prob: {rr.p_keep:.3f}<br>Flip prob: {rr.p_flip:.3f}</div>
            <div style='color:#ffd32a;font-size:0.75em;'>{"⚡ BIT FLIPPED" if flipped else "✓ Preserved"}</div>
            </div>""", unsafe_allow_html=True)
        with w4:
            st.markdown("<div style='text-align:center;padding-top:50px;font-size:1.5em;color:#4a9eff;'>→</div>",
                        unsafe_allow_html=True)
        with w5:
            st.markdown(f"""<div class='pipeline-card'>
            <div style='font-size:1.5em;'>{"✅" if privatized==1 else "❌"}</div>
            <div style='color:#55efc4;font-weight:600;font-size:0.85em;'>PRIVATE OUTPUT</div>
            <div style='color:#e0e8ff;font-size:1.1em;margin:6px 0;'><b>{privatized}</b></div>
            <div style='color:#{"ff6b6b" if flipped else "55efc4"};font-size:0.75em;'>
            {"Value was flipped 🔀" if flipped else "Value preserved ✓"}</div>
            </div>""", unsafe_allow_html=True)

        # Plot
        st.markdown('<div class="section-header"><b>📊 Distribution: True vs Privatized</b></div>',
                    unsafe_allow_html=True)
        fig, axes = plt.subplots(1, 3, figsize=(15, 4), facecolor="#0f1117")
        for ax in axes:
            ax.set_facecolor("#1a1f35")
            for spine in ax.spines.values():
                spine.set_edgecolor("#2e3550")

        axes[0].bar(["Motion=0 (No)", "Motion=1 (Yes)"],
                    [np.sum(true_values==0), np.sum(true_values==1)],
                    color=[COLORS["true"], "#6bb8ff"], alpha=0.85, width=0.5)
        axes[0].set_title("True Sensor Values", color="#e0e8ff", fontsize=11, fontweight="bold")
        axes[0].set_ylabel("Count", color="#7a8aaa")
        axes[0].tick_params(colors="#7a8aaa")

        axes[1].bar(["Private=0", "Private=1"],
                    [np.sum(noisy==0), np.sum(noisy==1)],
                    color=[COLORS["ldp"], "#ff8e8e"], alpha=0.85, width=0.5)
        axes[1].set_title(f"Privatized Values (ε={epsilon})", color="#e0e8ff", fontsize=11, fontweight="bold")
        axes[1].set_ylabel("Count", color="#7a8aaa")
        axes[1].tick_params(colors="#7a8aaa")

        # Error across epsilon sweep
        eps_vals = np.linspace(0.1, 5.0, 30)
        errs = []
        tv = rng.binomial(1, 0.4, size=1000)
        for e in eps_vals:
            r = RandomizedResponse(epsilon=e)
            nv = r.privatize_batch(tv, seed=99)
            errs.append(abs(float(tv.mean()) - r.estimate_frequency(nv)))
        axes[2].plot(eps_vals, errs, color=COLORS["true"], linewidth=2)
        axes[2].axvline(epsilon, color=COLORS["ldp"], linestyle="--", linewidth=1.5, label=f"Current ε={epsilon}")
        axes[2].set_xlabel("ε", color="#7a8aaa")
        axes[2].set_ylabel("Frequency Error", color="#7a8aaa")
        axes[2].set_title("Error vs ε (Privacy-Utility Curve)", color="#e0e8ff", fontsize=11, fontweight="bold")
        axes[2].tick_params(colors="#7a8aaa")
        axes[2].legend(facecolor="#1a1f35", labelcolor="#aabbd8", fontsize=8)

        plt.tight_layout()
        st.pyplot(fig)
        plt.close()

        # Export
        df_out = pd.DataFrame({"true_value": true_values, "private_value": noisy})
        buf = io.BytesIO()
        df_out.to_csv(buf, index=False)
        st.download_button("⬇️ Download Results CSV", buf.getvalue(),
                           "rr_results.csv", "text/csv")

    elif "Temperature" in sensor_type or "Humidity" in sensor_type:
        is_temp = "Temperature" in sensor_type
        label   = "Temperature (°C)" if is_temp else "Humidity (%RH)"
        mean_v  = 21.0 if is_temp else 45.0
        std_v   = 2.0  if is_temp else 8.0
        vmin    = 15.0 if is_temp else 20.0
        vmax    = 30.0 if is_temp else 80.0
        icon    = "🌡️" if is_temp else "💧"

        st.markdown(f'<div class="section-header"><b>{icon} Piecewise Mechanism — Continuous Sensor</b></div>',
                    unsafe_allow_html=True)

        true_values = np.clip(rng.normal(mean_v, std_v, size=n_samples), vmin, vmax)
        norm_vals, _, _ = PiecewiseMechanism.normalize(true_values, vmin, vmax)
        pm = PiecewiseMechanism(epsilon=epsilon)
        t0 = time.perf_counter()
        noisy_n = pm.privatize_batch(norm_vals, seed=int(seed)+1)
        latency_ms = (time.perf_counter() - t0) / n_samples * 1000
        noisy = np.clip(PiecewiseMechanism.denormalize(noisy_n, vmin, vmax), vmin, vmax)
        mae_val  = float(np.mean(np.abs(true_values - noisy)))
        nmae_pct = mae_val / (vmax - vmin) * 100
        rpi4_lat = latency_ms * RPI4_SCALE

        m1, m2, m3, m4, m5 = st.columns(5)
        m1.metric("True Mean", f"{true_values.mean():.2f}")
        m2.metric("Private Mean", f"{noisy.mean():.2f}", delta=f"{noisy.mean()-true_values.mean():+.2f}")
        m3.metric("MAE", f"{mae_val:.3f}")
        m4.metric("Normalized MAE", f"{nmae_pct:.1f}%",
                  delta="✅ <15% target" if nmae_pct < 15 else "⚠️ >15%")
        m5.metric("Latency (RPi4 est.)", f"{rpi4_lat:.2f} ms",
                  delta="✅ <10ms" if rpi4_lat < 10 else "⚠️ >10ms")

        # Single sample walkthrough
        st.markdown('<div class="section-header"><b>🔍 Single Sample Walkthrough</b></div>',
                    unsafe_allow_html=True)
        sv = float(np.clip(rng.normal(mean_v, std_v), vmin, vmax))
        ns = float(2*(sv - vmin)/(vmax - vmin) - 1)
        pn = pm.privatize(ns, np.random.default_rng(int(seed)+99))
        pv = float(np.clip((pn+1)/2*(vmax-vmin)+vmin, vmin, vmax))

        w1, w2, w3, w4, w5 = st.columns(5)
        with w1:
            st.markdown(f"""<div class='pipeline-card'>
            <div style='font-size:1.5em;'>{icon}</div>
            <div style='color:#4a9eff;font-weight:600;font-size:0.85em;'>TRUE VALUE</div>
            <div style='color:#e0e8ff;font-size:1.2em;margin:6px 0;'><b>{sv:.2f}</b></div>
            <div style='color:#7a8aaa;font-size:0.75em;'>{label}</div>
            </div>""", unsafe_allow_html=True)
        with w2:
            st.markdown("<div style='text-align:center;padding-top:50px;font-size:1.5em;color:#4a9eff;'>→</div>",
                        unsafe_allow_html=True)
        with w3:
            st.markdown(f"""<div class='pipeline-highlight'>
            <div style='font-size:1.5em;'>⚙️</div>
            <div style='color:#4a9eff;font-weight:600;font-size:0.85em;'>PM MECHANISM</div>
            <div style='color:#7abaff;font-size:0.75em;margin:4px 0;'>Normalized: {ns:.3f}<br>Private norm: {pn:.3f}</div>
            <div style='color:#ffd32a;font-size:0.75em;'>Piecewise sampling</div>
            </div>""", unsafe_allow_html=True)
        with w4:
            st.markdown("<div style='text-align:center;padding-top:50px;font-size:1.5em;color:#4a9eff;'>→</div>",
                        unsafe_allow_html=True)
        with w5:
            err = abs(sv-pv)
            st.markdown(f"""<div class='pipeline-card'>
            <div style='font-size:1.5em;'>☁️</div>
            <div style='color:#55efc4;font-weight:600;font-size:0.85em;'>PRIVATE OUTPUT</div>
            <div style='color:#e0e8ff;font-size:1.2em;margin:6px 0;'><b>{pv:.2f}</b></div>
            <div style='color:#{"55efc4" if err < 1.5 else "ff6b6b"};font-size:0.75em;'>Error: {err:.2f}</div>
            </div>""", unsafe_allow_html=True)

        # Plots
        st.markdown('<div class="section-header"><b>📊 Distribution Analysis</b></div>',
                    unsafe_allow_html=True)
        fig, axes = plt.subplots(1, 3, figsize=(16, 4), facecolor="#0f1117")
        for ax in axes:
            ax.set_facecolor("#1a1f35")
            for spine in ax.spines.values():
                spine.set_edgecolor("#2e3550")

        axes[0].hist(true_values, bins=25, color=COLORS["true"], alpha=0.75, label="True", density=True)
        axes[0].hist(noisy, bins=25, color=COLORS["ldp"], alpha=0.65, label="Privatized (LDP)", density=True)
        axes[0].set_title(f"{label} Distribution", color="#e0e8ff", fontsize=10, fontweight="bold")
        axes[0].set_xlabel(label, color="#7a8aaa"); axes[0].set_ylabel("Density", color="#7a8aaa")
        axes[0].tick_params(colors="#7a8aaa")
        axes[0].legend(facecolor="#1a1f35", labelcolor="#aabbd8", fontsize=8)

        idx = np.arange(min(80, n_samples))
        axes[1].scatter(idx, true_values[:len(idx)], color=COLORS["true"], s=12, alpha=0.8, label="True")
        axes[1].scatter(idx, noisy[:len(idx)], color=COLORS["ldp"], s=8, alpha=0.6, label="Privatized")
        axes[1].set_title("Sample-by-Sample Comparison", color="#e0e8ff", fontsize=10, fontweight="bold")
        axes[1].set_xlabel("Sample Index", color="#7a8aaa"); axes[1].set_ylabel(label, color="#7a8aaa")
        axes[1].tick_params(colors="#7a8aaa")
        axes[1].legend(facecolor="#1a1f35", labelcolor="#aabbd8", fontsize=8)

        eps_vals = np.linspace(0.1, 5.0, 25)
        nmaes = []
        tv2 = np.clip(rng.normal(mean_v, std_v, size=500), vmin, vmax)
        nv2, _, _ = PiecewiseMechanism.normalize(tv2, vmin, vmax)
        for e in eps_vals:
            pm2 = PiecewiseMechanism(epsilon=e)
            noisy2 = np.clip(PiecewiseMechanism.denormalize(pm2.privatize_batch(nv2, seed=99), vmin, vmax), vmin, vmax)
            nmaes.append(float(np.mean(np.abs(tv2-noisy2))) / (vmax-vmin) * 100)
        axes[2].plot(eps_vals, nmaes, color=COLORS["true"], linewidth=2)
        axes[2].axvline(epsilon, color=COLORS["ldp"], linestyle="--", linewidth=1.5, label=f"ε={epsilon}")
        axes[2].axhline(15, color=COLORS["accent"], linestyle=":", linewidth=1, label="15% target")
        axes[2].set_xlabel("ε", color="#7a8aaa"); axes[2].set_ylabel("Normalized MAE (%)", color="#7a8aaa")
        axes[2].set_title("nMAE vs ε", color="#e0e8ff", fontsize=10, fontweight="bold")
        axes[2].tick_params(colors="#7a8aaa")
        axes[2].legend(facecolor="#1a1f35", labelcolor="#aabbd8", fontsize=8)

        plt.tight_layout()
        st.pyplot(fig)
        plt.close()

        df_out = pd.DataFrame({"true_value": true_values, "private_value": noisy,
                               "absolute_error": np.abs(true_values-noisy)})
        buf = io.BytesIO()
        df_out.to_csv(buf, index=False)
        st.download_button("⬇️ Download Results CSV", buf.getvalue(),
                           "pm_results.csv", "text/csv")

    else:  # Categorical / RAPPOR
        st.markdown('<div class="section-header"><b>🏃 RAPPOR — Categorical Activity Labels</b></div>',
                    unsafe_allow_html=True)

        true_freqs_arr = rng.dirichlet(np.ones(len(ACTIVITIES)) * 2)
        true_labels    = rng.choice(ACTIVITIES, size=n_samples, p=true_freqs_arr)
        true_freqs     = {a: float((true_labels==a).mean()) for a in ACTIVITIES}

        rappor = RAPPOR(categories=ACTIVITIES, epsilon=epsilon)
        t0 = time.perf_counter()
        reports = rappor.privatize_batch(list(true_labels), seed=int(seed)+1)
        latency_ms = (time.perf_counter()-t0)/n_samples*1000
        est_freqs  = rappor.estimate_frequencies(reports)

        tvd = 0.5*sum(abs(true_freqs[c]-est_freqs.get(c,0)) for c in ACTIVITIES)
        true_top3 = sorted(ACTIVITIES, key=lambda a: true_freqs[a], reverse=True)[:3]
        est_top3  = sorted(ACTIVITIES, key=lambda a: est_freqs.get(a,0), reverse=True)[:3]
        top3_match = sum(a in est_top3 for a in true_top3)

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Total Variation Distance", f"{tvd:.4f}",
                  delta="✅ <0.25 good" if tvd < 0.25 else "⚠️ >0.25")
        m2.metric("Top-3 Category Match", f"{top3_match}/3")
        m3.metric("Latency (MacBook)", f"{latency_ms:.3f} ms")
        m4.metric("Latency (RPi4 est.)", f"{latency_ms*RPI4_SCALE:.2f} ms",
                  delta="✅ <10ms" if latency_ms*RPI4_SCALE < 10 else "⚠️")

        st.markdown('<div class="section-header"><b>🔍 Single Sample — RAPPOR Bit Vector</b></div>',
                    unsafe_allow_html=True)
        sample_cat = str(rng.choice(ACTIVITIES))
        priv_bits  = rappor.privatize(sample_cat, np.random.default_rng(int(seed)+99))

        w1, w2, w3, w4, w5 = st.columns(5)
        with w1:
            st.markdown(f"""<div class='pipeline-card'>
            <div style='font-size:1.5em;'>🏃</div>
            <div style='color:#4a9eff;font-weight:600;font-size:0.85em;'>TRUE ACTIVITY</div>
            <div style='color:#e0e8ff;font-size:0.9em;margin:6px 0;'><b>{sample_cat.replace("_"," ")}</b></div>
            <div style='color:#7a8aaa;font-size:0.75em;'>Categorical label</div>
            </div>""", unsafe_allow_html=True)
        with w2:
            st.markdown("<div style='text-align:center;padding-top:50px;font-size:1.5em;color:#4a9eff;'>→</div>",
                        unsafe_allow_html=True)
        with w3:
            st.markdown(f"""<div class='pipeline-highlight'>
            <div style='font-size:1.5em;'>🎭</div>
            <div style='color:#4a9eff;font-weight:600;font-size:0.85em;'>RAPPOR</div>
            <div style='color:#7abaff;font-size:0.75em;margin:4px 0;'>PRR + IRR phases<br>k={len(ACTIVITIES)} categories<br>ε={epsilon}</div>
            </div>""", unsafe_allow_html=True)
        with w4:
            st.markdown("<div style='text-align:center;padding-top:50px;font-size:1.5em;color:#4a9eff;'>→</div>",
                        unsafe_allow_html=True)
        with w5:
            bits_str = "".join(str(b) for b in priv_bits)
            st.markdown(f"""<div class='pipeline-card'>
            <div style='font-size:1.5em;'>🔢</div>
            <div style='color:#55efc4;font-weight:600;font-size:0.85em;'>BIT VECTOR</div>
            <div style='color:#e0e8ff;font-family:monospace;font-size:0.75em;margin:6px 0;word-break:break-all;'>{bits_str}</div>
            <div style='color:#7a8aaa;font-size:0.72em;'>Category hidden ✓</div>
            </div>""", unsafe_allow_html=True)

        st.markdown('<div class="section-header"><b>📊 True vs Estimated Activity Frequencies</b></div>',
                    unsafe_allow_html=True)
        fig, axes = plt.subplots(1, 2, figsize=(16, 5), facecolor="#0f1117")
        for ax in axes:
            ax.set_facecolor("#1a1f35")
            for spine in ax.spines.values():
                spine.set_edgecolor("#2e3550")

        x  = np.arange(len(ACTIVITIES))
        w  = 0.35
        act_labels = [a.replace("_", "\n") for a in ACTIVITIES]
        axes[0].bar(x-w/2, [true_freqs[a] for a in ACTIVITIES], w,
                    label="True", color=COLORS["true"], alpha=0.85)
        axes[0].bar(x+w/2, [est_freqs.get(a,0) for a in ACTIVITIES], w,
                    label="Estimated (RAPPOR)", color=COLORS["ldp"], alpha=0.85)
        axes[0].set_xticks(x); axes[0].set_xticklabels(act_labels, fontsize=7, color="#7a8aaa")
        axes[0].set_ylabel("Frequency", color="#7a8aaa")
        axes[0].set_title(f"Activity Frequency Estimation (ε={epsilon}, N={n_samples})",
                          color="#e0e8ff", fontsize=10, fontweight="bold")
        axes[0].tick_params(colors="#7a8aaa")
        axes[0].legend(facecolor="#1a1f35", labelcolor="#aabbd8", fontsize=9)

        # TVD vs epsilon
        tvds = []
        tl2  = rng.choice(ACTIVITIES, size=1000, p=true_freqs_arr)
        tf2  = {a: float((tl2==a).mean()) for a in ACTIVITIES}
        for e in EPSILONS:
            r2    = RAPPOR(categories=ACTIVITIES, epsilon=e)
            rep2  = r2.privatize_batch(list(tl2), seed=99)
            ef2   = r2.estimate_frequencies(rep2)
            tvds.append(0.5*sum(abs(tf2[c]-ef2.get(c,0)) for c in ACTIVITIES))
        bars = axes[1].bar(EPSILONS, tvds, color=[COLORS["ldp"] if e==epsilon else COLORS["true"]
                                                  for e in EPSILONS], alpha=0.85, width=0.3)
        axes[1].set_xlabel("ε", color="#7a8aaa"); axes[1].set_ylabel("TVD", color="#7a8aaa")
        axes[1].set_title("TVD vs ε (RAPPOR)", color="#e0e8ff", fontsize=10, fontweight="bold")
        axes[1].tick_params(colors="#7a8aaa")
        axes[1].axhline(0.25, color=COLORS["accent"], linestyle="--", linewidth=1, label="TVD=0.25 threshold")
        axes[1].legend(facecolor="#1a1f35", labelcolor="#aabbd8", fontsize=8)
        for bar, v in zip(bars, tvds):
            axes[1].text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.005,
                         f"{v:.3f}", ha="center", va="bottom", color="#aabbd8", fontsize=8)

        plt.tight_layout()
        st.pyplot(fig)
        plt.close()

        df_out = pd.DataFrame({"activity": ACTIVITIES,
                               "true_freq": [true_freqs[a] for a in ACTIVITIES],
                               "est_freq": [est_freqs.get(a,0) for a in ACTIVITIES]})
        buf = io.BytesIO()
        df_out.to_csv(buf, index=False)
        st.download_button("⬇️ Download Results CSV", buf.getvalue(),
                           "rappor_results.csv", "text/csv")

# ══════════════════════════════════════════════════════════════════════════════
# TAB 2 — ε SWEEP ANALYSIS
# ══════════════════════════════════════════════════════════════════════════════
with tab2:
    st.markdown('<div class="section-header"><b>📊 Full ε Sweep — Privacy-Utility Tradeoff Analysis</b></div>',
                unsafe_allow_html=True)
    st.markdown("""
    <div class='info-box'>
    Running all three LDP mechanisms across ε ∈ {0.1, 0.5, 1.0, 2.0, 5.0} with N=1,000 samples.
    Lower ε = stronger privacy guarantee but higher utility cost.
    </div>
    """, unsafe_allow_html=True)

    rng2  = np.random.default_rng(42)
    N_sw  = 1000

    # RR sweep
    bin_vals = rng2.binomial(1, 0.4, size=N_sw)
    rr_errs  = []
    for e in EPSILONS:
        r = RandomizedResponse(epsilon=e)
        nv = r.privatize_batch(bin_vals, seed=99)
        rr_errs.append(abs(float(bin_vals.mean()) - r.estimate_frequency(nv)))

    # PM sweep
    cont_vals = np.clip(rng2.normal(21.0, 2.0, size=N_sw), 15.0, 30.0)
    norm_c, _, _ = PiecewiseMechanism.normalize(cont_vals, 15.0, 30.0)
    pm_nmaes = []
    for e in EPSILONS:
        pm2  = PiecewiseMechanism(epsilon=e)
        noi  = np.clip(PiecewiseMechanism.denormalize(pm2.privatize_batch(norm_c, seed=99), 15.0, 30.0), 15.0, 30.0)
        pm_nmaes.append(float(np.mean(np.abs(cont_vals-noi))) / 15.0 * 100)

    # RAPPOR sweep
    cat_labels = rng2.choice(ACTIVITIES, size=N_sw)
    cat_freqs  = {a: float((cat_labels==a).mean()) for a in ACTIVITIES}
    rap_tvds   = []
    for e in EPSILONS:
        rap2   = RAPPOR(categories=ACTIVITIES, epsilon=e)
        rep2   = rap2.privatize_batch(list(cat_labels), seed=99)
        ef2    = rap2.estimate_frequencies(rep2)
        rap_tvds.append(0.5*sum(abs(cat_freqs[c]-ef2.get(c,0)) for c in ACTIVITIES))

    # Latency sweep (estimated)
    rr_lats, pm_lats, rap_lats = [], [], []
    for e in EPSILONS:
        r  = RandomizedResponse(epsilon=e)
        t0 = time.perf_counter(); r.privatize_batch(bin_vals, seed=99)
        rr_lats.append((time.perf_counter()-t0)/N_sw*1000*RPI4_SCALE)

        pm2 = PiecewiseMechanism(epsilon=e)
        t0  = time.perf_counter(); pm2.privatize_batch(norm_c, seed=99)
        pm_lats.append((time.perf_counter()-t0)/N_sw*1000*RPI4_SCALE)

        rap2 = RAPPOR(categories=ACTIVITIES, epsilon=e)
        t0   = time.perf_counter(); rap2.privatize_batch(list(cat_labels), seed=99)
        rap_lats.append((time.perf_counter()-t0)/N_sw*1000*RPI4_SCALE)

    fig, axes = plt.subplots(2, 2, figsize=(16, 10), facecolor="#0f1117")
    axes = axes.flatten()
    for ax in axes:
        ax.set_facecolor("#1a1f35")
        for spine in ax.spines.values():
            spine.set_edgecolor("#2e3550")
        ax.tick_params(colors="#7a8aaa")

    # Plot 1: RR frequency error
    axes[0].plot(EPSILONS, rr_errs, "o-", color=COLORS["true"], linewidth=2.5, markersize=8, label="RR")
    axes[0].set_xlabel("ε", color="#7a8aaa"); axes[0].set_ylabel("Frequency Error", color="#7a8aaa")
    axes[0].set_title("Randomized Response — Frequency Error vs ε", color="#e0e8ff", fontweight="bold")
    for x_, y_ in zip(EPSILONS, rr_errs):
        axes[0].annotate(f"{y_:.4f}", (x_, y_), textcoords="offset points",
                         xytext=(0, 8), ha="center", fontsize=8, color="#aabbd8")
    axes[0].legend(facecolor="#1a1f35", labelcolor="#aabbd8")

    # Plot 2: PM nMAE
    axes[1].plot(EPSILONS, pm_nmaes, "s-", color=COLORS["ldp"], linewidth=2.5, markersize=8, label="PM")
    axes[1].axhline(15, color=COLORS["accent"], linestyle="--", linewidth=1.2, label="15% target")
    axes[1].set_xlabel("ε", color="#7a8aaa"); axes[1].set_ylabel("Normalized MAE (%)", color="#7a8aaa")
    axes[1].set_title("Piecewise Mechanism — nMAE vs ε", color="#e0e8ff", fontweight="bold")
    for x_, y_ in zip(EPSILONS, pm_nmaes):
        axes[1].annotate(f"{y_:.1f}%", (x_, y_), textcoords="offset points",
                         xytext=(0, 8), ha="center", fontsize=8, color="#aabbd8")
    axes[1].legend(facecolor="#1a1f35", labelcolor="#aabbd8")

    # Plot 3: RAPPOR TVD
    axes[2].plot(EPSILONS, rap_tvds, "^-", color=COLORS["kanon"], linewidth=2.5, markersize=8, label="RAPPOR")
    axes[2].axhline(0.25, color=COLORS["accent"], linestyle="--", linewidth=1.2, label="TVD=0.25")
    axes[2].set_xlabel("ε", color="#7a8aaa"); axes[2].set_ylabel("Total Variation Distance", color="#7a8aaa")
    axes[2].set_title("RAPPOR — TVD vs ε", color="#e0e8ff", fontweight="bold")
    for x_, y_ in zip(EPSILONS, rap_tvds):
        axes[2].annotate(f"{y_:.3f}", (x_, y_), textcoords="offset points",
                         xytext=(0, 8), ha="center", fontsize=8, color="#aabbd8")
    axes[2].legend(facecolor="#1a1f35", labelcolor="#aabbd8")

    # Plot 4: Latency comparison
    x_ = np.arange(len(EPSILONS))
    w_ = 0.25
    axes[3].bar(x_-w_, rr_lats,  w_, label="RR",     color=COLORS["true"],  alpha=0.85)
    axes[3].bar(x_,    pm_lats,  w_, label="PM",     color=COLORS["ldp"],   alpha=0.85)
    axes[3].bar(x_+w_, rap_lats, w_, label="RAPPOR", color=COLORS["kanon"], alpha=0.85)
    axes[3].axhline(10, color=COLORS["accent"], linestyle="--", linewidth=1.2, label="10ms RPi4 target")
    axes[3].set_xticks(x_); axes[3].set_xticklabels([f"ε={e}" for e in EPSILONS], color="#7a8aaa", fontsize=8)
    axes[3].set_ylabel("Latency (ms) — RPi4 est.", color="#7a8aaa")
    axes[3].set_title("Latency vs ε (RPi4 Estimated)", color="#e0e8ff", fontweight="bold")
    axes[3].legend(facecolor="#1a1f35", labelcolor="#aabbd8", fontsize=8)

    plt.tight_layout(pad=2.0)
    st.pyplot(fig)
    plt.close()

    # Summary table
    st.markdown('<div class="section-header"><b>📋 Summary Table</b></div>', unsafe_allow_html=True)
    df_summary = pd.DataFrame({
        "ε": EPSILONS,
        "RR Freq. Error": [f"{v:.4f}" for v in rr_errs],
        "PM nMAE (%)": [f"{v:.1f}%" for v in pm_nmaes],
        "RAPPOR TVD": [f"{v:.4f}" for v in rap_tvds],
        "RR Lat. RPi4 (ms)": [f"{v:.3f}" for v in rr_lats],
        "PM Lat. RPi4 (ms)": [f"{v:.3f}" for v in pm_lats],
        "RAPPOR Lat. RPi4 (ms)": [f"{v:.3f}" for v in rap_lats],
    })
    st.dataframe(df_summary, use_container_width=True, hide_index=True)

    buf2 = io.BytesIO()
    df_summary.to_csv(buf2, index=False)
    st.download_button("⬇️ Download Summary Table CSV", buf2.getvalue(),
                       "epsilon_sweep_summary.csv", "text/csv")

# ══════════════════════════════════════════════════════════════════════════════
# TAB 3 — BASELINE COMPARISON
# ══════════════════════════════════════════════════════════════════════════════
with tab3:
    st.markdown('<div class="section-header"><b>⚖️ LDP vs Baseline Methods</b></div>',
                unsafe_allow_html=True)
    st.markdown("""
    <div class='info-box'>
    Comparing LDP (edge-deployed) against: Raw Sharing (no privacy), Centralized DP (server-side Laplace),
    and k-Anonymity (grouping). Evaluated at ε = 1.0 with N = 1,000 samples on temperature sensor data.
    </div>
    """, unsafe_allow_html=True)

    rng3 = np.random.default_rng(42)
    N_b  = 1000
    tv3  = np.clip(rng3.normal(21.0, 2.0, size=N_b), 15.0, 30.0)
    eps_b = 1.0
    sens  = 15.0  # sensitivity = vmax - vmin

    # Raw
    raw_mae = 0.0

    # LDP — Piecewise
    nv3, _, _ = PiecewiseMechanism.normalize(tv3, 15.0, 30.0)
    pm3  = PiecewiseMechanism(epsilon=eps_b)
    ldp_priv = np.clip(PiecewiseMechanism.denormalize(pm3.privatize_batch(nv3, seed=42), 15.0, 30.0), 15.0, 30.0)
    ldp_mae  = float(np.mean(np.abs(tv3 - ldp_priv)))

    # Centralized DP — Laplace
    cdp_noise = rng3.laplace(0, sens/eps_b, size=N_b)
    cdp_priv  = np.clip(tv3 + cdp_noise, 15.0, 30.0)
    cdp_mae   = float(np.mean(np.abs(tv3 - cdp_priv)))

    # k-Anonymity (k=5)
    k = 5
    n_bins  = max(1, N_b // k)
    bins    = np.linspace(15.0, 30.0, n_bins+1)
    bin_idx = np.digitize(tv3, bins) - 1
    bin_idx = np.clip(bin_idx, 0, n_bins-1)
    mid     = (bins[:-1] + bins[1:]) / 2
    kanon_priv = mid[bin_idx]
    kanon_mae  = float(np.mean(np.abs(tv3 - kanon_priv)))

    methods  = ["Raw Sharing\n(No Privacy)", "k-Anonymity\n(k=5)", "Centralized DP\n(Laplace ε=1)",
                "LDP\n(Piecewise ε=1)"]
    maes     = [raw_mae, kanon_mae, cdp_mae, ldp_mae]
    privacys = [0, 25, 60, 95]  # subjective privacy score
    bar_cols = [COLORS["raw"], COLORS["kanon"], COLORS["cdp"], COLORS["true"]]

    fig, axes = plt.subplots(1, 3, figsize=(17, 5), facecolor="#0f1117")
    for ax in axes:
        ax.set_facecolor("#1a1f35")
        for spine in ax.spines.values():
            spine.set_edgecolor("#2e3550")
        ax.tick_params(colors="#7a8aaa")

    bars1 = axes[0].bar(methods, maes, color=bar_cols, alpha=0.88, width=0.5)
    axes[0].set_ylabel("MAE (°C)", color="#7a8aaa")
    axes[0].set_title("Utility — Mean Absolute Error", color="#e0e8ff", fontweight="bold", fontsize=10)
    axes[0].tick_params(axis="x", labelsize=7)
    for b, v in zip(bars1, maes):
        axes[0].text(b.get_x()+b.get_width()/2, b.get_height()+0.02,
                     f"{v:.3f}", ha="center", va="bottom", color="#e0e8ff", fontsize=9, fontweight="bold")

    bars2 = axes[1].bar(methods, privacys, color=bar_cols, alpha=0.88, width=0.5)
    axes[1].set_ylabel("Privacy Score (0=none, 100=max)", color="#7a8aaa")
    axes[1].set_title("Privacy Protection Score", color="#e0e8ff", fontweight="bold", fontsize=10)
    axes[1].tick_params(axis="x", labelsize=7)
    axes[1].set_ylim(0, 115)
    for b, v in zip(bars2, privacys):
        axes[1].text(b.get_x()+b.get_width()/2, v+2,
                     f"{v}", ha="center", va="bottom", color="#e0e8ff", fontsize=10, fontweight="bold")

    # Scatter: utility vs privacy
    axes[2].scatter(privacys, maes, s=160, c=bar_cols, zorder=5, edgecolors="#e0e8ff", linewidth=0.8)
    for i, m in enumerate(methods):
        axes[2].annotate(m.replace("\n", " "), (privacys[i], maes[i]),
                         xytext=(6, 4), textcoords="offset points", color="#aabbd8", fontsize=7.5)
    axes[2].set_xlabel("Privacy Score →", color="#7a8aaa")
    axes[2].set_ylabel("MAE (lower = better utility) →", color="#7a8aaa")
    axes[2].set_title("Privacy-Utility Tradeoff Space", color="#e0e8ff", fontweight="bold", fontsize=10)

    plt.tight_layout(pad=2.0)
    st.pyplot(fig)
    plt.close()

    # Comparison table
    st.markdown('<div class="section-header"><b>📋 Method Comparison Table</b></div>', unsafe_allow_html=True)
    comp_df = pd.DataFrame({
        "Method":          ["Raw Sharing", "k-Anonymity (k=5)", "Centralized DP (ε=1)", "LDP — PM (ε=1)"],
        "Privacy Model":   ["None", "k-Anonymity", "ε-DP (server)", "ε-LDP (on-device)"],
        "Edge Deploy":     ["✅", "❌", "❌", "✅"],
        "Formal Guarantee":["❌", "Partial", "✅", "✅"],
        "MAE (°C)":        [f"{raw_mae:.3f}", f"{kanon_mae:.3f}", f"{cdp_mae:.3f}", f"{ldp_mae:.3f}"],
        "Trusts Server?":  ["Yes", "Yes", "Yes", "No ✓"],
    })
    st.dataframe(comp_df, use_container_width=True, hide_index=True)

# ══════════════════════════════════════════════════════════════════════════════
# TAB 4 — THEORY & FORMULAS
# ══════════════════════════════════════════════════════════════════════════════
with tab4:
    st.markdown('<div class="section-header"><b>📐 Mathematical Foundations of LDP</b></div>',
                unsafe_allow_html=True)

    st.markdown("""
    <div class='info-box'>
    Local Differential Privacy (LDP) provides a formal, mathematically rigorous privacy guarantee.
    Unlike centralized DP, perturbation happens <b>on the device</b> — the server never sees raw data.
    </div>
    """, unsafe_allow_html=True)

    t4_col1, t4_col2 = st.columns(2)

    with t4_col1:
        st.markdown("#### 🔵 Definition — ε-Local Differential Privacy")
        st.markdown("""
        <div class='formula-box'>
        A randomized mechanism M satisfies ε-LDP if for all<br>
        pairs of inputs x, x' and all outputs y:<br><br>
        &nbsp;&nbsp;&nbsp;Pr[M(x) = y] ≤ e^ε · Pr[M(x') = y]<br><br>
        ε → 0 : maximum privacy (outputs independent of input)<br>
        ε → ∞ : no privacy (output reveals input exactly)
        </div>
        """, unsafe_allow_html=True)

        st.markdown("#### 🟡 Randomized Response (Warner, 1965)")
        st.markdown(f"""
        <div class='formula-box'>
        For binary input x ∈ {{0,1}}:<br><br>
        &nbsp;&nbsp;Keep probability:  p = e^ε / (e^ε + 1)<br>
        &nbsp;&nbsp;Flip probability:  q = 1 / (e^ε + 1)<br><br>
        &nbsp;&nbsp;At ε = {epsilon}:<br>
        &nbsp;&nbsp;&nbsp;&nbsp;p = {np.exp(epsilon)/(np.exp(epsilon)+1):.4f}<br>
        &nbsp;&nbsp;&nbsp;&nbsp;q = {1/(np.exp(epsilon)+1):.4f}<br><br>
        Frequency unbiasing:<br>
        &nbsp;&nbsp;p̂ = (mean(noisy) - q) / (p - q)
        </div>
        """, unsafe_allow_html=True)

        st.markdown("#### 🟠 Piecewise Mechanism (Wang et al., ICDE 2019)")
        C = (np.exp(epsilon/2)+1)/(np.exp(epsilon/2)-1) if epsilon > 0 else float("inf")
        p_c = (np.exp(epsilon/2)-1)/(2*np.exp(epsilon/2)+2) if epsilon > 0 else 0
        st.markdown(f"""
        <div class='formula-box'>
        For normalized input v ∈ [-1, 1]:<br><br>
        &nbsp;&nbsp;C(ε) = (e^(ε/2) + 1) / (e^(ε/2) - 1)<br>
        &nbsp;&nbsp;At ε={epsilon}: C = {C:.3f}<br><br>
        &nbsp;&nbsp;With prob p = (e^(ε/2) - 1) / (2e^(ε/2) + 2) = {p_c:.4f}:<br>
        &nbsp;&nbsp;&nbsp;&nbsp;sample uniformly from [l(v), r(v)]<br>
        &nbsp;&nbsp;Otherwise: sample from tails<br><br>
        Output range: [-(C+1)/2, (C+1)/2]<br>
        MSE: O(e^ε / (e^ε - 1)^2)  — optimal for continuous LDP
        </div>
        """, unsafe_allow_html=True)

    with t4_col2:
        st.markdown("#### 🟢 RAPPOR (Erlingsson et al., CCS 2014)")
        st.markdown(f"""
        <div class='formula-box'>
        Two-phase randomization for categorical data:<br><br>
        Phase 1 — Permanent Randomized Response (PRR):<br>
        &nbsp;&nbsp;f = 1 / (e^(ε/2) + 1)<br>
        &nbsp;&nbsp;For each bit b in one-hot(category):<br>
        &nbsp;&nbsp;&nbsp;&nbsp;B'[i] = b  with prob 1-f<br>
        &nbsp;&nbsp;&nbsp;&nbsp;B'[i] = 1  with prob f/2<br>
        &nbsp;&nbsp;&nbsp;&nbsp;B'[i] = 0  with prob f/2<br><br>
        Phase 2 — Instantaneous Randomized Response (IRR):<br>
        &nbsp;&nbsp;p = e^(ε/2) / (e^(ε/2) + 1)<br>
        &nbsp;&nbsp;Report each bit of B' with prob p, flip with 1-p<br><br>
        At ε={epsilon}: f = {1/(np.exp(epsilon/2)+1):.4f},<br>
        &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;p = {np.exp(epsilon/2)/(np.exp(epsilon/2)+1):.4f}
        </div>
        """, unsafe_allow_html=True)

        st.markdown("#### 📏 Evaluation Metrics")
        st.markdown("""
        <div class='formula-box'>
        <b>Randomized Response:</b><br>
        &nbsp;&nbsp;Frequency Error = |p_true - p_estimated|<br><br>
        <b>Piecewise Mechanism:</b><br>
        &nbsp;&nbsp;MAE = (1/N) · Σ|x_i - x̃_i|<br>
        &nbsp;&nbsp;nMAE = MAE / (x_max - x_min) × 100%<br><br>
        <b>RAPPOR:</b><br>
        &nbsp;&nbsp;TVD = (1/2) · Σ|f_true(c) - f_est(c)|<br>
        &nbsp;&nbsp;Top-3 Rank Match (population estimator)<br><br>
        <b>All mechanisms:</b><br>
        &nbsp;&nbsp;Latency (ms/sample) — MacBook + RPi4×9<br>
        &nbsp;&nbsp;Comm. overhead vs raw transmission
        </div>
        """, unsafe_allow_html=True)

        st.markdown("#### 🎯 Threat Model")
        st.markdown("""
        <div class='formula-box'>
        Adversary: Honest-but-Curious Cloud Aggregator<br><br>
        Capabilities:<br>
        &nbsp;&nbsp;✓ Full access to transmitted data<br>
        &nbsp;&nbsp;✓ Can run arbitrary analysis<br>
        &nbsp;&nbsp;✓ Colludes with other aggregators<br><br>
        Cannot:<br>
        &nbsp;&nbsp;✗ Access on-device computation<br>
        &nbsp;&nbsp;✗ See pre-perturbation values<br>
        &nbsp;&nbsp;✗ Distinguish outputs for diff. inputs<br>
        &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;(bounded by e^ε factor)
        </div>
        """, unsafe_allow_html=True)

# ── Footer ────────────────────────────────────────────────────────────────────
st.divider()
st.markdown("""
<div style='text-align:center;color:#3a4a6a;font-size:0.8em;padding:10px;'>
Privacy-Preserving Data Sharing for Smart Home IoT Devices Using Local Differential Privacy at the Edge<br>
Masters Project &nbsp;·&nbsp; Mechanisms: Randomized Response · Piecewise · RAPPOR
</div>
""", unsafe_allow_html=True)

with tab5:
    from demo_tab_correlation import render_correlation_tab
    render_correlation_tab()
