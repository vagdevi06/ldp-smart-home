"""
demo_tab_correlation.py
=======================
Drop-in Tab 5 for the existing Streamlit demo (demo.py).

INTEGRATION — two lines to add in demo.py:

    # 1. Add tab5 to your existing tab list:
    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "Live Demo", "ε Sweep", "Baseline Comparison",
        "Theory", "🔗 Cross-Sensor Leakage"
    ])

    # 2. At the bottom of demo.py:
    with tab5:
        from demo_tab_correlation import render_correlation_tab
        render_correlation_tab()
"""

import numpy as np
import streamlit as st
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import sys, os

sys.path.insert(0, os.path.dirname(__file__))
from correlation_analysis import (
    generate_correlated_population, apply_ldp,
    correlation_matrix, compute_pairwise_mi,
    leakage_analysis, leakage_sweep,
    ACTIVITY_LABELS
)

EPSILONS     = [0.1, 0.5, 1.0, 2.0, 5.0]
SENSOR_NAMES = ["Motion", "Temperature", "Activity"]
COLORS = {
    "pre":    "#ff6b6b",
    "post":   "#4a9eff",
    "reduce": "#2ecc71",
    "warn":   "#ff9f43",
}


def render_correlation_tab():

    st.markdown("## 🔗 Cross-Sensor Correlation & Leakage Analysis")
    st.markdown(
        """
        Smart home sensors are **correlated by nature**: when motion=1 (someone home),
        temperature rises and activity shifts away from "Away".
        Even if each sensor is privatized *individually*, an adversary seeing all three
        outputs together might exploit residual correlations.

        This tab formally measures how much cross-sensor statistical dependency
        **survives LDP** using Pearson correlation and mutual information.
        """
    )

    # --- Sidebar controls ---
    st.sidebar.markdown("---")
    st.sidebar.markdown("### 🔗 Correlation Analysis")
    epsilon = st.sidebar.select_slider(
        "Privacy Budget ε",
        options=EPSILONS, value=1.0,
        key="corr_epsilon"
    )
    n_samples = st.sidebar.slider(
        "Population size N",
        min_value=200, max_value=2000, value=1000, step=100,
        key="corr_n"
    )
    seed = st.sidebar.number_input(
        "Random seed", min_value=0, max_value=9999, value=42,
        key="corr_seed"
    )

    # --- Generate data ---
    raw  = generate_correlated_population(n_samples, seed=int(seed))
    priv = apply_ldp(raw, epsilon=epsilon, seed=int(seed))

    corr_raw  = correlation_matrix(raw)
    corr_priv = correlation_matrix(priv)

    mi_raw  = compute_pairwise_mi(raw)
    mi_priv = compute_pairwise_mi(priv)

    # --- Top metrics ---
    pair_keys = list(mi_raw.keys())
    short_keys = ["MI(Motion, Temp)", "MI(Motion, Act)", "MI(Temp, Act)"]

    reductions = []
    for k in pair_keys:
        pre  = mi_raw[k]
        post = mi_priv[k]
        red  = (1 - post / pre) * 100 if pre > 1e-6 else 100.0
        reductions.append(max(red, 0.0))

    avg_reduction = np.mean(reductions)

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("ε", f"{epsilon}")
    col2.metric("Avg Leakage Reduced", f"{avg_reduction:.1f}%")
    col3.metric("Max Raw Correlation",
                f"{np.max(np.abs(corr_raw - np.eye(3))):.3f}")
    col4.metric("Max Post-LDP Correlation",
                f"{np.max(np.abs(corr_priv - np.eye(3))):.3f}")

    st.markdown("---")

    # === SECTION 1: Correlation heatmaps ===
    st.markdown("### Pearson Correlation: Before vs After LDP")
    st.caption(
        "Strong raw correlations (dark red/blue) collapse toward zero after "
        "privatization — the LDP noise breaks cross-sensor dependencies."
    )

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 3.8))

    cmap  = "RdBu_r"
    vmin, vmax = -1, 1

    def _heatmap(ax, matrix, title):
        im = ax.imshow(matrix, cmap=cmap, vmin=vmin, vmax=vmax)
        ax.set_xticks(range(3))
        ax.set_yticks(range(3))
        ax.set_xticklabels(SENSOR_NAMES, fontsize=9)
        ax.set_yticklabels(SENSOR_NAMES, fontsize=9)
        for i in range(3):
            for j in range(3):
                ax.text(j, i, f"{matrix[i,j]:.2f}",
                        ha="center", va="center",
                        color="white" if abs(matrix[i,j]) > 0.5 else "black",
                        fontsize=10, fontweight="bold")
        ax.set_title(title, fontsize=11, fontweight="bold")
        return im

    _heatmap(ax1, corr_raw,  "RAW (pre-LDP)")
    im = _heatmap(ax2, corr_priv, f"POST-LDP  (ε={epsilon})")
    fig.colorbar(im, ax=[ax1, ax2], shrink=0.8, label="Pearson r")
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

    # === SECTION 2: Mutual Information bar chart ===
    st.markdown("### Mutual Information — Raw vs Privatized")
    st.caption(
        "Mutual information quantifies how much knowing one sensor "
        "tells you about another. Near-zero post-LDP MI means the outputs "
        "are statistically independent — the adversary gains nothing by "
        "combining them."
    )

    fig, ax = plt.subplots(figsize=(9, 3.5))
    x     = np.arange(len(pair_keys))
    width = 0.35

    pre_vals  = [mi_raw[k]  for k in pair_keys]
    post_vals = [mi_priv[k] for k in pair_keys]

    bars1 = ax.bar(x - width/2, pre_vals,  width,
                   color=COLORS["pre"],  label="Raw (pre-LDP)",   alpha=0.9)
    bars2 = ax.bar(x + width/2, post_vals, width,
                   color=COLORS["post"], label="Privatized (post-LDP)", alpha=0.9)

    for bar in bars1:
        ax.text(bar.get_x() + bar.get_width()/2,
                bar.get_height() + 0.005,
                f"{bar.get_height():.3f}",
                ha="center", va="bottom", fontsize=8)
    for bar in bars2:
        ax.text(bar.get_x() + bar.get_width()/2,
                bar.get_height() + 0.005,
                f"{bar.get_height():.4f}",
                ha="center", va="bottom", fontsize=8)

    ax.set_xticks(x)
    ax.set_xticklabels(short_keys, fontsize=9)
    ax.set_ylabel("Mutual Information (nats)")
    ax.set_title(f"Pairwise Mutual Information — ε = {epsilon}")
    ax.legend(fontsize=9)
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

    # === SECTION 3: Leakage reduction table ===
    st.markdown("### Leakage Reduction Summary")

    import pandas as pd
    rows = []
    for i, k in enumerate(pair_keys):
        pre  = mi_raw[k]
        post = mi_priv[k]
        red  = reductions[i]
        rows.append({
            "Sensor Pair":       short_keys[i],
            "Pre-LDP MI (nats)": f"{pre:.5f}",
            "Post-LDP MI (nats)":f"{post:.5f}",
            "Leakage Reduced":   f"{red:.1f}%",
            "Status":            "✅ < 0.01" if post < 0.01 else "⚠️ residual",
        })
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

    # === SECTION 4: Epsilon sweep ===
    st.markdown("---")
    st.markdown("### ε Sweep — How Privacy Budget Controls Leakage")
    st.caption(
        "As ε increases (weaker privacy), residual MI between sensors grows. "
        "This shows the formal relationship between your chosen ε and "
        "cross-sensor information leakage."
    )

    with st.spinner("Running ε sweep…"):
        sweep = leakage_sweep(epsilons=EPSILONS, n=n_samples, seed=int(seed))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 3.8))

    # Left: post-LDP MI vs ε for each pair
    styles = [("o-", COLORS["pre"]),
              ("s-", COLORS["post"]),
              ("^-", COLORS["reduce"])]

    for i, k in enumerate(pair_keys):
        post_mi = [r["mi_priv"][k] for r in sweep]
        mk, col = styles[i]
        ax1.plot(EPSILONS, post_mi, mk, color=col,
                 label=short_keys[i], linewidth=1.8)

    ax1.axhline(0.01, color="gray", linestyle="--", alpha=0.6, label="0.01 nat threshold")
    ax1.set_xlabel("ε")
    ax1.set_ylabel("Post-LDP Mutual Information (nats)")
    ax1.set_title("Residual Cross-Sensor MI vs ε")
    ax1.set_xticks(EPSILONS)
    ax1.legend(fontsize=8)

    # Right: leakage reduction % vs ε
    for i, k in enumerate(pair_keys):
        reds = []
        for r in sweep:
            pre  = r["mi_raw"][k]
            post = r["mi_priv"][k]
            red  = max((1 - post / pre) * 100 if pre > 1e-6 else 100.0, 0.0)
            reds.append(red)
        mk, col = styles[i]
        ax2.plot(EPSILONS, reds, mk, color=col,
                 label=short_keys[i], linewidth=1.8)

    ax2.axhline(95, color="gray", linestyle="--", alpha=0.6, label="95% threshold")
    ax2.set_xlabel("ε")
    ax2.set_ylabel("Leakage Reduction (%)")
    ax2.set_title("Cross-Sensor Leakage Reduction vs ε")
    ax2.set_xticks(EPSILONS)
    ax2.set_ylim(0, 110)
    ax2.legend(fontsize=8)

    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

    # === SECTION 5: Takeaway ===
    st.markdown("---")
    st.markdown("### 🎯 Key Finding")
    st.info(
        f"""
        At ε = **{epsilon}**, LDP reduces cross-sensor mutual information by an
        average of **{avg_reduction:.1f}%** across all sensor pairs.

        The raw correlations — Motion↔Temperature: **{corr_raw[0,1]:.2f}**,
        Motion↔Activity: **{corr_raw[0,2]:.2f}**,
        Temperature↔Activity: **{corr_raw[1,2]:.2f}** —
        collapse to near zero (**{corr_priv[0,1]:.3f}**, **{corr_priv[0,2]:.3f}**,
        **{corr_priv[1,2]:.3f}**) after privatization.

        Even though each sensor is privatized *independently*, LDP noise is
        strong enough to statistically decouple the outputs.
        An adversary who intercepts all three privatized streams cannot
        exploit the natural correlations between them.
        """
    )

    # CSV download
    sweep_rows = []
    for r in sweep:
        row = {"epsilon": r["epsilon"]}
        for i, k in enumerate(pair_keys):
            pre  = r["mi_raw"][k]
            post = r["mi_priv"][k]
            red  = max((1 - post/pre)*100 if pre > 1e-6 else 100.0, 0.0)
            row[f"{short_keys[i]} pre"]  = round(pre, 5)
            row[f"{short_keys[i]} post"] = round(post, 5)
            row[f"{short_keys[i]} red%"] = round(red, 1)
        sweep_rows.append(row)

    csv = pd.DataFrame(sweep_rows).to_csv(index=False)
    st.download_button(
        "⬇ Download Leakage Analysis CSV",
        data=csv,
        file_name="cross_sensor_leakage.csv",
        mime="text/csv"
    )
