# 🏠 Privacy-Preserving Smart Home IoT with Local Differential Privacy

**Scramble your sensor data on the device, before it ever reaches the cloud.**

A Master's project by **Vagdevi Vuppala**, Georgia State University.

---

## 📖 The Idea

Smart homes collect a lot: when you wake up, when you leave, which rooms you use. That data makes homes convenient, but it also lets anyone who sees it learn your daily routine.

This project adds a **privacy filter on the device itself**. Each sensor reading is randomly perturbed *before* it is sent anywhere, so the cloud only receives a noisy version. The noise is calibrated so that:

- the cloud can still learn **useful patterns** (for example, "most homes are active in the evening")
- the cloud **cannot tell what any single home actually did**

This technique is called **Local Differential Privacy (LDP)**. A privacy dial, **ε (epsilon)**, controls the balance: lower ε means more privacy and noisier data, higher ε means less privacy and more accurate data.

## ✨ What's Inside

- Three LDP mechanisms, each matched to a type of sensor
- A simulated smart home dataset (CASAS-style)
- Experiments across ε values from 0.1 to 5.0
- Comparison with raw sharing, centralized DP and k-anonymity
- A cross-sensor leakage study
- An interactive **Streamlit demo** you can try in your browser

## 🚀 Quick Start

```bash
# 1. Clone the repo
git clone https://github.com/vagdevi06/ldp-smart-home.git
cd ldp-smart-home

# 2. Install dependencies
python3 -m pip install -r requirements.txt

# 3. Launch the demo
streamlit run demo.py
```

The app opens at **http://localhost:8501**.

<details>
<summary>Troubleshooting</summary>

- **`streamlit: command not found`** → run `python3 -m streamlit run demo.py`
- **"externally-managed-environment" error on install** → use a virtual environment:
  ```bash
  python3 -m venv .venv
  source .venv/bin/activate      # Windows: .venv\Scripts\activate
  pip install -r requirements.txt
  ```
- **Deprecation warnings about `use_container_width`** → harmless; they come from a newer Streamlit version.

</details>

## 🖥️ Interactive Demo

The demo has five tabs:

| Tab | What you can do |
|---|---|
| 🔍 **Live Demo** | Apply a mechanism to one sensor reading and drag the ε slider to watch the output change |
| 📊 **ε Sweep Analysis** | See how error changes as privacy gets weaker or stronger |
| ⚖️ **Baseline Comparison** | Compare LDP against raw sharing, centralized DP and k-anonymity |
| 📐 **Theory & Formulas** | Read the definitions, formulas and pseudocode |
| 🔗 **Cross-Sensor Leakage** | Explore correlation heatmaps and mutual information before and after LDP |

## 🧰 The Three Mechanisms

| Sensor type | Examples | Mechanism | Plain-English version |
|---|---|---|---|
| Yes/No | Motion, door open/closed | **Randomized Response** | Like a coin flip: usually tell the truth, sometimes flip the answer |
| Numeric | Temperature, humidity | **Piecewise Mechanism** | Add carefully shaped random noise to the number |
| Category | Activity labels (sleeping, cooking...) | **RAPPOR** | Two layers of randomization, the same idea Google uses in Chrome |

All three satisfy the formal ε-LDP guarantee:

```
Pr[M(x) = y] ≤ e^ε · Pr[M(x') = y]   for all inputs x, x' and all outputs y
```

In words: whatever the output is, it is almost equally likely no matter what the true input was. ε sets how "almost".

## 🏗️ How It Works

```
IoT Sensors  ──►  LDP Layer  ──►  Edge Gateway  ──►  Cloud
                  (adds noise)    (Raspberry Pi 4)    (never sees raw data)
```

The cloud is treated as **honest-but-curious**: it follows the rules but tries to learn as much as it can. Because noise is added on the device, privacy holds even if the cloud is fully compromised.

## 📈 Results at a Glance

Measured at ε = 1.0 unless noted.

| Mechanism | Result | Est. latency on Raspberry Pi 4 |
|---|---|---|
| Randomized Response | 0.0133 frequency error (0.0011 at ε = 5.0), no extra data size | 0.43 ms |
| Piecewise Mechanism | 40.73% MAE at ε = 1.0, falling to 4.83% at ε = 5.0 | 0.49 ms |
| RAPPOR | 5.15% per-category error, correctly ranks the top 3 activities | 0.74 ms |

**Takeaways**

- ✅ All three mechanisms run far below the 10 ms real-time target.
- ✅ Randomized Response is nearly lossless for binary sensors.
- 💡 For temperature and humidity, use a higher ε (around 3 to 4) to keep error low.
- 🔒 At ε = 1.0, the statistical link between sensors almost disappears: mutual information drops by **98.8% to 99.8%**, so combining several sensors does not reveal much more than each one alone.

> Raspberry Pi latencies are estimates scaled from laptop measurements, not measurements on physical Pi hardware.

## 🗂️ Dataset

Real smart home datasets such as CASAS need institutional access and can contain personal information. This project uses a **simulator** that mimics their statistics with time-of-day aware behavior.

- 63,637 simulated sensor events
- 392 activity segments
- Binary, continuous and categorical sensors

## 📁 Project Structure

```
ldp-smart-home/
├── demo.py                   # Streamlit app (entry point)
├── demo_tab_correlation.py   # Cross-sensor leakage tab of the demo
├── correlation_analysis.py   # Correlation and mutual information analysis
├── generate_report.py        # Generates the results report
├── requirements.txt          # Python dependencies
├── mechanisms/               # LDP mechanisms (Randomized Response, Piecewise, RAPPOR)
├── baselines/                # Baseline approaches for comparison
├── data/                     # Simulated smart home data
├── experiments/              # Experiment scripts (ε sweeps, latency)
├── evaluation/               # Utility and error metrics
├── results/                  # Saved experiment outputs
└── tests/                    # Tests
```

## 🔭 Limitations and Next Steps

- Latency is estimated rather than measured on a real Raspberry Pi 4
- The dataset is simulated, not from a real household
- Sensors are privatized independently, so their privacy budgets add up
- ε is fixed rather than adapted per sensor

**Ideas for future work:** test on real Pi hardware, use the real CASAS dataset, tighter privacy accounting (Rényi DP), adaptive ε per sensor, and federated learning across homes.

## 📚 References

1. S. L. Warner, "Randomized response: A survey technique for eliminating evasive answer bias," *J. Am. Stat. Assoc.*, 1965.
2. Ú. Erlingsson, V. Pihur, A. Korolova, "RAPPOR: Randomized aggregatable privacy-preserving ordinal response," *ACM CCS*, 2014.
3. T. Wang, J. Blocki, N. Li, S. Jha, "Locally differentially private protocols for frequency estimation," *USENIX Security*, 2017.
4. C. Dwork, F. McSherry, K. Nissim, A. Smith, "Calibrating noise to sensitivity in private data analysis," *TCC*, 2006.
5. D. J. Cook, N. C. Krishnan, P. Rashidi, "Activity discovery and activity recognition: A new partnership," *IEEE Trans. Cybern.*, 2013.
