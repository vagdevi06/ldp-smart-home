"""
generate_report.py
==================
Generates the full project report as a Word document.

Usage:
    python generate_report.py
"""

import os
from docx import Document
from docx.shared import Pt, RGBColor, Inches
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT

RESULTS = "results"

def add_heading(doc, text, level=1):
    h = doc.add_heading(text, level=level)
    h.alignment = WD_ALIGN_PARAGRAPH.LEFT
    return h

def add_body(doc, text):
    p = doc.add_paragraph(text)
    p.paragraph_format.space_after = Pt(8)
    return p

def add_table(doc, headers, rows):
    table = doc.add_table(rows=1+len(rows), cols=len(headers))
    table.style = "Table Grid"
    table.alignment = WD_TABLE_ALIGNMENT.CENTER

    # Header row
    for i, h in enumerate(headers):
        cell = table.rows[0].cells[i]
        cell.text = h
        run = cell.paragraphs[0].runs[0]
        run.bold = True
        run.font.size = Pt(9)
        cell.paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.CENTER

    # Data rows
    for ri, row in enumerate(rows):
        for ci, val in enumerate(row):
            cell = table.rows[ri+1].cells[ci]
            cell.text = str(val)
            cell.paragraphs[0].runs[0].font.size = Pt(9)
            cell.paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.CENTER

    doc.add_paragraph()
    return table

def build_report():
    doc = Document()

    # ── Title ─────────────────────────────────────────────────────────────────
    title = doc.add_heading("Privacy-Preserving Data Sharing for Smart Home IoT Devices Using Local Differential Privacy at the Edge", 0)
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER

    sub = doc.add_paragraph("Masters Project Report  |  October 2026")
    sub.alignment = WD_ALIGN_PARAGRAPH.CENTER
    sub.paragraph_format.space_after = Pt(20)

    doc.add_page_break()

    # ── 1. Abstract ───────────────────────────────────────────────────────────
    add_heading(doc, "1. Abstract")
    add_body(doc,
        "Smart home IoT devices such as smart speakers, thermostats, motion sensors, and health "
        "monitors continuously collect sensitive user data including behavioral patterns, location, "
        "and physiological metrics. This data is routinely transmitted to cloud servers for "
        "processing, exposing it to honest-but-curious cloud providers and potential network-level "
        "adversaries. Existing privacy solutions either rely on heavy cryptographic overhead "
        "incompatible with resource-constrained edge devices, or sacrifice too much data utility "
        "to remain practical."
    )
    add_body(doc,
        "This project proposes and implements a Local Differential Privacy (LDP) framework deployed "
        "at the edge layer of smart home IoT systems. Unlike centralized differential privacy, LDP "
        "perturbs data on-device before any transmission, ensuring that even the cloud server "
        "receives only privacy-guaranteed outputs. Three LDP mechanisms are implemented and "
        "evaluated: Randomized Response for binary sensor states, the Piecewise Mechanism for "
        "continuous readings, and RAPPOR for frequency estimation over categorical device usage "
        "patterns. The privacy budget epsilon is swept across values 0.1 to 5.0 to systematically "
        "characterize the privacy-utility tradeoff for each mechanism."
    )

    # ── 2. Introduction ───────────────────────────────────────────────────────
    add_heading(doc, "2. Introduction")
    add_body(doc,
        "The proliferation of smart home IoT devices has created an unprecedented scale of "
        "sensitive personal data collection. Motion sensors track occupancy patterns, thermostats "
        "reveal sleep schedules, and health monitors capture physiological metrics — all transmitted "
        "continuously to cloud infrastructure. This creates a significant privacy risk: cloud "
        "providers with full access to raw sensor streams can infer deeply personal behavioral "
        "patterns even without explicit intent."
    )
    add_body(doc,
        "Local Differential Privacy (LDP) addresses this by providing a mathematical privacy "
        "guarantee at the data source. Each device independently perturbs its output before "
        "transmission, ensuring the cloud server receives only epsilon-differentially private "
        "outputs by construction. This eliminates the need for a trusted server curator — "
        "privacy holds even if the cloud is fully compromised."
    )
    add_body(doc,
        "This project makes the following contributions: (1) implementation of three LDP mechanisms "
        "from published research papers, (2) a realistic CASAS-style smart home dataset simulator, "
        "(3) a full evaluation pipeline measuring privacy, utility, latency, and communication "
        "overhead, (4) comparison against three baselines including raw sharing, centralized DP, "
        "and k-Anonymity, and (5) an interactive demo application."
    )

    # ── 3. Related Work ───────────────────────────────────────────────────────
    add_heading(doc, "3. Related Work")
    add_body(doc,
        "Warner (1965) introduced Randomized Response as a technique for privacy-preserving survey "
        "responses. Dwork et al. (2006) formalized Differential Privacy, providing the theoretical "
        "foundation for all modern privacy mechanisms. Kasiviswanathan et al. (2011) extended this "
        "to the local model, where each user privatizes their own data."
    )
    add_body(doc,
        "Erlingsson et al. (2014) introduced RAPPOR, deployed by Google in Chrome for collecting "
        "browser statistics at scale under LDP. Wang et al. (2019) proposed the Piecewise Mechanism "
        "for continuous data, which achieves lower expected squared error than the Laplace and Duchi "
        "mechanisms. Cook et al. (2013) introduced the CASAS smart home activity dataset used as "
        "the evaluation benchmark in this project."
    )
    add_body(doc,
        "Prior work on IoT privacy has largely focused on cryptographic approaches such as "
        "Homomorphic Encryption and Secure Multi-Party Computation. While providing strong "
        "guarantees, these approaches carry prohibitive compute overhead for resource-constrained "
        "edge hardware. This project fills the gap by deploying lightweight LDP mechanisms that "
        "are compatible with commodity smart home edge hardware."
    )

    # ── 4. Methodology ────────────────────────────────────────────────────────
    add_heading(doc, "4. Methodology")

    add_heading(doc, "4.1 System Architecture", level=2)
    add_body(doc,
        "The framework is structured as a layered edge-cloud pipeline. Raw sensor readings are "
        "generated at physical or simulated IoT devices. The LDP Mechanism Layer applies "
        "per-sample perturbation on-device before any network transmission. The Raspberry Pi 4 "
        "acts as the edge gateway, forwarding epsilon-private outputs to the cloud. The cloud "
        "aggregator is treated as the honest-but-curious adversary."
    )

    add_heading(doc, "4.2 Threat Model", level=2)
    add_body(doc,
        "The threat model targets an honest-but-curious cloud aggregator with full access to all "
        "transmitted data. The aggregator follows the protocol correctly but attempts to infer "
        "sensitive attributes from the data it receives. LDP eliminates the server trust "
        "assumption — privacy holds even if the cloud is fully compromised, since raw data "
        "never leaves the device."
    )

    add_heading(doc, "4.3 LDP Mechanisms", level=2)
    add_body(doc,
        "Randomized Response (Warner, 1965) is applied to binary sensor states such as motion "
        "detection and door contacts. For a true bit b and privacy budget epsilon, the mechanism "
        "outputs the true value with probability e^epsilon / (e^epsilon + 1) and flips it with "
        "probability 1 / (e^epsilon + 1). An unbiased frequency estimator corrects for the "
        "known flip probability to recover the true population frequency."
    )
    add_body(doc,
        "The Piecewise Mechanism (Wang et al., 2019) is applied to continuous sensor readings "
        "such as temperature and humidity, normalized to [-1, 1]. It outputs a value sampled "
        "from a center interval with higher probability, and from tail regions with lower "
        "probability, achieving lower expected squared error than the Laplace mechanism."
    )
    add_body(doc,
        "RAPPOR (Erlingsson et al., 2014) is applied to categorical activity labels. It applies "
        "a two-phase randomization: Permanent Randomized Response (PRR) provides stable per-user "
        "noise, and Instantaneous Randomized Response (IRR) adds per-report noise. The server "
        "aggregates noisy bit vectors and applies an unbiasing correction to estimate true "
        "category frequencies."
    )

    add_heading(doc, "4.4 Dataset", level=2)
    add_body(doc,
        "Since the real CASAS dataset requires an institutional data access agreement, a realistic "
        "simulator was built that mimics its statistical properties. The simulator generates 30 "
        "days of sensor events from a 3-bedroom smart home including PIR motion sensors, door "
        "contacts, temperature, humidity, and 8 activity labels. Time-of-day aware probability "
        "distributions ensure realistic behavioral patterns. The simulation produced 63,637 total "
        "sensor events across 392 activity segments."
    )

    add_heading(doc, "4.5 Baselines", level=2)
    add_body(doc,
        "Three baselines are compared against the LDP mechanisms. Raw Sharing transmits data "
        "without any privacy protection, establishing the utility ceiling. Centralized DP applies "
        "the Laplace mechanism post-aggregation at the server, requiring trust in the cloud "
        "provider. k-Anonymity generalizes values via equal-width binning, providing no formal "
        "differential privacy guarantee."
    )

    # ── 5. Experimental Setup ─────────────────────────────────────────────────
    add_heading(doc, "5. Experimental Setup")
    add_body(doc,
        "All experiments use N=5,000 samples per mechanism, privacy budget epsilon swept across "
        "[0.1, 0.5, 1.0, 2.0, 5.0], and random seed 42 for reproducibility. Latency is measured "
        "on a MacBook Air M2 and estimated for Raspberry Pi 4 using a 9x scaling factor based on "
        "published ARM Cortex-A72 vs Apple M2 benchmarks. Memory usage is measured using Python's "
        "tracemalloc module. CPU usage is measured using psutil."
    )

    # ── 6. Results ────────────────────────────────────────────────────────────
    add_heading(doc, "6. Results")

    add_heading(doc, "6.1 Utility Results", level=2)
    add_body(doc,
        "Table 1 shows the utility metrics for all three mechanisms across the full epsilon range."
    )

    add_table(doc,
        ["Mechanism", "ε", "Utility Metric", "Value", "RPi4 Latency (ms)", "Mem (KB)", "Overhead"],
        [
            ["Randomized Response", "0.1", "Freq. Error", "0.0658", "0.4125", "65.1", "0%"],
            ["Randomized Response", "0.5", "Freq. Error", "0.0126", "0.4124", "63.0", "0%"],
            ["Randomized Response", "1.0", "Freq. Error", "0.0133", "0.4349", "63.0", "0%"],
            ["Randomized Response", "2.0", "Freq. Error", "0.0076", "0.5421", "62.9", "0%"],
            ["Randomized Response", "5.0", "Freq. Error", "0.0011", "0.3970", "62.9", "0%"],
            ["Piecewise Mechanism", "0.1", "Norm. MAE", "53.29%", "0.5734", "63.0", "100%"],
            ["Piecewise Mechanism", "0.5", "Norm. MAE", "48.54%", "0.5192", "63.0", "100%"],
            ["Piecewise Mechanism", "1.0", "Norm. MAE", "40.73%", "0.4943", "63.0", "100%"],
            ["Piecewise Mechanism", "2.0", "Norm. MAE", "24.13%", "0.4839", "63.0", "100%"],
            ["Piecewise Mechanism", "5.0", "Norm. MAE", "4.83%",  "0.4873", "62.9", "100%"],
            ["RAPPOR",              "0.1", "F1-score",  "0.1157", "0.7029", "64.6", "167%"],
            ["RAPPOR",              "0.5", "F1-score",  "0.1245", "1.1402", "66.7", "167%"],
            ["RAPPOR",              "1.0", "F1-score",  "0.1355", "0.7377", "64.5", "167%"],
            ["RAPPOR",              "2.0", "F1-score",  "0.1894", "0.7129", "64.5", "167%"],
            ["RAPPOR",              "5.0", "F1-score",  "0.5588", "0.7344", "64.5", "167%"],
        ]
    )

    add_heading(doc, "6.2 Latency Results", level=2)
    add_body(doc,
        "All three mechanisms pass the 10ms per-sample latency target on the estimated Raspberry "
        "Pi 4 hardware. Randomized Response is the fastest at 0.43ms, followed by the Piecewise "
        "Mechanism at 0.49ms, and RAPPOR at 0.74ms. All are well within the real-time sensing "
        "requirements of smart home systems."
    )

    add_heading(doc, "6.3 Communication Overhead", level=2)
    add_body(doc,
        "Randomized Response incurs zero communication overhead since both raw and privatized "
        "binary values require 1 bit. The Piecewise Mechanism doubles the bit cost from 32 to "
        "64 bits due to float precision requirements (100% overhead). RAPPOR increases from 3 "
        "bits (log2 of 8 categories) to 8 bits for the full bit vector (167% overhead)."
    )

    add_heading(doc, "6.4 Privacy-Utility Tradeoff Analysis", level=2)
    add_body(doc,
        "The results clearly demonstrate the fundamental privacy-utility tradeoff in LDP. "
        "Randomized Response shows rapid improvement in frequency estimation accuracy as epsilon "
        "increases, achieving near-zero error at epsilon=5.0 while maintaining meaningful privacy "
        "at epsilon=1.0. The Piecewise Mechanism shows the clearest tradeoff curve, dropping from "
        "53% normalized MAE at epsilon=0.1 to 4.83% at epsilon=5.0, crossing the 15% target "
        "between epsilon=2.0 and epsilon=5.0. RAPPOR shows lower F1 scores at small epsilon "
        "values due to the high dimensionality of the categorical encoding, requiring epsilon "
        "above 2.0 for meaningful activity inference."
    )

    # ── 7. Discussion ─────────────────────────────────────────────────────────
    add_heading(doc, "7. Discussion")
    add_body(doc,
        "The results demonstrate that LDP mechanisms can be deployed within the compute and "
        "memory constraints of commodity smart home edge hardware. All three mechanisms achieve "
        "per-sample latency well under the 10ms target, with peak memory usage under 70KB — "
        "compatible with microcontroller-class devices."
    )
    add_body(doc,
        "The Piecewise Mechanism's high normalized MAE at epsilon=1.0 (40.73%) suggests that "
        "for temperature and humidity sensors where data utility is important, a higher epsilon "
        "of 2.0-3.0 may be more practical. This represents an actionable design guideline for "
        "system architects: use epsilon=1.0 for highly sensitive sensors such as health monitors, "
        "and epsilon=2.0-3.0 for less sensitive environmental sensors."
    )
    add_body(doc,
        "RAPPOR's low F1 score at epsilon=1.0 reflects the inherent challenge of categorical "
        "LDP with many categories. With 8 activity labels and limited samples, the noise "
        "introduced by RAPPOR at small epsilon values overwhelms the signal. This aligns with "
        "findings in the original RAPPOR paper, which required large user populations to achieve "
        "accurate frequency estimates."
    )

    # ── 8. Conclusion ─────────────────────────────────────────────────────────
    add_heading(doc, "8. Conclusion")
    add_body(doc,
        "This project implemented and evaluated a Local Differential Privacy framework for smart "
        "home IoT systems. Three mechanisms — Randomized Response, Piecewise Mechanism, and "
        "RAPPOR — were coded from scratch based on published research papers and evaluated across "
        "a full epsilon range of 0.1 to 5.0. All mechanisms pass the 10ms latency target on "
        "estimated Raspberry Pi 4 hardware and operate within 70KB of memory."
    )
    add_body(doc,
        "The findings provide actionable design guidelines for privacy-aware IoT system architects. "
        "Randomized Response is recommended for binary sensors due to its zero communication "
        "overhead and low frequency estimation error. The Piecewise Mechanism is recommended for "
        "continuous sensors at epsilon=2.0-3.0 to balance privacy and utility. RAPPOR requires "
        "large populations or higher epsilon for meaningful categorical frequency estimation."
    )
    add_body(doc,
        "Future work includes deployment on physical Raspberry Pi 4 hardware for real latency "
        "measurements, integration with the real CASAS dataset, and extension to multidimensional "
        "LDP for correlated sensor streams."
    )

    # ── 9. References ─────────────────────────────────────────────────────────
    add_heading(doc, "9. References")
    refs = [
        "Warner, S.L. (1965). Randomized Response: A Survey Technique for Eliminating Evasive Answer Bias. Journal of the American Statistical Association.",
        "Dwork, C., McSherry, F., Nissim, K., Smith, A. (2006). Calibrating Noise to Sensitivity in Private Data Analysis. TCC 2006.",
        "Kasiviswanathan, S.P., Lee, H.K., Nissim, K., Raskhodnikova, S., Smith, A. (2011). What Can We Learn Privately? SIAM Journal on Computing.",
        "Erlingsson, U., Pihur, V., Korolova, A. (2014). RAPPOR: Randomized Aggregatable Privacy-Preserving Ordinal Response. ACM CCS 2014.",
        "Wang, T., Blocki, J., Li, N., Jha, S. (2019). Collecting and Analyzing Multidimensional Data with Local Differential Privacy. ICDE 2019.",
        "Cook, D.J., Crandall, A.S., Thomas, B.L., Krishnan, N.C. (2013). CASAS: A Smart Home in a Box. IEEE Computer.",
        "Dwork, C., Roth, A. (2014). The Algorithmic Foundations of Differential Privacy. Foundations and Trends in Theoretical Computer Science.",
    ]
    for ref in refs:
        p = doc.add_paragraph(ref, style="List Bullet")
        p.paragraph_format.space_after = Pt(4)

    # ── Save ──────────────────────────────────────────────────────────────────
    path = os.path.join(RESULTS, "project_report.docx")
    doc.save(path)
    print(f"Report saved → {path}")

if __name__ == "__main__":
    build_report()
