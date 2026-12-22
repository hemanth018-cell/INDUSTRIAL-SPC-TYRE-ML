# MRF Tyres — Real-Time Vulcanization & SPC Quality Monitoring

**Live App:** https://industrial-spc-tyre-ml.onrender.com/

A lightweight, production-ready Data Science web application for **Real-Time Tyre Vulcanization Monitoring** and **Statistical Process Control (SPC)** tailored for MRF Tyres production quality assurance.

## Architecture Overview

- **Zero-Persistence In-Memory ML (`@st.cache_resource`)**: On startup, the app synthesizes 6,000 physically correlated tyre vulcanization cycles (`mold_temp_c`, `bladder_pressure_psi`, `cure_time_sec`, `mooney_viscosity`) and trains a `RandomForestClassifier` in memory—no `.pkl` artifacts or external databases required.
- **Non-Repetitive Live Telemetry Stream**: Uses `np.random.default_rng()` (unseeded) and unique `MRF-XXXXXXX` UUID serial numbers to simulate continuous curing press telemetry with ~18% realistic process drift anomalies.
- **Statistical Process Control (SPC) & RCA**: Computes live First Pass Yield (FPY %), Quarantined Defect counts, and Mold Temperature Process Capability ($C_{pk}$), alongside automated plain-English Root Cause Analysis (RCA).
- **3 Interactive Views**:
  1. **Live SPC Control Charts**: Real-time Plotly control charts for Mold Temperature & Bladder Pressure with UCL/LCL thresholds and latest cycle feed.
  2. **Defect Quarantine & NCR Log**: Filtered Non-Conformance Report (NCR) log with one-click CSV export.
  3. **Manual Curing Press Tester**: Interactive parameter sliders for live ML edge-case inference.

## Project Structure

```text
.
├── app.py              # ML training, live stream generator, SPC math, and Streamlit UI
├── requirements.txt    # Minimal Python dependencies
└── README.md           # Documentation & deployment guide
```

## Local Setup & Run

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Render.com Deployment Instructions

1. Ensure your GitHub repository (`https://github.com/hemanth018-cell/INDUSTRIAL-SPC-TYRE-ML`) contains `app.py`, `requirements.txt`, and `README.md`.
2. Log in to [Render](https://render.com) and click **New +** -> **Web Service**.
3. Connect your GitHub account and select the **`INDUSTRIAL-SPC-TYRE-ML`** repository.
4. Configure the Web Service settings:
   - **Name**: `industrial-spc-tyre-ml`
   - **Region**: Choose nearest region (e.g., Singapore / Oregon)
   - **Branch**: `main`
   - **Runtime**: `Python 3`
   - **Build Command**:
     ```bash
     pip install -r requirements.txt
     ```
   - **Start Command**:
     ```bash
     streamlit run app.py --server.port $PORT --server.address 0.0.0.0 --server.headless true
     ```
   - **Instance Type**: `Free` (uses <150 MB RAM; fits comfortably within Render's 512 MB free tier).
5. Click **Create Web Service**. Render will install the dependencies, train the 6,000-cycle `RandomForestClassifier` in memory on boot, and expose your live dashboard at **https://industrial-spc-tyre-ml.onrender.com/**.

> **Note:** No environment variables, external databases, `.pkl` model files, or Dockerfiles are required.
