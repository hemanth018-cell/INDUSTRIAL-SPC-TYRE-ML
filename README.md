# MRF Tyres — Real-Time Vulcanization & SPC Quality Monitoring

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

## Render Deployment Instructions

1. Push `app.py`, `requirements.txt`, and `README.md` to a GitHub/GitLab repository.
2. Create a new **Web Service** on [Render](https://render.com) connected to your repository.
3. Configure the service:
   - **Environment**: `Python 3`
   - **Build Command**: `pip install -r requirements.txt`
   - **Start Command**: `streamlit run app.py --server.port $PORT --server.address 0.0.0.0`
4. Deploy—no environment variables, databases, or Docker configuration needed.
