import time
import uuid
from datetime import datetime

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split

# ---------------------------------------------------------------------------
# Page Configuration & Domain Constants
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="MRF Tyres | Vulcanization SPC & Quality Monitor",
    page_icon="🛞",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Physical Targets & Statistical Control Limits (UCL / LCL)
SPEC = {
    "mold_temp_c": {"target": 175.0, "lcl": 170.5, "ucl": 179.5, "unit": "°C", "label": "Mold Temp"},
    "bladder_pressure_psi": {"target": 280.0, "lcl": 268.0, "ucl": 292.0, "unit": "PSI", "label": "Bladder PSI"},
    "cure_time_sec": {"target": 720.0, "lcl": 695.0, "ucl": 745.0, "unit": "s", "label": "Cure Time"},
    "mooney_viscosity": {"target": 55.0, "lcl": 49.0, "ucl": 61.0, "unit": "MU", "label": "Mooney Viscosity"},
}

CLASSES = [
    "Pass",
    "Under-Cured (Low Temp/Time)",
    "Over-Cured (Scorched Rubber)",
    "Ply Separation (Low Bladder PSI)",
    "Sidewall Blister / Porosity",
]

FEATURES = ["mold_temp_c", "bladder_pressure_psi", "cure_time_sec", "mooney_viscosity"]
PRESS_IDS = ["PRESS-A1", "PRESS-A2", "PRESS-B1", "PRESS-B2", "PRESS-C1"]


# ---------------------------------------------------------------------------
# Synthetic Physics Generator & In-Memory ML Training
# ---------------------------------------------------------------------------
def _generate_correlated_cycle(rng: np.random.Generator, regime: str) -> tuple[float, float, float, float]:
    """Generate one physically correlated tyre vulcanization cycle for a given process regime."""
    mooney = rng.normal(55.0, 2.0)

    if regime == "Pass":
        temp = rng.normal(175.0, 1.35)
        # Thermal expansion coupling in bladder + normal press regulation
        psi = 280.0 + 0.35 * (temp - 175.0) + rng.normal(0.0, 3.4)
        # Press compensation: slightly longer cure if temp dips or viscosity is higher
        cure = 720.0 - 2.2 * (temp - 175.0) + 0.6 * (mooney - 55.0) + rng.normal(0.0, 6.5)
        temp = float(np.clip(temp, 170.8, 179.2))
        psi = float(np.clip(psi, 268.5, 291.5))
        cure = float(np.clip(cure, 696.0, 744.0))
        mooney = float(np.clip(mooney, 49.5, 60.5))
    elif regime == "Under-Cured (Low Temp/Time)":
        if rng.random() < 0.6:
            temp = rng.uniform(163.0, 170.2)
            cure = rng.normal(712.0, 10.0)
        else:
            temp = rng.normal(172.5, 1.5)
            cure = rng.uniform(660.0, 693.0)
        psi = 280.0 + 0.35 * (temp - 175.0) + rng.normal(0.0, 3.5)
    elif regime == "Over-Cured (Scorched Rubber)":
        if rng.random() < 0.6:
            temp = rng.uniform(179.8, 187.0)
            cure = rng.normal(728.0, 10.0)
        else:
            temp = rng.normal(177.2, 1.5)
            cure = rng.uniform(747.0, 785.0)
        psi = 280.0 + 0.35 * (temp - 175.0) + rng.normal(0.0, 3.5)
    elif regime == "Ply Separation (Low Bladder PSI)":
        temp = rng.normal(175.0, 1.4)
        psi = rng.uniform(242.0, 267.2)
        cure = 720.0 - 2.0 * (temp - 175.0) + rng.normal(0.0, 7.0)
    else:  # Sidewall Blister / Porosity
        temp = rng.normal(175.2, 1.5)
        cure = rng.normal(720.0, 8.0)
        mode = rng.random()
        if mode < 0.45:
            psi = rng.uniform(292.8, 312.0)
        elif mode < 0.75:
            mooney = rng.uniform(61.5, 68.0)
            psi = rng.normal(282.0, 4.0)
        else:
            mooney = rng.uniform(42.0, 48.5)
            psi = rng.normal(279.0, 4.0)

    return round(float(temp), 2), round(float(psi), 2), round(float(cure), 1), round(float(mooney), 2)


@st.cache_resource(show_spinner="Training in-memory RandomForest quality classifier on 6,000 curing cycles...")
def train_quality_model():
    """Synthesize 6,000 correlated vulcanization cycles and train RandomForestClassifier in memory."""
    rng = np.random.default_rng()
    n_samples = 6000
    regimes = rng.choice(
        CLASSES,
        size=n_samples,
        p=[0.76, 0.06, 0.06, 0.06, 0.06],
    )

    rows = [_generate_correlated_cycle(rng, reg) for reg in regimes]
    df = pd.DataFrame(rows, columns=FEATURES)
    df["label"] = regimes

    X_train, X_test, y_train, y_test = train_test_split(
        df[FEATURES], df["label"], test_size=0.2, stratify=df["label"], random_state=42
    )

    model = RandomForestClassifier(
        n_estimators=150,
        max_depth=12,
        min_samples_leaf=2,
        class_weight="balanced_subsample",
        random_state=42,
    )
    model.fit(X_train, y_train)
    val_acc = accuracy_score(y_test, model.predict(X_test))
    return model, val_acc


# ---------------------------------------------------------------------------
# SPC Math, Root Cause Analysis & Live Telemetry Stream
# ---------------------------------------------------------------------------
def generate_rca(temp: float, psi: float, cure: float, mooney: float, predicted_status: str) -> str:
    """Generate a plain-English Root Cause Analysis (RCA) string for any flagged defect."""
    if predicted_status == "Pass":
        return "Within specification limits"

    reasons = []
    if temp < SPEC["mold_temp_c"]["lcl"]:
        reasons.append(f"Temp Low ({temp:.1f}°C < {SPEC['mold_temp_c']['lcl']}°C)")
    elif temp > SPEC["mold_temp_c"]["ucl"]:
        reasons.append(f"Temp High ({temp:.1f}°C > {SPEC['mold_temp_c']['ucl']}°C)")

    if psi < SPEC["bladder_pressure_psi"]["lcl"]:
        reasons.append(f"PSI Low ({psi:.1f} < {SPEC['bladder_pressure_psi']['lcl']} PSI)")
    elif psi > SPEC["bladder_pressure_psi"]["ucl"]:
        reasons.append(f"PSI High ({psi:.1f} > {SPEC['bladder_pressure_psi']['ucl']} PSI)")

    if cure < SPEC["cure_time_sec"]["lcl"]:
        reasons.append(f"Cure Time Low ({cure:.0f}s < {SPEC['cure_time_sec']['lcl']:.0f}s)")
    elif cure > SPEC["cure_time_sec"]["ucl"]:
        reasons.append(f"Cure Time High ({cure:.0f}s > {SPEC['cure_time_sec']['ucl']:.0f}s)")

    if mooney < SPEC["mooney_viscosity"]["lcl"]:
        reasons.append(f"Viscosity Low ({mooney:.1f} < {SPEC['mooney_viscosity']['lcl']} MU)")
    elif mooney > SPEC["mooney_viscosity"]["ucl"]:
        reasons.append(f"Viscosity High ({mooney:.1f} > {SPEC['mooney_viscosity']['ucl']} MU)")

    if not reasons:
        # Multi-parameter boundary interaction flagged by RandomForest
        deviations = {
            "Temp": abs(temp - SPEC["mold_temp_c"]["target"]) / 1.5,
            "Bladder PSI": abs(psi - SPEC["bladder_pressure_psi"]["target"]) / 4.0,
            "Cure Time": abs(cure - SPEC["cure_time_sec"]["target"]) / 8.0,
            "Viscosity": abs(mooney - SPEC["mooney_viscosity"]["target"]) / 2.0,
        }
        top_param = max(deviations, key=deviations.get)
        reasons.append(f"Combined process drift (primary driver: {top_param})")

    return "; ".join(reasons)


def compute_cpk(series: pd.Series, lsl: float, usl: float) -> float | None:
    """Calculate Process Capability Index Cpk = min((USL - mean)/(3*sigma), (mean - LSL)/(3*sigma))."""
    if len(series) < 2:
        return None
    mean = float(series.mean())
    sigma = float(series.std(ddof=1))
    if sigma <= 1e-9:
        return None
    cpu = (usl - mean) / (3.0 * sigma)
    cpl = (mean - lsl) / (3.0 * sigma)
    return min(cpu, cpl)


def simulate_live_cycle(model: RandomForestClassifier) -> dict:
    """Generate one unique, non-repetitive tyre curing cycle (~18% anomaly drift rate) and classify it."""
    rng = np.random.default_rng()  # Unseeded for true non-repetitive telemetry
    is_anomaly = rng.random() < 0.18
    if is_anomaly:
        regime = str(rng.choice(CLASSES[1:]))
    else:
        regime = "Pass"

    temp, psi, cure, mooney = _generate_correlated_cycle(rng, regime)
    X_live = pd.DataFrame([[temp, psi, cure, mooney]], columns=FEATURES)
    pred = str(model.predict(X_live)[0])
    conf = float(np.max(model.predict_proba(X_live)[0])) * 100.0
    rca = generate_rca(temp, psi, cure, mooney, pred)

    return {
        "serial_no": f"MRF-{uuid.uuid4().hex[:7].upper()}",
        "timestamp": datetime.now().strftime("%H:%M:%S"),
        "press_id": str(rng.choice(PRESS_IDS)),
        "mold_temp_c": temp,
        "bladder_pressure_psi": psi,
        "cure_time_sec": cure,
        "mooney_viscosity": mooney,
        "predicted_status": pred,
        "confidence_pct": round(conf, 1),
        "rca": rca,
    }


def make_spc_chart(df: pd.DataFrame, col: str, title: str, y_label: str) -> go.Figure:
    """Build a real-time Plotly SPC control chart with UCL/LCL red dashed lines."""
    lcl = SPEC[col]["lcl"]
    ucl = SPEC[col]["ucl"]
    target = SPEC[col]["target"]

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=df["serial_no"],
            y=df[col],
            mode="lines+markers",
            name=y_label,
            line=dict(color="#1f77b4", width=2),
            marker=dict(
                size=8,
                color=[
                    "#d62728" if status != "Pass" else "#2ca02c"
                    for status in df["predicted_status"]
                ],
                line=dict(width=1, color="#ffffff"),
            ),
            hovertemplate=(
                "<b>%{x}</b><br>"
                + f"{y_label}: %{{y}}<br>"
                + "Status: %{customdata}<extra></extra>"
            ),
            customdata=df["predicted_status"],
        )
    )

    fig.add_hline(
        y=ucl,
        line_dash="dash",
        line_color="red",
        line_width=2,
        annotation_text=f"UCL ({ucl})",
        annotation_position="top right",
    )
    fig.add_hline(
        y=lcl,
        line_dash="dash",
        line_color="red",
        line_width=2,
        annotation_text=f"LCL ({lcl})",
        annotation_position="bottom right",
    )
    fig.add_hline(
        y=target,
        line_dash="dot",
        line_color="gray",
        line_width=1,
        annotation_text=f"Target ({target})",
        annotation_position="top left",
    )

    fig.update_layout(
        title=title,
        xaxis_title="Tyre Serial Number",
        yaxis_title=y_label,
        height=350,
        margin=dict(l=20, r=20, t=45, b=20),
        template="plotly_white",
        showlegend=False,
    )
    fig.update_xaxes(tickangle=-35)
    return fig


# ---------------------------------------------------------------------------
# App Initialization & Session State
# ---------------------------------------------------------------------------
model, val_acc = train_quality_model()

if "cycle_log" not in st.session_state:
    # Seed initial shift buffer with 15 unique live cycles
    st.session_state.cycle_log = [simulate_live_cycle(model) for _ in range(15)]


# ---------------------------------------------------------------------------
# Sidebar: Controls & Domain Cheat-Sheet
# ---------------------------------------------------------------------------
with st.sidebar:
    st.header("MRF Curing Press Controls")
    live_stream = st.toggle("Live Auto-Streaming (2s)", value=False)
    if st.button("Simulate Single Tyre Cycle", use_container_width=True, type="primary"):
        st.session_state.cycle_log.append(simulate_live_cycle(model))

    if st.button("Reset Shift Log", use_container_width=True):
        st.session_state.cycle_log = [simulate_live_cycle(model) for _ in range(10)]
        st.rerun()

    st.divider()
    st.caption(f"In-Memory RandomForest Accuracy: **{val_acc * 100:.1f}%** (6,000 cycles)")

    with st.expander("Tyre Quality Cheat-Sheet", expanded=False):
        st.markdown(
            """
            - **Vulcanization**: Chemical cross-linking of green rubber with sulfur under heat (175°C) and bladder pressure (280 PSI) to give tyres strength, elasticity, and heat resistance.
            - **UCL / LCL**: Upper and Lower Control Limits define the healthy statistical operating window. Points outside these red dashed lines indicate assignable process drift.
            - **$C_{pk}$ (Process Capability Index)**: Measures how centered and tight the curing process is relative to spec limits. **$C_{pk} \\ge 1.33$** is world-class; **$< 1.00$** means defects are likely.
            - **NCR (Non-Conformance Report)**: Formal quality quarantine record for any tyre failing inspection, capturing serial ID, root cause, and disposition.
            """
        )


# ---------------------------------------------------------------------------
# Main Dashboard Header & Top KPIs
# ---------------------------------------------------------------------------
st.title("MRF Tyres — Real-Time Vulcanization & SPC Quality Monitor")
st.caption("Live Statistical Process Control (SPC) & RandomForest Defect Classification for Curing Press Lines")

df_all = pd.DataFrame(st.session_state.cycle_log)
total_tyres = len(df_all)
pass_count = int((df_all["predicted_status"] == "Pass").sum())
defect_count = total_tyres - pass_count
fpy_pct = (pass_count / total_tyres * 100.0) if total_tyres > 0 else 0.0
cpk_temp = compute_cpk(
    df_all["mold_temp_c"],
    SPEC["mold_temp_c"]["lcl"],
    SPEC["mold_temp_c"]["ucl"],
)

k1, k2, k3, k4 = st.columns(4)
k1.metric("Total Tyres Inspected", f"{total_tyres:,}")
k2.metric("First Pass Yield (FPY %)", f"{fpy_pct:.1f}%")
k3.metric("Defective Tyres Quarantined", f"{defect_count:,}")
k4.metric(
    "Mold Temp Capability (Cpk)",
    f"{cpk_temp:.2f}" if cpk_temp is not None else "N/A",
    delta="Capable (≥ 1.33)" if (cpk_temp is not None and cpk_temp >= 1.33) else (
        "Watch (< 1.33)" if cpk_temp is not None else None
    ),
    delta_color="normal" if (cpk_temp is not None and cpk_temp >= 1.33) else "inverse",
)

st.divider()

# ---------------------------------------------------------------------------
# 3 Interactive Tabs
# ---------------------------------------------------------------------------
tab1, tab2, tab3 = st.tabs(
    ["Live SPC Control Charts", "Defect Quarantine & NCR Log", "Manual Curing Press Tester"]
)

with tab1:
    recent_df = df_all.tail(35)
    c1, c2 = st.columns(2)
    with c1:
        st.plotly_chart(
            make_spc_chart(
                recent_df,
                "mold_temp_c",
                "Mold Temperature Control Chart (°C)",
                "Mold Temp (°C)",
            ),
            use_container_width=True,
        )
    with c2:
        st.plotly_chart(
            make_spc_chart(
                recent_df,
                "bladder_pressure_psi",
                "Bladder Pressure Control Chart (PSI)",
                "Bladder Pressure (PSI)",
            ),
            use_container_width=True,
        )

    st.subheader("Latest Incoming Tyre Curing Cycles")
    latest_table = df_all.tail(15).iloc[::-1].rename(
        columns={
            "serial_no": "Serial No",
            "timestamp": "Time",
            "press_id": "Press ID",
            "mold_temp_c": "Mold Temp (°C)",
            "bladder_pressure_psi": "Bladder PSI",
            "cure_time_sec": "Cure Time (s)",
            "mooney_viscosity": "Mooney (MU)",
            "predicted_status": "Quality Status",
            "confidence_pct": "Confidence (%)",
            "rca": "Root Cause Analysis (RCA)",
        }
    )
    st.dataframe(latest_table, use_container_width=True, hide_index=True)

with tab2:
    st.subheader("Quarantined Tyres & Non-Conformance Report (NCR) Log")
    df_defects = df_all[df_all["predicted_status"] != "Pass"].iloc[::-1].copy()

    if df_defects.empty:
        st.success("Zero defective tyres quarantined in the current shift log.")
    else:
        ncr_export = df_defects.rename(
            columns={
                "serial_no": "Serial No",
                "timestamp": "Time",
                "press_id": "Press ID",
                "mold_temp_c": "Mold Temp (°C)",
                "bladder_pressure_psi": "Bladder PSI",
                "cure_time_sec": "Cure Time (s)",
                "mooney_viscosity": "Mooney (MU)",
                "predicted_status": "Defect Classification",
                "confidence_pct": "Confidence (%)",
                "rca": "Root Cause Analysis (RCA)",
            }
        )
        csv_bytes = ncr_export.to_csv(index=False).encode("utf-8")
        st.download_button(
            label="Download Shift NCR Report (CSV)",
            data=csv_bytes,
            file_name=f"mrf_shift_ncr_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
            mime="text/csv",
            type="primary",
        )
        st.dataframe(ncr_export, use_container_width=True, hide_index=True)

with tab3:
    st.subheader("Manual Curing Press Edge-Case Tester")
    st.write("Adjust press parameters below to run live RandomForest quality inference.")

    s1, s2 = st.columns(2)
    with s1:
        m_temp = st.slider("Mold Temperature (°C)", min_value=160.0, max_value=190.0, value=175.0, step=0.1)
        m_psi = st.slider("Bladder Pressure (PSI)", min_value=240.0, max_value=315.0, value=280.0, step=0.5)
    with s2:
        m_cure = st.slider("Cure Time (seconds)", min_value=650.0, max_value=790.0, value=720.0, step=1.0)
        m_mooney = st.slider("Mooney Viscosity (MU)", min_value=40.0, max_value=70.0, value=55.0, step=0.1)

    X_manual = pd.DataFrame([[m_temp, m_psi, m_cure, m_mooney]], columns=FEATURES)
    manual_pred = str(model.predict(X_manual)[0])
    manual_probs = model.predict_proba(X_manual)[0]
    manual_conf = float(np.max(manual_probs)) * 100.0
    manual_rca = generate_rca(m_temp, m_psi, m_cure, m_mooney, manual_pred)

    r1, r2 = st.columns([1.2, 1.8])
    with r1:
        if manual_pred == "Pass":
            st.success(f"**Prediction:** {manual_pred} ({manual_conf:.1f}% confidence)")
        else:
            st.error(f"**Prediction:** {manual_pred} ({manual_conf:.1f}% confidence)")
        st.info(f"**RCA:** {manual_rca}")

    with r2:
        prob_df = pd.DataFrame(
            {"Class": model.classes_, "Probability (%)": np.round(manual_probs * 100.0, 1)}
        ).sort_values("Probability (%)", ascending=True)
        fig_prob = go.Figure(
            go.Bar(
                x=prob_df["Probability (%)"],
                y=prob_df["Class"],
                orientation="h",
                marker_color=["#2ca02c" if c == "Pass" else "#d62728" for c in prob_df["Class"]],
            )
        )
        fig_prob.update_layout(
            title="Class Probability Breakdown",
            xaxis_title="Probability (%)",
            xaxis_range=[0, 100],
            height=240,
            margin=dict(l=10, r=10, t=35, b=10),
            template="plotly_white",
        )
        st.plotly_chart(fig_prob, use_container_width=True)


# ---------------------------------------------------------------------------
# Auto-Streaming Refresh Loop (Every 2 Seconds)
# ---------------------------------------------------------------------------
if live_stream:
    time.sleep(2)
    st.session_state.cycle_log.append(simulate_live_cycle(model))
    st.rerun()
