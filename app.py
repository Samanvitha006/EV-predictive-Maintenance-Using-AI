import streamlit as st
import pandas as pd
import numpy as np
from tensorflow.keras.models import load_model
from sklearn.preprocessing import MinMaxScaler

# ================= PAGE CONFIG =================
st.set_page_config(
    page_title="ElectraMind | EV Health Monitor",
    layout="wide"
)

# ================= CUSTOM CSS =================
st.markdown("""
<style>
body { background-color: #0f1117; }

.card {
    padding: 26px;
    border-radius: 16px;
    text-align: center;
    min-height: 165px;      /* allow expansion */
    height: auto;           /* key fix */
    color: #eaeaea;
    background: linear-gradient(145deg, #1c1f2b, #262a3d);
    box-shadow: 0 8px 25px rgba(0,0,0,0.45);
    word-wrap: break-word;
    overflow-wrap: break-word;
}

.card-title {
    font-size: 18px;
    letter-spacing: 1px;
    opacity: 0.85;
}

.card-value {
    font-size: 28px;
    font-weight: 600;
    margin-top: 14px;
    line-height: 1.3;        /* fixes text overflow */
    word-wrap: break-word;
    overflow-wrap: break-word;
}


.subtle {
    color: #a0a0a0;
    font-size: 14px;
    margin-top: 6px;
}

.status-ok { border-left: 5px solid #4caf50; }
.status-warn { border-left: 5px solid #ff9800; }
.status-bad { border-left: 5px solid #e53935; }

/* Health Ring */
.ring-container {
    display: flex;
    justify-content: center;
    margin-top: 20px;
}
.ring {
    width: 150px;
    height: 150px;
    border-radius: 50%;
    background: conic-gradient(
        #4caf50 calc(var(--percent) * 1%),
        #2a2d3e 0
    );
    display: flex;
    align-items: center;
    justify-content: center;
}
.ring-inner {
    width: 115px;
    height: 115px;
    background: #121421;
    border-radius: 50%;
    text-align: center;
    padding-top: 32px;
}
.ring-value {
    font-size: 28px;
    font-weight: 600;
}
</style>
""", unsafe_allow_html=True)

# ================= TITLE =================
st.title("⚡ ElectraMind")
st.subheader("AI-Powered EV Predictive Maintenance Dashboard")
st.caption("Deep Learning • Smart Mobility • Preventive Maintenance")

# ================= LOAD MODEL =================
model = load_model("ev_fault_lstm.h5")

# ======== ✅ NEW: LOAD MODEL ACCURACY (ONLY ADDITION) ========
try:
    with open("model_metrics.txt", "r") as f:
        model_accuracy = float(f.read().split(":")[1])
except:
    model_accuracy = None
# ============================================================

FEATURES = ["AX", "AY", "AZ", "CUR", "VOL", "SPD", "BRK"]
SEQ_LEN = 20

FAULT_MAP = {
    0: "Normal Operation",
    1: "Battery / Voltage Fault",
    2: "Motor / Overcurrent Fault",
    3: "Excessive Vibration Fault",
    4: "Braking System Fault"
}

ACTION_MAP = {
    "Normal Operation": "No maintenance required.",
    "Battery / Voltage Fault": "Inspect battery pack and voltage regulation.",
    "Motor / Overcurrent Fault": "Inspect traction motor and inverter.",
    "Excessive Vibration Fault": "Check bearings, mounts, and suspension.",
    "Braking System Fault": "Inspect brake system and regen braking."
}

SUBSYSTEM_MAP = {
    "Battery / Voltage Fault": (
        "Battery System",
        "Voltage instability detected",
        "Reduced range & charging issues"
    ),

    "Motor / Overcurrent Fault": (
        "Traction Motor",
        "Excess current draw",
        "Overheating & power loss"
    ),

    "Excessive Vibration Fault": (
        "Mechanical System",
        "Abnormal vibration levels",
        "Wear on components"
    ),

    "Braking System Fault": (
        "Braking System",
        "Irregular brake signals",
        "Unsafe stopping performance"
    ),

    "Mechanical / Electrical Anomaly Detected": (
        "Electrical / Mechanical System",
        "Abnormal sensor patterns detected beyond learned thresholds",
        "Potential component stress or unsafe operation"
    )
}



# ================= FILE UPLOAD =================
st.markdown("## 📤 Upload EV Sensor Data")
file = st.file_uploader("Upload CSV file", type=["csv"])

if file:
    df = pd.read_csv(file)

    scaler = MinMaxScaler()
    X_scaled = scaler.fit_transform(df[FEATURES])

    sequences = []
    for i in range(len(X_scaled) - SEQ_LEN):
        sequences.append(X_scaled[i:i + SEQ_LEN])

    X_input = np.array(sequences)
    if X_input.shape[0] == 0:
        st.error(
            f"Dataset too small for prediction. "
            f"Upload at least {SEQ_LEN + 1} rows."
        )
        st.stop()
    preds = model.predict(X_input)
    fault_preds = np.argmax(preds, axis=1)
    # Model-based decision (entire dataset)
    if np.any(fault_preds != 0):
        final_fault_class = np.bincount(fault_preds[fault_preds != 0]).argmax()
        final_fault = FAULT_MAP[final_fault_class]

    # Rule-based safety override (physics/domain rules)
    elif (
            df["CUR"].max() > 50 or
            df["AX"].abs().max() > 3 or
            df["AY"].abs().max() > 3 or
            df["AZ"].abs().max() > 3 or
            df["VOL"].diff().abs().max() > df["VOL"].std()
    ):
        final_fault = "Mechanical / Electrical Anomaly Detected"

    else:
        final_fault = "Normal Operation"

    # -------- HYBRID FAULT RATIO (MODEL + SIGNALS) --------

    model_fault_ratio = np.mean(fault_preds != 0)

    signal_fault_flags = []

    # Electrical stress
    signal_fault_flags.append(df["CUR"].max() > 45)
    signal_fault_flags.append(df["VOL"].diff().abs().max() > df["VOL"].std())

    # Mechanical stress
    signal_fault_flags.append(df["AX"].abs().max() > 2.5)
    signal_fault_flags.append(df["AY"].abs().max() > 2.5)
    signal_fault_flags.append(df["AZ"].abs().max() > 2.5)

    # Driving / braking anomaly
    signal_fault_flags.append(df["SPD"].min() < 15)

    signal_fault_ratio = np.mean(signal_fault_flags)

    # Combine model + signals (signals have higher weight)
    fault_ratio = 0.3 * model_fault_ratio + 0.7 * signal_fault_ratio



    # ---------------- HEALTH SCORE (GRADUAL) ----------------
    if fault_ratio < 0.05:
        health_score = 95
    elif fault_ratio < 0.15:
        health_score = 80
    elif fault_ratio < 0.30:
        health_score = 65
    elif fault_ratio < 0.50:
        health_score = 50
    else:
        health_score = 35

    # -------- FINAL VEHICLE STATUS (SINGLE SOURCE OF TRUTH) --------
    if health_score >= 85:
        final_fault = "Normal Operation"
    elif health_score >= 70:
        final_fault = "Minor Anomaly Detected"
    else:
        final_fault = "Mechanical / Electrical Anomaly Detected"
    # -------- STATUS COLOR BASED ON HEALTH --------
    if health_score >= 85:
        status_class = "status-ok"
    elif health_score >= 70:
        status_class = "status-warn"
    else:
        status_class = "status-bad"
    # ---------------------------------------------

    # ================= SERVICE KM =================
    if health_score > 85:
        next_service_km = 5000
    elif health_score > 70:
        next_service_km = 3000
    elif health_score > 55:
        next_service_km = 1500
    else:
        next_service_km = 500

    status_class = (
        "status-ok" if final_fault == "Normal Operation"
        else "status-warn" if "Vibration" in final_fault
        else "status-bad"
    )

    # ================= MAIN DASHBOARD =================
    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown(f"""
        <div class="card {status_class}">
            <div class="card-title">VEHICLE STATUS</div>
            <div class="card-value">{final_fault}</div>
            <div class="subtle">AI Diagnosis</div>
        </div>
        """, unsafe_allow_html=True)

    with col2:
        st.markdown(f"""
        <div class="card">
            <div class="card-title">HEALTH SCORE</div>
            <div class="card-value">{health_score}%</div>
            <div class="subtle">Overall EV Condition</div>
        </div>
        """, unsafe_allow_html=True)

        with col3:

            st.markdown(f"""
            <div class="card {status_class}">
                <div class="card-title">MAINTENANCE</div>
                <div class="card-value">
                    {"REQUIRED" if health_score < 70 else "NOT REQUIRED"}
                </div>
                <div class="subtle">Service Decision</div>
            </div>
            """, unsafe_allow_html=True)


    # ======== ✅ NEW: MODEL ACCURACY CARD (ONLY ADDITION) ========
    st.markdown("## 📊 Model Performance")
    st.markdown(f"""
    <div class="card">
        <div class="card-title">MODEL ACCURACY</div>
        <div class="card-value">
            {f"{model_accuracy*100:.2f}%" if model_accuracy is not None else "N/A"}
        </div>
        <div class="subtle">Evaluated on unseen test data</div>
    </div>
    """, unsafe_allow_html=True)
    # ============================================================

    # ================= HEALTH RING =================
    st.markdown("## ❤️ Vehicle Health Monitor")
    st.markdown(f"""
    <div class="ring-container">
        <div class="ring" style="--percent:{health_score};">
            <div class="ring-inner">
                <div class="ring-value">{health_score}%</div>
                <div class="subtle">Health</div>
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    # ================= FAULT EXPLANATION =================
    st.markdown("## 🧩 Fault Explanation")

    if health_score < 70:

        subsystem, cause, impact = SUBSYSTEM_MAP.get(
            final_fault,
            (
                "Unknown Subsystem",
                "Anomalous behavior detected",
                "Maintenance inspection recommended"
            )
        )

        c1, c2, c3 = st.columns(3)

        with c1:
            st.markdown(f"""
            <div class="card">
                <div class="card-title">SUBSYSTEM</div>
                <div class="card-value">{subsystem}</div>
            </div>
            """, unsafe_allow_html=True)

        with c2:
            st.markdown(f"""
            <div class="card">
                <div class="card-title">ROOT CAUSE</div>
                <div class="card-value">{cause}</div>
            </div>
            """, unsafe_allow_html=True)

        with c3:
            st.markdown(f"""
            <div class="card">
                <div class="card-title">IMPACT</div>
                <div class="card-value">{impact}</div>
            </div>
            """, unsafe_allow_html=True)
    else:
        st.success("All EV subsystems are operating normally.")

    # ================= SERVICE FORECAST =================
    st.markdown("## 🛣️ Service Forecast")
    st.markdown(f"""
    <div class="card">
        <div class="card-title">NEXT SERVICE DUE IN</div>
        <div class="card-value">{next_service_km} km</div>
        <div class="subtle">Predicted from AI health trends</div>
    </div>
    """, unsafe_allow_html=True)

    st.caption("ElectraMind | Electric & Smart Mobility • Hackathon Demo")
