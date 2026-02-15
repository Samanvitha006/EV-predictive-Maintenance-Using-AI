# ⚡ ElectraMind – EV Predictive Maintenance using Deep Learning

## 🚗 Theme
**Electric & Smart Mobility**

---

## 📌 Problem Statement
Electric Vehicles (EVs) generate large volumes of sensor and telemetry data, but most maintenance strategies are still reactive. Unexpected failures in EV components such as batteries, motors, braking systems, and power electronics lead to increased downtime, safety risks, and maintenance costs.

There is a strong need for an intelligent system that can **predict EV faults in advance** using historical or real-time sensor data.

---

## 💡 Solution Overview
ElectraMind is a **deep learning–based predictive maintenance system** for Electric Vehicles.  
It uses an **LSTM (Long Short-Term Memory) neural network** trained on EV telemetry time-series data to predict multiple faults before failure occurs.

The trained model is deployed as an **interactive Streamlit web application**, enabling users to upload EV sensor data and visualize predicted faults through a dashboard.

---

## 🧠 Faults Covered
The system predicts multiple EV operating conditions, including:
- Battery / voltage abnormality  
- Motor or overcurrent fault  
- Excessive vibration fault  
- Braking system fault  
- Normal operating condition  

---

## 🛠️ Tech Stack
- **Programming Language:** Python  
- **Data Processing:** Pandas, NumPy  
- **Machine Learning:** TensorFlow (LSTM)  
- **Preprocessing:** Scikit-learn  
- **Web Application:** Streamlit  
- **Version Control:** Git & GitHub  

---

## 🧪 Model Details
- Model Type: LSTM (Recurrent Neural Network)  
- Input: Time-series EV telemetry (20 timesteps × 7 features)  
- Output: Multi-class fault classification  
- Approach: Predictive maintenance using sequence learning  

---

## 🌐 Web Application Features
- Upload EV telemetry CSV file  
- Predict EV faults using trained LSTM model  
- View fault prediction results in a dashboard  
- Visualize fault distribution  

---

## ▶️ How to Run the Project

### 1️⃣ Clone the repository
```bash
git clone <your-repository-link>
cd ElectraMind
