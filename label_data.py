import pandas as pd
import numpy as np

# Load dataset
df = pd.read_csv("ev_data.csv/dataset.csv")

print(df.head())
print(df.shape)
# Sort by time/id
df = df.sort_values("id").reset_index(drop=True)

# Initialize fault column
df["fault"] = 0  # Normal by default

# ---------- BATTERY DEGRADATION ----------
low_charge = df["CH"] < df["CH"].quantile(0.2)
high_current = df["CUR"] > df["CUR"].quantile(0.8)
df.loc[low_charge & high_current, "fault"] = 1

# ---------- THERMAL / MECHANICAL STRESS ----------
acc_mag = np.sqrt(df["AX"]**2 + df["AY"]**2 + df["AZ"]**2)
gyro_mag = np.sqrt(df["GX"]**2 + df["GY"]**2 + df["GZ"]**2)

high_vibration = (
    (acc_mag > acc_mag.quantile(0.9)) |
    (gyro_mag > gyro_mag.quantile(0.9))
)
df.loc[high_vibration, "fault"] = 2

# ---------- MOTOR EFFICIENCY LOSS ----------
high_current = df["CUR"] > df["CUR"].quantile(0.85)
low_speed = df["SPD"] < df["SPD"].quantile(0.25)
df.loc[high_current & low_speed, "fault"] = 3

# ---------- INVERTER FAULT ----------
voltage_instability = df["VOL"].diff().abs() > df["VOL"].std()
df.loc[voltage_instability, "fault"] = 4

# ---------- REGENERATIVE BRAKING FAULT ----------
braking = df["BRK"] > 0
speed_drop = df["SPD"].diff() < 0
no_regen = df["CUR"] > -0.1  # regen should cause negative current

df.loc[braking & speed_drop & no_regen, "fault"] = 5

# Save labeled data
df.to_csv("ev_labeled_data.csv", index=False)

print("✅ Fault labels created successfully")
# after df is created and fault column exists
FEATURES = ["AX", "AY", "AZ", "CUR", "VOL", "SPD", "BRK"]
#TRaining model
import numpy as np
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.utils import to_categorical

# ------------------------
# Configuration
# ------------------------
SEQ_LEN = 20
FEATURES = FEATURES  # your feature list
TARGET = "fault"
SPLIT_RATIO = 0.8

# ------------------------
# Train–Test Split (Time-based)
# ------------------------
split_index = int(len(df) * SPLIT_RATIO)

train_df = df.iloc[:split_index]
test_df  = df.iloc[split_index:]

# ------------------------
# Scaling (Train only)
# ------------------------
scaler = MinMaxScaler()
train_scaled = scaler.fit_transform(train_df[FEATURES])
test_scaled  = scaler.transform(test_df[FEATURES])

# ------------------------
# Sequence Creation
# ------------------------
def create_sequences(X_scaled, y, seq_len):
    X, y_out = [], []
    for i in range(len(X_scaled) - seq_len):
        X.append(X_scaled[i:i+seq_len])
        y_out.append(y.iloc[i+seq_len])
    return np.array(X), np.array(y_out)

X_train, y_train = create_sequences(train_scaled, train_df[TARGET], SEQ_LEN)
X_test, y_test   = create_sequences(test_scaled, test_df[TARGET], SEQ_LEN)

print("X_train:", X_train.shape)
print("X_test :", X_test.shape)

# ------------------------
# One-hot Encoding
# ------------------------
num_classes = len(np.unique(y_train))
y_train_cat = to_categorical(y_train, num_classes)
y_test_cat  = to_categorical(y_test, num_classes)

# ------------------------
# LSTM Model
# ------------------------
model = Sequential([
    LSTM(64, return_sequences=True, input_shape=(SEQ_LEN, X_train.shape[2])),
    Dropout(0.3),
    LSTM(32),
    Dropout(0.3),
    Dense(32, activation="relu"),
    Dense(num_classes, activation="softmax")
])

model.compile(
    optimizer="adam",
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)

model.summary()

# ------------------------
# Training (NO SHUFFLE)
# ------------------------
history = model.fit(
    X_train, y_train_cat,
    validation_split=0.2,
    epochs=10,
    batch_size=64,
    shuffle=False
)

# ------------------------
# Evaluation
# ------------------------
loss, acc = model.evaluate(X_test, y_test_cat)
print("Test Accuracy:", acc)

# ------------------------
with open("model_metrics.txt", "w") as f:
    f.write(f"Test Accuracy: {acc}")

# ------------------------
model.save("ev_fault_lstm.h5")
print("Model saved successfully")
