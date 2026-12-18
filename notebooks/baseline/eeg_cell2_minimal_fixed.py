# CELL 2 — run once per EDF file.
import mne
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf

from tensorflow.keras import layers, Sequential, regularizers
from tensorflow.keras.layers import (
    Normalization,
    BatchNormalization,
    Dropout,
    Dense
)
from tensorflow.keras.callbacks import EarlyStopping

import os
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.svm import SVC
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    ConfusionMatrixDisplay
)
from sklearn.utils.class_weight import compute_class_weight

# Load EEG
try:
    path = input("Enter the path to the EEG file (e.g., S001R03.edf):  ")

    if not path or not path.lower().endswith('.edf'):
        raise ValueError(
            "Invalid file path or file type. Please provide a valid .edf file."
        )
    elif not os.path.exists(path):
        raise FileNotFoundError(f"The file {path} does not exist.")

    raw = mne.io.read_raw_edf(path, preload=True)

except Exception as e:
    print(f"Error loading EEG file: {e}")
    raise

# Extract subject ID and run ID separately
filename = os.path.basename(path)
file_id = os.path.splitext(filename)[0]

subject_id = file_id[:4]
run_id = file_id[4:]

# Explore raw.info
print("________RAW INFO________")
print(raw.info)

# Channel names
print("________CHANNEL NAMES________")
print(raw.ch_names)

# Duration
print(f"Duration: {int(round(raw.times[-1]))} seconds")

# EEG data
print("________DATA________")
data = raw.get_data()

if np.isnan(data).any() or np.isinf(data).any():
    print(f"Found NaN: {np.isnan(data).sum()}")
    print(f"Found Inf: {np.isinf(data).sum()}")
else:
    print("No NaN or Inf values found in the data.")

print(f"Data shape: {data.shape}")
print(f"Data type: {data.dtype}")
print(f"Data min: {data.min()}")
print(f"Data max: {data.max()}")

# Explore annotations
print("________ANNOTATIONS________")
print("Descriptions:", raw.annotations.description)
print("Onsets:", raw.annotations.onset)
print("Durations:", raw.annotations.duration)

# Preprocessing
filtered_raw = raw.copy()

try:
    lf = float(input("Enter low frequency (Hz): "))
    hf = float(input("Enter high frequency (Hz): "))
    nyquist = raw.info["sfreq"] / 2

    if lf < 0 or hf < 0:
        raise ValueError("Frequencies must be non-negative.")
    if lf >= hf:
        raise ValueError("Low frequency must be less than high frequency.")
    if hf >= nyquist:
        raise ValueError(f"High frequency must be below {nyquist} Hz.")

except ValueError as e:
    print(f"Error: {e}")
    raise

filtered_raw.filter(l_freq=lf, h_freq=hf)

# Plot PSD
raw.compute_psd().plot()
filtered_raw.compute_psd().plot()
plt.show()

# Windowing
try:
    time = float(input("Enter window time (seconds): "))

    if time <= 0:
        raise ValueError("Window time must be greater than zero.")

except ValueError as e:
    print(f"Error: {e}")
    raise

data = filtered_raw.get_data()
win_size = int(filtered_raw.info["sfreq"] * time)

if win_size == 0:
    raise ValueError("Window size is too small.")

start = 0
windows = []

while start + win_size <= data.shape[1]:
    end = start + win_size
    windows.append(data[:, start:end])
    start += win_size

if not windows:
    raise ValueError(
        "No complete windows were created. Enter a shorter window time."
    )

print(f"Created {len(windows)} windows of {time} seconds each.")

if windows:
    print("First window shape:", windows[0].shape)
    print("Last window shape:", windows[-1].shape)

# Feature extraction
features = []

for w in windows:
    avg = np.mean(w, axis=1)
    dev = np.std(w, axis=1)
    v = np.var(w, axis=1)
    features.append((avg, dev, v))

print("Windows processed:", len(features))

if features:
    plt.figure(figsize=(12, 4))

    plt.subplot(1, 3, 1)
    plt.plot(features[0][0])
    plt.title("Mean")
    plt.xlabel("Channel")

    plt.subplot(1, 3, 2)
    plt.plot(features[0][1])
    plt.title("Standard Deviation")
    plt.xlabel("Channel")

    plt.subplot(1, 3, 3)
    plt.plot(features[0][2])
    plt.title("Variance")
    plt.xlabel("Channel")

    plt.tight_layout()
    plt.show()

# Combine statistics
stat = []

for avg, dev, v in features:
    combined = np.concatenate((avg, dev, v))
    stat.append(combined)

statics = np.array(stat)
print("Dataset shape:", statics.shape)

# Feature column names
mean_cols = [f"mean_{ch}" for ch in filtered_raw.ch_names]
std_cols = [f"std_{ch}" for ch in filtered_raw.ch_names]
var_cols = [f"var_{ch}" for ch in filtered_raw.ch_names]
col = mean_cols + std_cols + var_cols

# Create DataFrame
df = pd.DataFrame(statics, columns=col)

# Add recording metadata
df.insert(0, "subject_id", subject_id)
df.insert(1, "run_id", run_id)
df.insert(2, "window_id", np.arange(len(df)))

# Save one CSV per recording
output_name = f"{subject_id}{run_id}_features.csv"
df.to_csv(output_name, index=False)

print(f"Saved features to: {output_name}")
print(df.head())
print(f"null values in DataFrame: {df.isnull().sum().sum()}")
print(f"NaN values in DataFrame: {df.isna().sum().sum()}")
print("Final DataFrame shape:", df.shape)

# Load all feature CSV files
folder = "."
files = [f for f in os.listdir(folder) if f.endswith("_features.csv")]

if not files:
    raise FileNotFoundError(
        "No feature CSV files found in this folder."
    )

print("Files found:", len(files))

table = []

for f in files:
    print(f"reading {f}")
    table.append(pd.read_csv(os.path.join(folder, f)))

fdf = pd.concat(table, ignore_index=True)

print("\nCombined dataset shape:", fdf.shape)
print("\nSubjects found:")
print(fdf["subject_id"].value_counts())
print(fdf.head())

# Inputs (x) and answers (y)
x = fdf.drop(columns=["subject_id", "run_id", "window_id"])
y = fdf["subject_id"]

# Subject identification requires at least two subject classes.
if y.nunique() < 2:
    raise ValueError(
        f"Features saved. This ANN requires at least two subjects; "
        f"found {y.nunique()}: {y.unique().tolist()}. "
        "If only one subject is present, run Cell 2 for a different subject "
        "in the same Colab session."
    )

# Split first, then scale
x_train, x_test, y_train, y_test = train_test_split(
    x,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Keep validation separate from the final test set.
x_train, x_val, y_train, y_val = train_test_split(
    x_train,
    y_train,
    test_size=0.2,
    random_state=42,
    stratify=y_train
)

s = StandardScaler()
x_train = s.fit_transform(x_train)
x_val = s.transform(x_val)
x_test = s.transform(x_test)

# Convert subject names such as S001/S002 into integer labels for the ANN.
label_encoder = LabelEncoder()
y_train = label_encoder.fit_transform(y_train)
y_val = label_encoder.transform(y_val)
y_test = label_encoder.transform(y_test)

cw = compute_class_weight(
    class_weight="balanced",
    classes=np.unique(y_train),
    y=y_train
)
clswt = dict(zip(np.unique(y_train), cw))

# ANN
ann = Sequential([
    Dense(64, activation="relu", input_shape=(x_train.shape[1],)),
    BatchNormalization(),
    Dropout(0.5),

    Dense(32, activation="relu"),
    BatchNormalization(),
    Dropout(0.5),

    Dense(16, activation="relu"),
    BatchNormalization(),
    Dropout(0.5),

    Dense(1, activation="sigmoid") if y.nunique() == 2 else Dense(y.nunique(), activation="softmax")
])

early_stopping = EarlyStopping(
    monitor="val_loss",
    patience=10,
    restore_best_weights=True,
)

ann.compile(
    optimizer="adam",
    loss="binary_crossentropy" if y.nunique() == 2 else "sparse_categorical_crossentropy",
    metrics=["accuracy"],
)

history = ann.fit(
    x_train,
    y_train,
    validation_data=(x_val, y_val),
    epochs=100,
    batch_size=32,
    callbacks=[early_stopping],
)

p = ann.predict(x_test)
predicted_numbers = (p.ravel() >= 0.5).astype(int) if y.nunique() == 2 else np.argmax(p, axis=1)
predicted_subjects = label_encoder.inverse_transform(predicted_numbers)

print(predicted_subjects)

