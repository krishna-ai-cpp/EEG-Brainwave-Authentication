# CELL 2 — run once per recording.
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

if "dataset" not in globals() or "recordings_needed" not in globals():
    raise RuntimeError("Run Cell 1 first to choose the dataset and subjects.")

# Load EEG. MOABB returns subject -> session -> run -> MNE Raw.
try:
    subject = int(input("Enter subject number, e.g., 1: ").strip())

    if subject not in subjects:
        raise ValueError("Choose a subject selected in Cell 1.")

    # Keep only one subject's recordings in memory at a time.
    if cached_subject != subject:
        subject_data = None
        cached_subject = None
        subject_data = dataset.get_data(subjects=[subject])[subject]
        cached_subject = subject

    print("Available sessions and runs:")
    for session, runs in subject_data.items():
        print("Session:", session, "Runs:", list(runs))

    session_id = input("Enter session exactly as shown: ").strip()
    if session_id not in subject_data:
        raise ValueError("Choose a session shown above.")

    run_id = input("Enter run exactly as shown: ").strip()
    if run_id not in subject_data[session_id]:
        raise ValueError("Choose a run shown for this session.")

    # Exclude the stimulus channel: only EEG belongs in the feature matrix.
    raw = subject_data[session_id][run_id].copy().pick("eeg")
    raw.load_data()

    if raw.info["nchan"] != 32:
        raise ValueError(f"Expected 32 EEG channels; found {raw.info['nchan']}.")
    if not np.isclose(raw.info["sfreq"], 512):
        raise ValueError(f"Expected 512 Hz; found {raw.info['sfreq']} Hz.")
    if raw.n_times < 2:
        raise ValueError("This recording does not contain enough samples.")

except Exception as e:
    print(f"Error loading EEG recording: {e}")
    raise

# Extract subject ID and recording metadata from MOABB, not a filename.
subject_id = f"S{subject:03d}"
recordings_needed[subject_id] = {
    (str(session), str(run))
    for session, runs in subject_data.items()
    for run in runs
}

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
    raise ValueError("The EEG contains NaN or Inf values; check this recording.")
else:
    print("No NaN or Inf values found in the data.")

print(f"Data shape: {data.shape}")
print(f"Data type: {data.dtype}")
print(f"Data min: {data.min()}")
print(f"Data max: {data.max()}")

# Explore annotations. Stimulus events are not subject identity labels.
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

    if not np.isfinite(lf) or not np.isfinite(hf):
        raise ValueError("Frequencies must be finite numbers.")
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

    if not np.isfinite(time) or time <= 0:
        raise ValueError("Window time must be finite and greater than zero.")

except ValueError as e:
    print(f"Error: {e}")
    raise

data = filtered_raw.get_data()
if not np.isfinite(data).all():
    raise ValueError("Filtering produced non-finite EEG values.")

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
if not np.isfinite(statics).all():
    raise ValueError("The extracted features contain NaN or Inf values.")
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
df.insert(1, "session_id", session_id)
df.insert(2, "run_id", run_id)
df.insert(3, "window_id", np.arange(len(df)))

# Keep different datasets and preprocessing settings in separate folders.
folder = os.path.join(
    "features", dataset_name, f"lf_{lf}_hf_{hf}_window_{time}"
)
os.makedirs(folder, exist_ok=True)

# Save one CSV per recording. A rerun replaces this recording, not duplicates it.
output_name = f"{subject_id}_session_{session_id}_run_{run_id}_features.csv"
df.to_csv(os.path.join(folder, output_name), index=False)

print(f"Saved features to: {os.path.join(folder, output_name)}")
print(df.head())
print(f"null values in DataFrame: {df.isnull().sum().sum()}")
print(f"NaN values in DataFrame: {df.isna().sum().sum()}")
print("Final DataFrame shape:", df.shape)

# Load all feature CSV files for this dataset and preprocessing configuration.
files = sorted(f for f in os.listdir(folder) if f.endswith("_features.csv"))

if not files:
    raise FileNotFoundError("No feature CSV files found in this folder.")

print("Files found:", len(files))

table = []
metadata_cols = ["subject_id", "session_id", "run_id", "window_id"]

for f in files:
    print(f"reading {f}")
    t = pd.read_csv(
        os.path.join(folder, f),
        dtype={"subject_id": str, "session_id": str, "run_id": str}
    )
    if t.columns.tolist() != metadata_cols + col:
        raise ValueError(f"Feature columns differ in {f}; check channel names.")
    table.append(t)

fdf = pd.concat(table, ignore_index=True)
fdf = fdf[fdf["subject_id"].isin(selected_subjects)].reset_index(drop=True)

if fdf.empty:
    raise ValueError("No saved features match the subjects selected in Cell 1.")
if fdf[metadata_cols].isna().any().any():
    raise ValueError("Recording metadata contains missing values.")
if fdf.duplicated(metadata_cols).any():
    raise ValueError("Duplicate windows found; check the saved feature files.")

print("\nCombined dataset shape:", fdf.shape)
print("\nSubjects found:")
print(fdf["subject_id"].value_counts())
print(fdf.head())

# Inputs (x) and answers (y): subject ID is the classification label.
x = fdf.drop(columns=metadata_cols)
y = fdf["subject_id"]

if not np.isfinite(x.to_numpy(dtype=float)).all():
    raise ValueError("Saved features contain NaN or Inf values.")

# Training waits until all recordings of every selected subject are processed.
ready = True
for sid in selected_subjects:
    rows = fdf[fdf["subject_id"] == sid]
    completed = set(
        rows[["session_id", "run_id"]].itertuples(index=False, name=None)
    )
    expected = recordings_needed.get(sid)

    if expected is None:
        print(f"{sid}: load this subject and process its recordings in Cell 2.")
        ready = False
    elif completed != expected:
        print(f"{sid}: sessions/runs still needed: {sorted(expected - completed)}")
        if completed - expected:
            raise ValueError(f"Unexpected saved recordings for {sid}.")
        ready = False
    elif len(completed) < 3:
        print(f"{sid}: at least 3 recordings are needed for train/validation/test.")
        ready = False
    else:
        print(f"{sid}: all {len(completed)} recordings processed.")

if not ready:
    print("Features saved successfully. ANN training is waiting for recordings.")
    print("Run Cell 2 again for the session/run shown as still needed.")
else:
    # Split whole recordings within each subject, then scale.
    train_indices = []
    val_indices = []
    test_indices = []

    for sid, group in fdf.groupby("subject_id", sort=True):
        recordings = list(
            group[["session_id", "run_id"]]
            .drop_duplicates()
            .sort_values(["session_id", "run_id"])
            .itertuples(index=False, name=None)
        )

        train_recordings, test_recordings = train_test_split(
            recordings, test_size=0.2, random_state=42
        )
        train_recordings, val_recordings = train_test_split(
            train_recordings, test_size=0.2, random_state=42
        )

        for chosen, indices in [
            (train_recordings, train_indices),
            (val_recordings, val_indices),
            (test_recordings, test_indices)
        ]:
            for session, run in chosen:
                indices.extend(group.index[
                    (group["session_id"] == session) & (group["run_id"] == run)
                ].tolist())

    x_train, x_val, x_test = (
        x.loc[train_indices], x.loc[val_indices], x.loc[test_indices]
    )
    y_train, y_val, y_test = (
        y.loc[train_indices], y.loc[val_indices], y.loc[test_indices]
    )

    for split_name, indices in [
        ("Training", train_indices), ("Validation", val_indices),
        ("Test", test_indices)
    ]:
        print(f"\n{split_name} recordings:")
        print(fdf.loc[indices, metadata_cols[:3]].drop_duplicates().to_string(index=False))
        print(f"{split_name} windows:", len(indices))

    s = StandardScaler()
    x_train = s.fit_transform(x_train)
    x_val = s.transform(x_val)
    x_test = s.transform(x_test)

    # Convert subject names into integer class numbers for the ANN.
    label_encoder = LabelEncoder()
    y_train = label_encoder.fit_transform(y_train)
    y_val = label_encoder.transform(y_val)
    y_test = label_encoder.transform(y_test)
    print("Class mapping:", dict(enumerate(label_encoder.classes_)))

    cw = compute_class_weight(
        class_weight="balanced", classes=np.unique(y_train), y=y_train
    )
    clswt = {
        int(n): float(weight) for n, weight in zip(np.unique(y_train), cw)
    }

    tf.keras.utils.set_random_seed(42)

    # ANN — original hidden architecture; multiclass output.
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

        Dense(len(label_encoder.classes_), activation="softmax")
    ])

    early_stopping = EarlyStopping(
        monitor="val_loss", patience=10, restore_best_weights=True,
    )

    ann.compile(
        optimizer="adam", loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )

    history = ann.fit(
        x_train, y_train, validation_data=(x_val, y_val),
        epochs=100, batch_size=32, callbacks=[early_stopping],
        class_weight=clswt,
    )

    p = ann.predict(x_test)
    predicted_numbers = np.argmax(p, axis=1)
    predicted_subjects = label_encoder.inverse_transform(predicted_numbers)

    print(predicted_subjects)
    print("ANN test accuracy:", accuracy_score(y_test, predicted_numbers))
