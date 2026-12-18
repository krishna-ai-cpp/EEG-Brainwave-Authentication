# CELL 2 — run once to process all selected subjects and train the ANN.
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

if "dataset" not in globals() or "subjects" not in globals():
    raise RuntimeError("Run Cell 1 first.")

# Enter the processing settings once, for every recording.
try:
    lf = float(input("Enter low frequency (Hz): "))
    hf = float(input("Enter high frequency (Hz): "))
    time = float(input("Enter window time (seconds): "))

    if not np.isfinite(lf) or not np.isfinite(hf):
        raise ValueError("Frequencies must be finite numbers.")
    if lf < 0 or hf < 0:
        raise ValueError("Frequencies must be non-negative.")
    if lf >= hf:
        raise ValueError("Low frequency must be less than high frequency.")
    if hf >= 256:
        raise ValueError("High frequency must be below 256 Hz for this dataset.")
    if not np.isfinite(time) or time <= 0:
        raise ValueError("Window time must be finite and greater than zero.")

except ValueError as e:
    print(f"Error: {e}")
    raise

# Keep each dataset and its processing settings separate.
folder = os.path.join("features", dataset_name, f"lf_{lf}_hf_{hf}_window_{time}")
os.makedirs(folder, exist_ok=True)
files = []
first_recording = True

# Load and process every subject before training.
for subject in subjects:
    print(f"\nLoading {dataset_name} subject {subject}...")
    recordings = dataset.get_data(subjects=[subject])[subject]
    subject_id = f"S{subject:03d}"

    for session_id, runs in recordings.items():
        for run_id, recording in runs.items():
            print(f"\nProcessing {subject_id}, session {session_id}, run {run_id}")

            # MOABB separates the paired subjects. Use EEG channels only.
            raw = recording.copy().pick("eeg")
            raw.load_data()

            if raw.info["nchan"] != 32 or not np.isclose(raw.info["sfreq"], 512):
                raise ValueError("Expected 32 EEG channels sampled at 512 Hz.")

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
                raise ValueError("This EEG recording contains NaN or Inf values.")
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

            filtered_raw.filter(l_freq=lf, h_freq=hf)

            # Plot PSD — show the first recording only.
            if first_recording:
                raw.compute_psd().plot()
                filtered_raw.compute_psd().plot()
                plt.show()

            # Windowing
            data = filtered_raw.get_data()
            if not np.isfinite(data).all():
                raise ValueError("Filtered EEG contains NaN or Inf values.")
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

            if features and first_recording:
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
            df.insert(1, "session_id", session_id)
            df.insert(2, "run_id", run_id)
            df.insert(3, "window_id", np.arange(len(df)))

            # Save one CSV per recording
            output_name = f"{subject_id}_session_{session_id}_run_{run_id}_features.csv"
            df.to_csv(os.path.join(folder, output_name), index=False)
            files.append(output_name)

            print(f"Saved features to: {os.path.join(folder, output_name)}")
            print(df.head())
            print(f"null values in DataFrame: {df.isnull().sum().sum()}")
            print(f"NaN values in DataFrame: {df.isna().sum().sum()}")
            print("Final DataFrame shape:", df.shape)
            first_recording = False

    # Release this subject before downloading the next one.
    del recordings, runs, recording, raw, filtered_raw, data, windows

# Load the feature CSV files created in this run only.
if not files:
    raise FileNotFoundError("No feature CSV files were created.")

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
        raise ValueError(f"Feature columns differ in {f}.")
    table.append(t)

fdf = pd.concat(table, ignore_index=True)

print("\nCombined dataset shape:", fdf.shape)
print("\nSubjects found:")
print(fdf["subject_id"].value_counts())
print(fdf.head())

# Inputs (x) and answers (y)
x = fdf.drop(columns=["subject_id", "session_id", "run_id", "window_id"])
y = fdf["subject_id"]

if y.nunique() != len(subjects):
    raise ValueError("Some selected subjects have no saved features.")
if not np.isfinite(x.to_numpy(dtype=float)).all():
    raise ValueError("Saved features contain NaN or Inf values.")

# Split complete recordings within each subject, then scale.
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

    if len(recordings) < 3:
        raise ValueError(f"{sid} needs at least 3 recordings for train/validation/test.")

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

print("Training windows:", len(train_indices))
print("Validation windows:", len(val_indices))
print("Test windows:", len(test_indices))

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

print("ANN test accuracy:", accuracy_score(y_test, predicted_numbers))

