# CELL 2 — run once for all selected recordings.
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

if "datasets" not in globals() or "subjects" not in globals():
    raise RuntimeError("Run Cell 1 first.")

# Use the same settings for every recording.
lf = float(input("Enter low frequency (Hz): "))
hf = float(input("Enter high frequency (Hz): "))
time = float(input("Enter window time (seconds): "))

if not np.isfinite(lf) or not np.isfinite(hf) or lf < 0 or lf >= hf:
    raise ValueError("Enter finite frequencies with 0 <= low < high.")
if not np.isfinite(time) or time <= 0:
    raise ValueError("Window time must be finite and greater than zero.")

folder = "EEG_features"
os.makedirs(folder, exist_ok=True)
files = []
channels = None
training_sfreq = None

# Load EEG and process every selected subject before training.
for dataset in datasets:
    if dataset is None:
        dataset_name = data_name
        selected_subjects = list(eeg_files)
    else:
        dataset_name = dataset.code
        selected_subjects = subjects if subjects else dataset.subject_list

    if len(selected_subjects) < 2:
        raise ValueError("Select at least two subjects.")
    if len(selected_subjects) != len(set(selected_subjects)):
        raise ValueError("Enter each subject only once.")
    if dataset is not None and not set(selected_subjects).issubset(set(dataset.subject_list)):
        raise ValueError(f"Choose subjects from {dataset.subject_list} for {dataset_name}.")

    for subject in selected_subjects:
        if dataset is None:
            recordings = {"uploaded": {}}
            for n, path in enumerate(eeg_files[subject]):
                if path.lower().endswith(".edf"):
                    recording = mne.io.read_raw_edf(path, preload=True)
                else:
                    recording = mne.io.read_raw_fif(path, preload=True)
                recordings["uploaded"][str(n)] = recording
            subject_id = f"{dataset_name}_{subject}"
        else:
            recordings = dataset.get_data(subjects=[subject])[subject]
            subject_id = f"{dataset_name}_S{subject:03d}"

        for session_id, runs in recordings.items():
            for recording_id, recording in runs.items():
                run_id = f"_{session_id}_{recording_id}"
                raw = recording.copy().pick("eeg")
                raw.load_data()

                if channels is None:
                    channels = raw.ch_names.copy()
                    training_sfreq = raw.info["sfreq"]
                if set(raw.ch_names) != set(channels):
                    raise ValueError("Recordings must have the same EEG channels.")
                raw.reorder_channels(channels)
                if not np.isclose(raw.info["sfreq"], training_sfreq):
                    raise ValueError("Recordings must use the same sampling rate.")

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
                    raise ValueError("EEG contains NaN or Inf values.")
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

                nyquist = raw.info["sfreq"] / 2
                if hf >= nyquist:
                    raise ValueError(f"High frequency must be below {nyquist} Hz.")

                filtered_raw.filter(l_freq=lf, h_freq=hf)

                # Plot PSD
                raw.compute_psd().plot()
                filtered_raw.compute_psd().plot()
                plt.show()

                # Windowing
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
                df.to_csv(os.path.join(folder, output_name), index=False)
                files.append(output_name)

                print(f"Saved features to: {output_name}")
                print(df.head())
                print(f"null values in DataFrame: {df.isnull().sum().sum()}")
                print(f"NaN values in DataFrame: {df.isna().sum().sum()}")
                print("Final DataFrame shape:", df.shape)


        del recordings, runs, recording, raw, filtered_raw, data, windows

# Load all feature CSV files

if not files:
    raise FileNotFoundError(
        "No feature CSV files found in this folder."
    )

print("Files found:", len(files))

table = []

for f in files:
    print(f"reading {f}")
    df = pd.read_csv(os.path.join(folder, f))
    if list(df.columns) != ["subject_id", "run_id", "window_id"] + col:
        raise ValueError("Recordings must have the same EEG feature columns.")
    table.append(df)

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
        "Select at least two subjects in Cell 1."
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
