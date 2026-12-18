# EEG project: data checks, statistical-feature SVM and ANN architecture
# Run this file in Python. Enter the data folder and a NEW results folder.
# Related recordings from the same session must use the same group ID.
# TensorFlow is required for the ANN architecture in Step 3.

# STEP 1: Load EEG files and check the data
import os
import json
import hashlib
import re
import mne
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import sklearn
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import roc_curve, roc_auc_score, accuracy_score


folder = input("Enter the folder containing your EEG recordings: ").strip().strip('"')
if not os.path.isdir(folder):
    raise FileNotFoundError(folder)

output = input("Folder for NEW results (Enter for baseline_results): ").strip().strip('"') or "baseline_results"
if os.path.exists(output):
    raise FileExistsError("Choose a new results folder so earlier results stay unchanged.")
os.makedirs(output)

lf = float(input("Enter low frequency (Hz): "))
hf = float(input("Enter high frequency (Hz): "))
time = float(input("Enter window time (seconds): "))
artifact_limit_uv = float(input("Peak-to-peak review limit in microvolts (Enter for 150): ") or "150")

if not all(np.isfinite([lf, hf, time, artifact_limit_uv])):
    raise ValueError("Enter finite numbers.")
if lf < 0 or lf >= hf or time <= 0 or artifact_limit_uv <= 0:
    raise ValueError("Check frequencies, window duration and review limit.")

# An optional recordings.csv specifies the actual identities and sessions.
# Columns: path,subject_id,group_id
# Related runs from one session should have the SAME group_id.
manifest = os.path.join(folder, "recordings.csv")
if os.path.isfile(manifest):
    records = pd.read_csv(manifest, dtype=str, keep_default_na=False)
    if not {"path", "subject_id", "group_id"}.issubset(records.columns):
        raise ValueError("recordings.csv needs path, subject_id and group_id.")
else:
    rows = []
    for root, directories, filenames in os.walk(folder):
        for d in directories.copy():
            if d in ["Lib", "site-packages", ".git", "__pycache__"]:
                directories.remove(d)
        for filename in sorted(filenames):
            if filename.lower().endswith((".edf", ".bdf", ".fif", ".fif.gz", ".set", ".vhdr", ".cnt", ".gdf")):
                path = os.path.join(root, filename)
                file_id = os.path.splitext(filename)[0]
                # Keep your original subject-ID rule for S001R03-style names.
                if re.match(r"^S\d{3}R", file_id):
                    subject_id = file_id[:4]
                else:
                    subject_id = input(f"True subject ID for {filename}: ").strip()
                group_id = input(f"Session/group ID for {filename} (Enter if this is an independent recording): ").strip() or file_id
                rows.append({"path": os.path.abspath(path), "subject_id": subject_id, "group_id": group_id})
    records = pd.DataFrame(rows, columns=["path", "subject_id", "group_id"])

if records.empty:
    raise ValueError("No supported EEG recordings found. MAT/CSV signals need their own layout/units described.")
if (records[["path", "subject_id", "group_id"]] == "").any().any():
    raise ValueError("Every recording needs a path, true identity and group ID.")

table = []
quality = []
window_checks = []
channels = None
sfreq = None
seen_hashes = set()

for recording_id, row in records.iterrows():
    path = row["path"]
    if not os.path.isabs(path):
        path = os.path.join(folder, path)
    path = os.path.abspath(path)
    if not os.path.isfile(path):
        raise FileNotFoundError(path)

    # A duplicated file is not a new independent recording.
    digest = hashlib.sha256()
    with open(path, "rb") as recording_file:
        block = recording_file.read(1024 * 1024)
        while block:
            digest.update(block)
            block = recording_file.read(1024 * 1024)
    file_hash = digest.hexdigest()
    if file_hash in seen_hashes:
        raise ValueError(f"Duplicate recording content: {path}")
    seen_hashes.add(file_hash)

    if path.lower().endswith(".edf"):
        raw = mne.io.read_raw_edf(path, preload=True)
    else:
        raw = mne.io.read_raw(path, preload=True)
    raw.pick("eeg")
    raw.load_data()
    print(raw.info)
    print(raw.ch_names)

    if not raw.ch_names or len(raw.ch_names) != len(set(raw.ch_names)):
        raise ValueError("Missing or duplicate EEG channels.")
    if raw.info["bads"]:
        raise ValueError(f"Review channels marked bad: {raw.info['bads']}")
    if channels is None:
        channels = raw.ch_names.copy()
        sfreq = float(raw.info["sfreq"])
    if set(raw.ch_names) != set(channels):
        raise ValueError(f"EEG channels differ in {path}")
    raw.reorder_channels(channels)
    if not np.isclose(raw.info["sfreq"], sfreq):
        raise ValueError(f"Sampling rate differs in {path}")
    if hf >= sfreq / 2:
        raise ValueError("High frequency must be below half the sampling frequency.")
    data = raw.get_data()
    if not np.isfinite(data).all():
        raise ValueError(f"NaN or Inf values in {path}")

    # Keep your original filter and non-overlapping window calculation.
    filtered_raw = raw.copy()
    filtered_raw.filter(l_freq=lf, h_freq=hf)
    data = filtered_raw.get_data()
    win_size = int(filtered_raw.info["sfreq"] * time)
    if win_size < 1:
        raise ValueError("Window duration is too short.")
    start = 0
    windows = []

    while start + win_size <= data.shape[1]:
        end = start + win_size
        windows.append(data[:, start:end])
        start += win_size
    if not windows:
        raise ValueError(f"No complete windows in {path}")

    # Your original three statistics, in the original order.
    features = []
    for w in windows:
        avg = np.mean(w, axis=1)
        dev = np.std(w, axis=1)
        v = np.var(w, axis=1)
        features.append((avg, dev, v))

    stat = []
    for avg, dev, v in features:
        combined = np.concatenate((avg, dev, v))
        stat.append(combined)
    statics = np.array(stat)

    mean_cols = []
    std_cols = []
    var_cols = []
    for ch in filtered_raw.ch_names:
        mean_cols.append(f"mean_{ch}")
        std_cols.append(f"std_{ch}")
        var_cols.append(f"var_{ch}")
    col = mean_cols + std_cols + var_cols
    df = pd.DataFrame(statics, columns=col)
    df.insert(0, "subject_id", row["subject_id"])
    df.insert(1, "group_id", row["group_id"])
    df.insert(2, "recording_id", recording_id)
    df.insert(3, "window_id", np.arange(len(df)))
    table.append(df)

    # Flags for review; no windows are silently removed or repaired.
    flagged = 0
    for window_id, w in enumerate(windows):
        raw_window = raw.get_data(start=window_id * win_size, stop=(window_id + 1) * win_size)
        high_amplitude = bool((np.ptp(raw_window, axis=1) * 1e6 > artifact_limit_uv).any())
        flat_channel = bool((np.std(raw_window, axis=1) * 1e6 < 0.01).any())
        t0 = window_id * win_size / sfreq
        t1 = (window_id + 1) * win_size / sfreq
        annotated_bad = False
        for i in range(len(raw.annotations)):
            description = str(raw.annotations.description[i]).lower()
            annotation_start = raw.annotations.onset[i] - raw.first_time
            annotation_end = annotation_start + raw.annotations.duration[i]
            if description.startswith("bad"):
                if annotation_start < t1 and annotation_end > t0:
                    annotated_bad = True
                    break
        flag = high_amplitude or flat_channel or annotated_bad
        flagged += int(flag)
        window_checks.append({"recording_id": recording_id, "window_id": window_id,
                              "high_amplitude": high_amplitude, "flat_channel": flat_channel,
                              "annotated_bad": annotated_bad})
    # Save matching filtered segments for a later CNN, not the 3 statistics.
    np.save(os.path.join(output, f"recording_{recording_id}_windows.npy"), np.asarray(windows))
    plt.figure(figsize=(12, 6))
    plt.subplot(2, 1, 1)
    plt.plot(np.arange(win_size) / sfreq, raw.get_data(start=0, stop=win_size).T * 1e6)
    plt.ylabel("Raw EEG (microvolts)")
    plt.title(f"First window: {os.path.basename(path)}")
    plt.subplot(2, 1, 2)
    plt.plot(np.arange(win_size) / sfreq, windows[0].T * 1e6)
    plt.xlabel("Time (seconds)")
    plt.ylabel("EEG (microvolts)")
    plt.title(f"Filtered EEG: {lf}-{hf} Hz")
    plt.tight_layout()
    plt.savefig(os.path.join(output, f"recording_{recording_id}_preview.png"))
    plt.close()
    quality.append({"recording_id": recording_id, "path": path, "subject_id": row["subject_id"],
                    "group_id": row["group_id"], "sha256": file_hash,
                    "channels": "|".join(channels), "sampling_hz": sfreq,
                    "duration_s": raw.n_times / sfreq, "windows": len(windows),
                    "flagged_windows": flagged, "discarded_tail_samples": data.shape[1] - start})

fdf = pd.concat(table, ignore_index=True)
x = fdf[col].to_numpy()
if not np.isfinite(x).all():
    raise ValueError("Extracted features contain NaN or Inf.")
fdf.to_csv(os.path.join(output, "features.csv"), index=False)
pd.DataFrame(quality).to_csv(os.path.join(output, "recording_checks.csv"), index=False)
pd.DataFrame(window_checks).to_csv(os.path.join(output, "window_checks.csv"), index=False)
counts = fdf.groupby("subject_id").agg(recordings=("recording_id", "nunique"),
                                      groups=("group_id", "nunique"), windows=("window_id", "size"))
counts.to_csv(os.path.join(output, "subject_counts.csv"))
settings = {"low_hz": lf, "high_hz": hf, "window_s": time, "sampling_hz": sfreq,
            "channels": channels, "artifact_review_limit_uv": artifact_limit_uv,
            "flat_review_limit_uv_std": 0.01, "mne_version": mne.__version__,
            "features": "channel means, then standard deviations, then variances",
            "artifact_policy": "flag only; manual review required; no automatic correction"}
with open(os.path.join(output, "settings.json"), "w", encoding="utf-8") as settings_file:
    json.dump(settings, settings_file, indent=2)
print("Missing feature values:", fdf[col].isna().sum().sum())
total_flagged = 0
for q in quality:
    total_flagged += q["flagged_windows"]
print("Potential artifact windows:", total_flagged)
print(counts)
print("Saved validation results to:", os.path.abspath(output))
print("At least 3 independent groups per person are required for the next step.")

# STEP 2: Train and evaluate the SVM
# Continue with the results folder from Step 1; no need to enter it again.
fdf = pd.read_csv(os.path.join(output, "features.csv"), dtype={"subject_id": str, "group_id": str})
checks = pd.read_csv(os.path.join(output, "recording_checks.csv"))
with open(os.path.join(output, "settings.json"), encoding="utf-8") as settings_file:
    settings = json.load(settings_file)
col = []
for stat in ["mean", "std", "var"]:
    for ch in settings["channels"]:
        col.append(f"{stat}_{ch}")
if not np.isfinite(fdf[col].to_numpy()).all() or fdf.isna().any().any():
    raise ValueError("Missing or invalid values: review Step 1.")
if fdf["subject_id"].nunique() < 2:
    raise SystemExit("Need at least two people for genuine-versus-impostor evaluation.")

counts = fdf.groupby("subject_id")["group_id"].nunique()
if (counts < 3).any():
    message = "SVM not fitted: need at least 3 independent recordings/session groups per person. Found: " + str(counts.to_dict())
    with open(os.path.join(output, "baseline_status.txt"), "w", encoding="utf-8") as status_file:
        status_file.write(message)
    raise SystemExit(message)

if checks["flagged_windows"].sum() > 0:
    reviewed = input("Review recording previews/window_checks.csv. Have the artifact flags been investigated? Type yes to continue: ").strip().lower()
    if reviewed != "yes":
        raise SystemExit("Review artifacts before fitting the baseline. No windows were automatically removed.")

# Split WHOLE recording/session groups, never their individual windows.
fdf["split"] = ""
for sid, group in fdf.groupby("subject_id", sort=True):
    groups = sorted(group["group_id"].unique())
    train_groups, test_groups = train_test_split(groups, test_size=0.2, random_state=42)
    train_groups, val_groups = train_test_split(train_groups, test_size=0.2, random_state=42)
    train_rows = group.index[group["group_id"].isin(train_groups)]
    val_rows = group.index[group["group_id"].isin(val_groups)]
    test_rows = group.index[group["group_id"].isin(test_groups)]
    fdf.loc[train_rows, "split"] = "train"
    fdf.loc[val_rows, "split"] = "validation"
    fdf.loc[test_rows, "split"] = "test"

# Shared session groups, including simultaneous recordings of different people,
# must also remain on only one side of the split.
if (fdf.groupby("group_id")["split"].nunique() > 1).any():
    raise SystemExit("A shared session group crossed splits. Use a coordinated session protocol before evaluation.")
assert (fdf.groupby("recording_id")["split"].nunique() == 1).all()
fdf[["recording_id", "subject_id", "group_id", "split"]].drop_duplicates().to_csv(
    os.path.join(output, "recording_split.csv"), index=False)

train = fdf["split"] == "train"
validation = fdf["split"] == "validation"
test = fdf["split"] == "test"
s = StandardScaler()
x_train = s.fit_transform(fdf.loc[train, col])
x_val = s.transform(fdf.loc[validation, col])
x_test = s.transform(fdf.loc[test, col])
y_train = fdf.loc[train, "subject_id"].to_numpy()
np.savez(os.path.join(output, "training_feature_scaler.npz"), mean=s.mean_, scale=s.scale_)

results = []
all_scores = []
plt.figure(figsize=(6, 5))
for sid in sorted(fdf["subject_id"].unique()):
    # One enrolled person is genuine (1); other enrolled people are impostors (0).
    svm_y_train = (y_train == sid).astype(int)
    svm = SVC(kernel="rbf", C=1.0, gamma="scale", class_weight="balanced")
    svm.fit(x_train, svm_y_train)

    # Average window margins to get ONE score per independent recording.
    val_table = fdf.loc[validation, ["recording_id", "subject_id"]].copy()
    val_table["score"] = svm.decision_function(x_val)
    val_table = val_table.groupby(["recording_id", "subject_id"], as_index=False)["score"].mean()
    val_y = (val_table["subject_id"] == sid).astype(int).to_numpy()
    far, true_acceptance, thresholds = roc_curve(val_y, val_table["score"], drop_intermediate=False)
    frr = 1 - true_acceptance
    finite = np.isfinite(thresholds)
    # Ignore the infinite ROC threshold, then find the closest FAR and FRR.
    valid_thresholds = thresholds[finite]
    difference = np.abs(far[finite] - frr[finite])
    chosen = np.argmin(difference)
    threshold = float(valid_thresholds[chosen])

    # Freeze the validation threshold BEFORE examining test decisions.
    test_table = fdf.loc[test, ["recording_id", "subject_id"]].copy()
    test_table["score"] = svm.decision_function(x_test)
    test_table = test_table.groupby(["recording_id", "subject_id"], as_index=False)["score"].mean()
    test_y = (test_table["subject_id"] == sid).astype(int).to_numpy()
    accepted = (test_table["score"].to_numpy() >= threshold).astype(int)
    test_far = float(accepted[test_y == 0].mean())
    test_frr = float((1 - accepted[test_y == 1]).mean())
    test_roc_far, test_tpr, test_thresholds = roc_curve(test_y, test_table["score"], drop_intermediate=False)
    test_roc_frr = 1 - test_tpr
    # An approximate descriptive EER; this does NOT tune the test operating threshold.
    k = np.argmin(np.abs(test_roc_far - test_roc_frr))
    eer_approx = float((test_roc_far[k] + test_roc_frr[k]) / 2)

    result = {}
    result["claimed_subject"] = sid
    result["validation_threshold"] = threshold
    result["test_genuine_recordings"] = int((test_y == 1).sum())
    result["test_impostor_recordings"] = int((test_y == 0).sum())
    result["FAR"] = test_far
    result["FRR"] = test_frr
    result["EER_approx"] = eer_approx
    result["ROC_AUC"] = roc_auc_score(test_y, test_table["score"])
    result["accuracy"] = accuracy_score(test_y, accepted)
    results.append(result)
    for split_name, scores in [("validation", val_table), ("test", test_table)]:
        scores = scores.copy()
        scores["claimed_subject"] = sid
        scores["genuine"] = (scores["subject_id"] == sid).astype(int)
        scores["threshold"] = threshold
        scores["accepted"] = (scores["score"] >= threshold).astype(int)
        scores["split"] = split_name
        all_scores.append(scores)
    plt.plot(test_roc_far, test_tpr, label=sid)

metrics = pd.DataFrame(results)
metrics.to_csv(os.path.join(output, "svm_metrics.csv"), index=False)
pd.concat(all_scores, ignore_index=True).to_csv(os.path.join(output, "svm_recording_scores.csv"), index=False)
plt.plot([0, 1], [0, 1], "--", color="gray")
plt.xlabel("False acceptance rate")
plt.ylabel("True acceptance rate")
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(output, "svm_test_roc.png"))
plt.close()
protocol = {"sklearn_version": sklearn.__version__, "model": "SVC RBF",
            "C": 1.0, "gamma": "scale", "class_weight": "balanced",
            "split": "whole groups within subject; shared groups checked across subjects",
            "seed": 42, "scaler_fit": "training windows only",
            "score_unit": "mean window decision margin per recording",
            "threshold": "closest FAR/FRR validation ROC point; frozen for test",
            "eer": "approximate closest ROC point, not interpolated",
            "impostors": "other enrolled subjects; unseen-subject performance not established",
            "limitation": "small recording counts give coarse, unstable rates"}
with open(os.path.join(output, "svm_protocol.json"), "w", encoding="utf-8") as protocol_file:
    json.dump(protocol, protocol_file, indent=2)
print(metrics.to_string(index=False))
print("Macro means:", metrics[["FAR", "FRR", "EER_approx", "ROC_AUC", "accuracy"]].mean().to_dict())
print("Rates are fractions (0.05 means 5%). Interpret alongside the recording counts.")

# STEP 3: Build the ANN architecture (not trained yet)
from tensorflow.keras import Sequential
from tensorflow.keras.layers import Input, Dense, BatchNormalization, Dropout

# Use the statistical features, with the same training-only scaling as the SVM.
nn = Sequential()
nn.add(Input(shape=(x_train.shape[1],)))
nn.add(Dense(64, activation="relu"))
nn.add(BatchNormalization())
nn.add(Dropout(0.5))
nn.add(Dense(32, activation="relu"))
nn.add(BatchNormalization())
nn.add(Dropout(0.5))
nn.add(Dense(16, activation="relu"))
nn.add(BatchNormalization())
nn.add(Dropout(0.5))
nn.add(Dense(1, activation="sigmoid"))
nn.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])
nn.summary()

# Training and evaluation are still to be implemented.
# For each claimed person, use genuine=1 and other people=0, as in the SVM.
# Use x_train, x_val and x_test without making another split or fitting another scaler.
# Select the authentication threshold on validation recordings only.
# Compare recording-level FAR, FRR, EER and AUC before discussing fusion.
print("ANN architecture built. It has not been trained or evaluated yet.")

