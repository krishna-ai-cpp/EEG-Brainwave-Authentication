# CELL 3 — check a claimed identity using a separate EEG recording.
# Demonstration only. The threshold is not a validated security setting.
from google.colab import files

if "ann" not in globals() or "label_encoder" not in globals():
    raise RuntimeError("Train the ANN in Cell 2 first.")

print("Enrolled identities:", label_encoder.classes_)
claimed_subject = input("Enter the exact identity being claimed: ").strip()

if claimed_subject not in label_encoder.classes_:
    print("REJECTED: this identity is not enrolled.")
else:
    threshold = float(input("Enter a threshold between 0 and 1 (e.g., 0.5 for a demo): "))
    if not np.isfinite(threshold) or not 0 < threshold < 1:
        raise ValueError("Threshold must be greater than 0 and less than 1.")

    source = input("Check an uploaded file or a BI recording? Enter files, BI2015a or BI2015b: ").strip().lower()

    if source == "files":
        print("Upload ONE separate EEG recording, not a training recording.")
        uploaded_check = files.upload()
        if len(uploaded_check) != 1:
            raise ValueError("Upload exactly one EEG recording.")
        path = list(uploaded_check)[0]
        if path.lower().endswith(".edf"):
            check_raw = mne.io.read_raw_edf(path, preload=True)
        elif path.lower().endswith((".fif", ".fif.gz")):
            check_raw = mne.io.read_raw_fif(path, preload=True)
        else:
            raise ValueError("This reader supports EDF and FIF files.")

    elif source in ["bi2015a", "bi2015b"]:
        check_dataset = BI2015a() if source == "bi2015a" else BI2015b()
        check_subject = int(input("Which dataset subject's EEG will you check? "))
        if check_subject not in check_dataset.subject_list:
            raise ValueError("Choose an available subject.")
        check_recordings = check_dataset.get_data(subjects=[check_subject])[check_subject]
        print("Available sessions:", list(check_recordings))
        check_session = input("Enter a session exactly as shown: ").strip()
        if check_session not in check_recordings:
            raise ValueError("Session not found.")
        print("Available runs:", list(check_recordings[check_session]))
        check_run = input("Enter a run exactly as shown: ").strip()
        if check_run not in check_recordings[check_session]:
            raise ValueError("Run not found.")
        check_raw = check_recordings[check_session][check_run].copy()
        print("Do not use a recording included in training to claim authentication accuracy.")
    else:
        raise ValueError("Choose files, BI2015a or BI2015b.")

    check_raw = check_raw.copy().pick("eeg")
    check_raw.load_data()
    if set(check_raw.ch_names) != set(channels):
        raise ValueError("This EEG must have the same channels as the training EEG.")
    check_raw.reorder_channels(channels)
    if not np.isclose(check_raw.info["sfreq"], training_sfreq):
        raise ValueError("This EEG must use the same sampling rate as the training EEG.")
    if not np.isfinite(check_raw.get_data()).all():
        raise ValueError("EEG contains NaN or Inf values.")

    # Use the training filter and window duration, without changing them.
    check_raw.filter(l_freq=lf, h_freq=hf)
    check_data = check_raw.get_data()
    check_win_size = int(check_raw.info["sfreq"] * time)
    check_features = []
    start = 0

    while start + check_win_size <= check_data.shape[1]:
        w = check_data[:, start:start + check_win_size]
        avg = np.mean(w, axis=1)
        dev = np.std(w, axis=1)
        v = np.var(w, axis=1)
        check_features.append(np.concatenate((avg, dev, v)))
        start += check_win_size

    if not check_features:
        raise ValueError("This recording is shorter than one complete window.")

    check_x = pd.DataFrame(check_features, columns=col)
    if not np.isfinite(check_x.to_numpy()).all():
        raise ValueError("Features contain NaN or Inf values.")
    check_x = s.transform(check_x)
    check_p = ann.predict(check_x)
    claimed_number = label_encoder.transform([claimed_subject])[0]

    # Sigmoid gives the score for class 1; class 0 uses 1 minus that score.
    if len(label_encoder.classes_) == 2:
        if claimed_number == 1:
            scores = check_p.ravel()
        else:
            scores = 1 - check_p.ravel()
    else:
        scores = check_p[:, claimed_number]

    # Average the claimed person's score over all complete EEG windows.
    score = float(np.mean(scores))
    if not np.isfinite(score) or not 0 <= score <= 1:
        raise ValueError("The ANN returned an invalid score.")

    print("Claimed identity:", claimed_subject)
    print("Mean ANN score:", round(score, 4))
    print("Threshold:", threshold)
    if score >= threshold:
        print("ACCEPTED (demonstration decision)")
    else:
        print("REJECTED (demonstration decision)")
    print("This ANN score is not a guaranteed probability of genuine identity.")
