# CELL 3 — ANN features + SVM check of a claimed identity.
# Demonstration only; test with separate genuine and impostor recordings.
from google.colab import files

if "ann" not in globals() or "label_encoder" not in globals():
    raise RuntimeError("Train the ANN in Cell 2 first.")

print("Enrolled identities:", label_encoder.classes_)
claimed_subject = input("Enter the exact identity being claimed: ").strip()

if claimed_subject not in label_encoder.classes_:
    print("REJECTED: this identity is not enrolled.")
else:
    claimed_number = label_encoder.transform([claimed_subject])[0]

    # Keep your trained ANN. Use its features before the final output layer.
    feature_model = tf.keras.Model(
        inputs=ann.inputs,
        outputs=ann.layers[-2].output
    )
    train_features = feature_model.predict(x_train)

    svm_scaler = StandardScaler()
    train_features = svm_scaler.fit_transform(train_features)

    # 1 = claimed person; 0 = the other enrolled training subjects.
    svm_y_train = (y_train == claimed_number).astype(int)
    if len(np.unique(svm_y_train)) != 2:
        raise ValueError("SVM needs examples of the claimed person and other people.")
    svm = SVC(kernel="rbf", class_weight="balanced")
    svm.fit(train_features, svm_y_train)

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
    check_features = feature_model.predict(check_x)
    check_features = svm_scaler.transform(check_features)

    # Positive values support the claim; negative values oppose it.
    margins = svm.decision_function(check_features)
    score = float(np.mean(margins))
    if not np.isfinite(score):
        raise ValueError("SVM returned an invalid score.")

    print("Claimed identity:", claimed_subject)
    print("Mean SVM decision score:", round(score, 4))
    if score > 0:
        print("ACCEPTED (demonstration decision)")
    else:
        print("REJECTED (demonstration decision)")
    print("Zero is the default decision boundary, not a validated security threshold.")
    print("This score is not a probability or proof that the person is genuine.")
