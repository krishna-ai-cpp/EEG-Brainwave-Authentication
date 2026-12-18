import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mne


def extract_features(folder, records, lf, hf, time, artifact_limit_uv, output):
    table = []
    quality = []
    window_checks = []
    channels = None
    sfreq = None

    for recording_id, row in records.iterrows():
        path = row["path"]
        if not os.path.isabs(path):
            path = os.path.join(folder, path)
        path = os.path.abspath(path)
        if not os.path.isfile(path):
            raise FileNotFoundError(path)

        if path.lower().endswith(".edf"):
            raw = mne.io.read_raw_edf(path, preload=True)
        else:
            raw = mne.io.read_raw(path, preload=True)
        raw.pick("eeg")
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

        raw_data = raw.get_data()
        if not np.isfinite(raw_data).all():
            raise ValueError(f"NaN or Inf values in {path}")

        filtered_raw = raw.copy()
        filtered_raw.filter(l_freq=lf, h_freq=hf)
        data = filtered_raw.get_data()
        win_size = int(filtered_raw.info["sfreq"] * time)
        if win_size < 1:
            raise ValueError("Window duration is too short.")

        windows = [data[:, i:i + win_size] for i in range(0, data.shape[1] - win_size + 1, win_size)]
        if not windows:
            raise ValueError(f"No complete windows in {path}")

        statics = np.array([
            np.concatenate((np.mean(w, axis=1), np.std(w, axis=1), np.var(w, axis=1)))
            for w in windows
        ])

        mean_cols = [f"mean_{ch}" for ch in channels]
        std_cols = [f"std_{ch}" for ch in channels]
        var_cols = [f"var_{ch}" for ch in channels]
        col = mean_cols + std_cols + var_cols
        df = pd.DataFrame(statics, columns=col)
        df.insert(0, "subject_id", row["subject_id"])
        df.insert(1, "group_id", row["group_id"])
        df.insert(2, "recording_id", recording_id)
        df.insert(3, "window_id", np.arange(len(df)))
        table.append(df)

        flagged = 0
        for window_id, w in enumerate(windows):
            raw_window = raw_data[:, window_id * win_size:(window_id + 1) * win_size]
            high_amplitude = bool((np.ptp(raw_window, axis=1) * 1e6 > artifact_limit_uv).any())
            flat_channel = bool((np.std(raw_window, axis=1) * 1e6 < 0.01).any())

            t0 = window_id * win_size / sfreq
            t1 = (window_id + 1) * win_size / sfreq
            annotated_bad = any(
                str(raw.annotations.description[i]).lower().startswith("bad")
                and (raw.annotations.onset[i] - raw.first_time) < t1
                and (raw.annotations.onset[i] - raw.first_time + raw.annotations.duration[i]) > t0
                for i in range(len(raw.annotations))
            )

            flag = high_amplitude or flat_channel or annotated_bad
            flagged += int(flag)
            window_checks.append({"recording_id": recording_id, "window_id": window_id,
                                  "high_amplitude": high_amplitude, "flat_channel": flat_channel,
                                  "annotated_bad": annotated_bad})

        np.save(os.path.join(output, f"recording_{recording_id}_windows.npy"), np.asarray(windows))

        plt.figure(figsize=(12, 6))
        plt.subplot(2, 1, 1)
        plt.plot(np.arange(win_size) / sfreq, raw_data[:, 0:win_size].T * 1e6)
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
                        "group_id": row["group_id"],
                        "channels": "|".join(channels), "sampling_hz": sfreq,
                        "duration_s": raw.n_times / sfreq, "windows": len(windows),
                        "flagged_windows": flagged, "discarded_tail_samples": data.shape[1] - (len(windows) * win_size)})

    return table, quality, window_checks, channels, sfreq
