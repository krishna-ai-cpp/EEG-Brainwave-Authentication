import os
import numpy as np
import pandas as pd


def save_summaries(output, fdf, quality, window_checks, col, channels, sfreq):
    if not np.isfinite(fdf[col].to_numpy()).all():
        raise ValueError("Extracted features contain NaN or Inf.")
    fdf.to_csv(os.path.join(output, "features.csv"), index=False)
    pd.DataFrame(quality).to_csv(os.path.join(output, "recording_checks.csv"), index=False)
    pd.DataFrame(window_checks).to_csv(os.path.join(output, "window_checks.csv"), index=False)
    counts = fdf.groupby("subject_id").agg(recordings=("recording_id", "nunique"),
                                           groups=("group_id", "nunique"), windows=("window_id", "size"))
    counts.to_csv(os.path.join(output, "subject_counts.csv"))

    total_flagged = sum(q["flagged_windows"] for q in quality)
    print("Missing feature values:", fdf[col].isna().sum().sum())
    print("Potential artifact windows:", total_flagged)
    print(counts)
    print("Saved validation results to:", os.path.abspath(output))
    print("At least 3 independent groups per person are required for the next step.")

    recording_summary = pd.DataFrame(quality)
    person_summary = recording_summary.groupby("subject_id").agg(
        recordings=("recording_id", "nunique"),
        duration_seconds=("duration_s", "sum"),
        windows=("windows", "sum"))
    person_summary["duration_minutes"] = person_summary["duration_seconds"] / 60
    person_summary.to_csv(os.path.join(output, "person_summary.csv"))
    print("\nNumber of electrodes:", len(channels))
    print("Number of persons:", len(person_summary))
    print("Sampling rate:", sfreq, "Hz")
    print("Recording duration per person:")
    print(person_summary)

    return total_flagged
