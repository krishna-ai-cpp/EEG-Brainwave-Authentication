import os
import numpy as np
import pandas as pd
import torch

import importlib

get_inputs = importlib.import_module("01_config").get_inputs
load_manifest = importlib.import_module("02_manifest").load_manifest
extract_features = importlib.import_module("03_features").extract_features
save_summaries = importlib.import_module("04_summaries").save_summaries
build_electrode_groups = importlib.import_module("05_electrodes").build_electrode_groups
run_svm = importlib.import_module("06_svm").run_svm
train_cnns = importlib.import_module("08_cnn_train").train_cnns
evaluate_cnns = importlib.import_module("09_cnn_eval").evaluate_cnns


def run():
    project_folder = os.path.dirname(os.path.abspath(__file__))
    folder, output, lf, hf, time, artifact_limit_uv = get_inputs(project_folder)

    records = load_manifest(folder)

    table, quality, window_checks, channels, sfreq = extract_features(
        folder, records, lf, hf, time, artifact_limit_uv, output)

    fdf = pd.concat(table, ignore_index=True)
    col = [f"{stat}_{ch}" for stat in ("mean", "std", "var") for ch in channels]
    x = fdf[col].to_numpy()
    if not np.isfinite(x).all():
        raise ValueError("Extracted features contain NaN or Inf.")

    total_flagged = save_summaries(output, fdf, quality, window_checks, col, channels, sfreq)

    region_indices = build_electrode_groups(channels, output)

    fdf = run_svm(output, fdf, channels, total_flagged)

    train_cnn = input("Train the PyTorch CNN too? Type yes or press Enter to finish: ").strip().lower()
    if train_cnn != "yes":
        raise SystemExit("SVM results saved. CNN training was not selected.")

    epochs = int(input("Maximum training epochs (Enter for 30): ") or "30")
    if epochs < 1:
        raise ValueError("Epochs must be at least 1.")
    compare_regions = input("Compare electrode regions too? Type yes or press Enter for all electrodes only: ").strip().lower()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_num_threads(1)
    print("CNN device:", device)

    all_windows = np.asarray([
        w for rid in records.index
        for w in np.load(os.path.join(output, f"recording_{rid}_windows.npy"))
    ], dtype=np.float32)
    if len(all_windows) != len(fdf):
        raise ValueError("The windows and feature table must have the same rows.")
    if all_windows.shape[2] < 2:
        raise ValueError("CNN pooling needs at least two time samples per window.")

    configurations = {"all_electrodes": list(range(len(channels)))}
    if compare_regions == "yes":
        for region, indices in region_indices.items():
            if len(indices) > 0:
                configurations[region] = indices
        for region, indices in region_indices.items():
            if len(indices) >= 4:
                configurations[region + "_four"] = [indices[round(i * (len(indices) - 1) / 3)] for i in range(4)]

    configuration_rows = [{"configuration": name, "electrode": channels[i]} for name, indices in configurations.items() for i in indices]
    pd.DataFrame(configuration_rows).to_csv(os.path.join(output, "electrode_configurations.csv"), index=False)

    validation_scores, training_history = train_cnns(
        output, records, fdf, all_windows, channels, configurations, epochs, device, sfreq, time, lf, hf)

    evaluate_cnns(output, fdf, all_windows, channels, configurations, device, validation_scores)


if __name__ == "__main__":
    run()
