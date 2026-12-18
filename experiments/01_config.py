import os


def get_inputs(project_folder):
    folder = input("EEG folder (Enter for professor_data): ").strip().strip('"')
    if not folder:
        folder = os.path.join(project_folder, "professor_data")
    if not os.path.isdir(folder):
        raise FileNotFoundError(folder)

    output = input("Folder for NEW results (Enter for beginner_results): ").strip().strip('"') or os.path.join(project_folder, "beginner_results")
    if os.path.exists(output):
        raise FileExistsError("Choose a new results folder so earlier results stay unchanged.")
    os.makedirs(output)

    lf = float(input("Enter low frequency (Hz): "))
    hf = float(input("Enter high frequency (Hz): "))
    time = float(input("Enter window time (seconds): "))
    artifact_limit_uv = float(input("Peak-to-peak review limit in microvolts (Enter for 150): ") or "150")

    import numpy as np
    if not all(np.isfinite([lf, hf, time, artifact_limit_uv])):
        raise ValueError("Enter finite numbers.")
    if lf < 0 or lf >= hf or time <= 0 or artifact_limit_uv <= 0:
        raise ValueError("Check frequencies, window duration and review limit.")

    return folder, output, lf, hf, time, artifact_limit_uv
