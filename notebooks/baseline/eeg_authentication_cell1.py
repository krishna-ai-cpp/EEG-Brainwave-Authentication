# CELL 1 — choose the EEG data.
%pip -q install mne tensorflow numpy matplotlib pandas scikit-learn moabb

from google.colab import files
from moabb.datasets import BI2015a, BI2015b

choice = input("Data source: files, BI2015a, BI2015b, or both: ").strip().lower()
eeg_files = {}

if choice == "files":
    data_name = input("Dataset name (letters, numbers or underscores): ").strip()
    if not data_name or not data_name.replace("_", "").isalnum():
        raise ValueError("Enter a dataset name using letters, numbers or underscores.")

    print("Upload training EEG recordings in EDF or FIF format.")
    uploaded = files.upload()

    for path in uploaded:
        if not path.lower().endswith((".edf", ".fif", ".fif.gz")):
            raise ValueError("This reader supports EDF and FIF files.")
        subject = input(f"Subject ID for {path} (e.g., S001): ").strip()
        if not subject or not subject.replace("_", "").isalnum():
            raise ValueError("Enter a subject ID using letters, numbers or underscores.")
        if subject not in eeg_files:
            eeg_files[subject] = []
        eeg_files[subject].append(path)

    datasets = [None]
    subjects = []

elif choice in ["bi2015a", "bi2015b", "both"]:
    if choice == "bi2015a":
        datasets = [BI2015a()]
    elif choice == "bi2015b":
        datasets = [BI2015b()]
    else:
        datasets = [BI2015a(), BI2015b()]

    subjects = [1, 2]
    # Change to subjects = [] for all available subjects.
else:
    raise ValueError("Choose files, BI2015a, BI2015b, or both.")

print("Run Cell 2 to process the recordings and train your ANN.")
