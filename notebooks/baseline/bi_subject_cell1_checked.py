# CELL 1 — run once to choose the dataset and subjects.
import sys
import subprocess
import os

subprocess.check_call([
    sys.executable, "-m", "pip", "install", "-q",
    "moabb", "tensorflow", "matplotlib", "pandas"
])

from moabb.datasets import BI2015a, BI2015b

name = input("Enter dataset name (BI2015a or BI2015b): ").strip().lower()

if name == "bi2015a":
    dataset = BI2015a()
    dataset_name = "BI2015a"
elif name == "bi2015b":
    dataset = BI2015b()
    dataset_name = "BI2015b"
else:
    raise ValueError("Please enter BI2015a or BI2015b.")

print("Available subjects:", dataset.subject_list)
print("Number available:", len(dataset.subject_list))

choice = input("Enter subjects, e.g., 1,2,3, or enter all: ").strip().lower()

if choice == "all":
    subjects = list(dataset.subject_list)
else:
    subjects = [int(n.strip()) for n in choice.split(",") if n.strip()]

if len(set(subjects)) != len(subjects):
    raise ValueError("Enter each subject only once.")
if len(subjects) < 2:
    raise ValueError("Subject identification requires at least two subjects.")
if not set(subjects).issubset(set(dataset.subject_list)):
    raise ValueError("Choose subjects from the available subject list.")

subjects = sorted(subjects)
selected_subjects = [f"S{n:03d}" for n in subjects]

# Remember complete recording lists as each subject is loaded in Cell 2.
recordings_needed = {}
cached_subject = None
subject_data = None

print("Dataset:", dataset_name)
print("Selected subjects:", selected_subjects)
print("Run Cell 2 once for each session/run shown for each selected subject.")
print("Use the same frequencies and window duration for every recording.")
