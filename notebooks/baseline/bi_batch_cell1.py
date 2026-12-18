# CELL 1 — run once to install packages and choose the dataset.
import sys
import subprocess

subprocess.check_call([
    sys.executable, "-m", "pip", "install", "-q",
    "moabb", "tensorflow", "matplotlib", "pandas"
])

from moabb.datasets import BI2015a, BI2015b

name = input("Dataset (BI2015a or BI2015b; Enter for BI2015b): ").strip().lower()

if name in ["", "bi2015b"]:
    dataset = BI2015b()
    dataset_name = "BI2015b"
elif name == "bi2015a":
    dataset = BI2015a()
    dataset_name = "BI2015a"
else:
    raise ValueError("Enter BI2015a or BI2015b.")

print("Available subjects:", dataset.subject_list)
print("Number available:", len(dataset.subject_list))

choice = input("Subjects (Enter for all, or type 1,2,3 for a small check): ").strip().lower()

if choice in ["", "all"]:
    subjects = list(dataset.subject_list)
else:
    subjects = [int(n.strip()) for n in choice.split(",") if n.strip()]

if len(subjects) < 2:
    raise ValueError("Select at least two subjects.")
if len(subjects) != len(set(subjects)):
    raise ValueError("Enter each subject only once.")
if not set(subjects).issubset(set(dataset.subject_list)):
    raise ValueError("Choose subjects from the available list.")

subjects = sorted(subjects)
print("Selected dataset:", dataset_name)
print("Selected subjects:", subjects)
print("Run Cell 2 once. It processes all selected recordings, then trains the ANN.")

