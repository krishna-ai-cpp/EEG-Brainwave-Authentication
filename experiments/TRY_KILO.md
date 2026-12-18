# Try Kilo Code on this EEG project

Open Kilo Code (left activity bar in VS Code) → model `freeai/auto-coding`.

## Trial 1 — read-only (safe, do this first)
Paste:

> Read README.md, 10_main.py and hello.py. Explain in simple order how data flows
> through 01_config → 02_manifest → 03_features → 04_summaries → 05_electrodes →
> 06_svm. Do not modify any files.

## Trial 2 — small safe coding task
Paste:

> In 06_svm.py, add a short docstring to the main function explaining its inputs,
> outputs, and that the split is grouped by recording/session. Change nothing else.

## Trial 3 — run only the SVM baseline (no CNN)
In the VS Code terminal (WSL):

```bash
cd ~/dev/EEG_Project
.region-venv/bin/python -B hello.py
```

Inputs for your existing 4-person data: press Enter for the folder
(`professor_data/recordings.csv`), give a NEW output folder name when asked,
and stop / skip Step 3 (CNN) if prompted — SVM baseline is Step 2.

## Notes
- Python with all packages: `.region-venv/bin/python` (system python3 has no sklearn)
- Total code is ~775 lines — well inside the model's 32k context
- Use `freeai/auto-reasoning` for debugging/train-quality questions
