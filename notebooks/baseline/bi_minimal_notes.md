# Minimal BI dataset adaptation

Start with BI2015a subjects 1 and 2: run Cell 1, then Cell 2. Enter your filter frequencies and window duration once. The loader downloads recordings; the first download needs network access and may take time. No EDF upload/path is needed.

To select all subjects, change subjects = [1, 2] to subjects = []. To combine BI2015a and BI2015b in one training run, change datasets = [BI2015a()] to datasets = [BI2015a(), BI2015b()]. Start small before requesting all downloads.

Preserved from eeg_cell2_minimal_fixed.py: imports, EEG inspection, PSD and statistics plots, non-overlapping windowing, mean/std/variance calculations, concatenation, CSV metadata structure, random window-based train/validation/test splits, StandardScaler, LabelEncoder, hidden ANN layers, Dropout, BatchNormalization, EarlyStopping, optimiser, epochs, batch size, and prediction decoding. Class weights are still calculated but not passed to fit, as in the original. SVC is still imported but no new SVM stage is added.

Necessary changes: install/use MOABB as a dataset reader instead of the EDF upload/input; loop over datasets, subjects and recordings; ask processing settings once; keep a session/run identifier in the existing run_id; include dataset name in subject_id; align channel order; read only feature files created in the current run; stop on invalid numerical data. Multiclass output/loss/prediction handling retains the earlier minimal corrections.

Names such as BrainInvaders2015a_S001 and BrainInvaders2015b_S001 are separate dataset-participant labels. They do not establish that those participants are different biological people. No cross-dataset person mapping is assumed.

Limitations: this is a closed-set ANN for the selected labelled participants, not an unknown-person detector or universal future-dataset reader. Additional formats require compatible loaders and matching EEG channels/preprocessing. The original window-level random split is intentionally retained; windows from one recording can appear in multiple splits, so accuracy is not evidence of held-out-recording or held-out-dataset generalisation. Plots are retained for every recording and may produce substantial output for all subjects.

Validation: Python syntax and notebook/source matching passed. Synthetic checks passed for one dataset with 2 and 43 participant labels, and two datasets with 4 participant labels. These executed the delivered loop and feature calculations with real NumPy/pandas and mocked dataset/MNE/sklearn/TensorFlow operations. All selected recordings were processed before one model fit. Feature calculations, random splits, label encoding and ANN training source were checked against the minimally fixed original. No real download, MNE filtering, sklearn run or TensorFlow training was performed locally.
