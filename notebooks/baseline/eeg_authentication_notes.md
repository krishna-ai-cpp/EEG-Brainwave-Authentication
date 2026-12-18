# EEG identification with a separate authentication demonstration

Original files are untouched. The new notebook has three cells:
1. Reader selection: upload EDF/FIF files from an EEG dataset and enter their true subject IDs, or select BI2015a/BI2015b/both. More file formats still need a correct reader; MAT/CSV cannot be interpreted universally without their layout and units.
2. Existing processing and ANN. The calculations, statistics plots, splits, scaler, label encoder and entire ANN source remain as in bi_minimal_cell2.py. Added uploaded-file reader branch, source identifiers and sampling-rate consistency check. Each selected dataset currently needs at least two subjects.
3. Authentication demonstration: request a claimed enrolled identity, load another EEG recording, use the same channels, sample rate, filter, window duration, feature column order, training scaler and ANN. Average the claimed class's output across windows, then compare with a user-supplied threshold. Unknown claimed labels are rejected before inference. Sigmoid class zero uses 1-p; class one uses p; multiclass uses the claimed softmax column. This cell never fits a model or scaler.

Use Cell 1 then Cell 2 once; run Cell 3 for each check. A threshold such as 0.5 is only a demonstration choice, not a tested security threshold. A high softmax/sigmoid score can still come from an impostor. This is NOT reliable open-set detection, liveness detection or a deployment-ready biometric security system.

For evaluation, keep entire genuine recordings out of training and validate a threshold using separate genuine and impostor recordings. Freeze that threshold before measuring false acceptance and false rejection on another held-out set. The original random WINDOW split is preserved, so its accuracy is not a valid estimate of authentication on new recordings. Cell 3 permits loading a training recording for a walkthrough, but that result cannot be counted as authentication evidence. BI loader checks of trained subjects can reuse training recordings: use held-out recordings for evaluation.

Matching electrode names and sample rate is necessary, not sufficient: electrode reference, signal units, placement and acquisition/preprocessing must also be comparable. MNE readers produce signals in their documented units; do not feed unidentified raw CSV/MAT numbers. The code rejects differing channels or sampling rates rather than silently changing your pipeline. It does not automatically recognise new people; enrol them with labelled EEG and retrain.

Subject labels remain dataset-scoped. Equal local subject numbers across datasets are not assumed to refer to the same person or to different people. Use verified person mappings before claiming cross-dataset biological-person recognition. The upload branch handles one dataset name per run; the BI both option demonstrates pooled training. It is not an automatic arbitrary multi-dataset merger.

No SVM classifier, CNN, embedding system or new training architecture was added. SVC remains an unused import as before. Class weights remain calculated but unused as before.

Validation: syntax and notebook/source matching passed. Synthetic tests checked the uploaded-EDF training branch, single-BI and pooled-BI training branches, unchanged feature/split/ANN source, one model fit after processing, binary claim scores for both classes, multiclass claim scores, accept/reject decisions and rejection of an unenrolled claimed label before inference. NumPy/pandas calculations ran; EEG readers, dataset downloads, sklearn and TensorFlow were mocked. Real Colab downloads/training and genuine/impostor biometric performance were not tested.

Reader documentation:
https://mne.tools/stable/generated/mne.io.read_raw_edf.html
https://mne.tools/stable/generated/mne.io.read_raw_fif.html
