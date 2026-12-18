# Review through point 5

Reviewed the complete pasted Cell 2 and the saved Cell 1 that uploads EDF files. The pasted Python syntax is valid. The main problems are dataset compatibility, training labels/output/loss, and evaluation logic rather than a Python compilation failure.

The corrected notebook has two code cells. It targets BI2015a/BI2015b subject identification, and stops after ANN subject predictions and ANN test accuracy. It does not implement the ANN-feature SVM stage.

| Section | Finding in the supplied code | Correction |
| --- | --- | --- |
| Cell 1 / loading | EDF upload and `read_raw_edf` do not load the original Brain Invaders MATLAB recordings. | Cell 1 selects the dataset and subjects. Cell 2 uses MOABB to load a chosen subject, session and run as MNE Raw data. Downloads are cached by MOABB. |
| Identity labels | Slicing the first four filename characters works for the old S001 EEG filenames but is not a valid Brain Invaders identity mapping. | Use the selected MOABB subject number. Preserve session and run IDs independently. Stimulus Target/NonTarget labels are not the classification answers. |
| Channels | Brain Invaders Raw data can contain a stimulus channel as well as EEG. | Select only EEG; check 32 EEG channels and 512 Hz. This gives 96 statistical features, not 192. |
| Data checks | NaN/Inf values were printed but processing continued; NaN/Inf input settings could pass comparison checks. | Stop on non-finite signal/features; reject non-finite frequency and window settings. Keep the existing frequency/Nyquist and non-empty-window checks. |
| Filtering and PSD | No intrinsic syntax error; these steps depend on valid recordings and settings. | Keep the original MNE filtering and PSD operations. Missing channel-location warnings affect plot coloring, not subject labels. MOABB may supply events through a stimulus channel, so empty annotation lists alone do not mean failed loading. |
| Features | Mean, standard deviation and variance calculations are valid. Variance equals standard deviation squared for these population statistics, so they are redundant, but this is not a runtime error. | Keep all three statistics and the same feature extraction loops as requested. |
| Feature storage | Loading every root-level `_features.csv` can mix datasets, bands, window settings and incompatible channel columns. | Keep one CSV per recording, stored under a folder for its dataset/filter/window configuration. Check matching feature columns, valid metadata, duplicate windows and numerical values. Load only selected subjects for training. |
| Readiness | The exactly-two-subject guard rejects any multiclass dataset. Processing the first recording ends in an exception even though feature saving succeeded. | Wait normally until every selected subject's available recordings have been processed; then train. Require at least three complete recordings per subject for separate training, validation and test partitions. |
| Split | Random window splitting allows different windows from the same recording into training, validation and test. | Split complete session/run recordings within each subject using the existing 20% settings and random state 42. Every subject remains represented in all partitions. |
| Scaling | Fitting StandardScaler on training and transforming validation/test was already correct. | Preserve it. Metadata and identity labels are excluded from model features. |
| Labels | Integer encoding with LabelEncoder was already the appropriate approach, conditional on every validation/test subject occurring in training. | Preserve it; recording partitions guarantee that coverage. Print the class mapping. |
| ANN output/loss | The exactly-two-subject guard makes the softmax branch unreachable. Removing only that guard leaves binary cross-entropy paired with multiclass integer labels. | Always use one softmax output per encoded subject and sparse categorical cross-entropy. |
| Training | Class weights were calculated but never applied. Early stopping placement and separate validation data were correct. | Pass the calculated weights into `fit`; preserve Adam, 100 maximum epochs, batch size 32, patience 10 and restoration of best weights. Add a random seed. |
| Predictions | Flattening and thresholding work for one sigmoid probability per example, not multiclass softmax probabilities. | Choose the largest probability within each row using argmax, then decode the subject names. |

## What remains the same

- Sequential model; Dense 64, 32 and 16, each with ReLU, BatchNormalization and Dropout(0.5).
- Non-overlapping EEG windows; mean/std/variance per channel; concatenate into one feature vector.
- Interactive, one-recording-per-run processing; save CSV; combine features; split; scale; encode labels; train ANN; predict subjects.
- Original variable names and comment/block style retained where applicable. Original unused imports are retained.

The workflow is not literally identical: replacing EDF upload with dataset selection, adding session metadata/storage isolation, waiting for complete data and splitting recordings are required changes to finish points 1–5 correctly on Brain Invaders. No original user source file or existing output artifact was overwritten.

## How to run

1. Open `bi_subject_checked_two_cells.ipynb` in Google Colab.
2. Run Cell 1 once; enter BI2015a and initially 1,2,3. The available subject list comes from the installed dataset loader; do not assume a fixed class count from the paper.
3. Run Cell 2 for each selected subject's displayed session/run. Keep the same frequency bounds and window duration every time. This version asks for subject/session/run, not an EDF path.
4. Read the printed list of recordings still needed. Feature saving before all subjects are complete is expected; ANN training waits without a one-class exception.
5. Once all selected recordings are saved, the same Cell 2 run trains the ANN. Later repeat using all available subjects, and separately repeat for BI2015b.

Changing settings intentionally creates another feature folder. A progress message refers to the current settings only. Rerunning Cell 1 resets the in-memory recording checklist; revisit each selected subject in Cell 2 to rebuild it. Colab runtime deletion removes transient data, so save needed outputs before deleting the runtime.

## Verification and limits

- Both Python cells pass compile/syntax checks; the notebook has exactly two matching code cells with no saved execution outputs.
- Executed the delivered mean/std/variance and DataFrame blocks on synthetic EEG: 96 numerical features and four metadata columns.
- Executed the delivered readiness and partition blocks with synthetic three-subject data containing three or four recordings per subject. Confirmed no recording/window overlaps, complete window coverage and every subject in every split. Because sklearn is absent from the bundled local runtime, this test used an equivalent list splitter; actual sklearn execution is not claimed.
- Missing recordings, unknown recording inventories and fewer than three recordings correctly postpone training.
- Checked consistency of Dense 64/32/16, softmax output, sparse categorical loss and fit arguments.
- Actual MOABB downloads, MNE filtering/PSD, sklearn splitter/scaler and TensorFlow training have NOT been run on the real datasets here. Verify these in Colab; no accuracy or end-to-end success is claimed.

With three recordings per subject, the two 20% settings produce one train, one validation and one test recording, not exact 64/16/20 window proportions. Results are for identification among enrolled subjects using held-out recordings. This does not evaluate unknown-person identification; session/day separation depends on the selected recordings. The test result should be inspected after model choices are finished rather than used repeatedly to choose models.

## Official references

- [BI2015a](https://moabb.neurotechx.com/docs/generated/moabb.datasets.BI2015a.html)
- [BI2015b](https://moabb.neurotechx.com/docs/generated/moabb.datasets.BI2015b.html)
- [Keras categorical losses](https://keras.io/api/losses/probabilistic_losses/)
- [sklearn train_test_split](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.train_test_split.html)
