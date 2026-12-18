# Changes for automatic Brain Invaders processing

This version replaces the repeated EDF path workflow with one run over every selected Brain Invaders subject and recording. It supports BI2015b and BI2015a through MOABB. It does not ask for a file path or train after only the first subject. The installation/dataset-selection cell is run once, then the processing/training cell is run once.

## Preserved from your script

- Mean/std/variance feature calculations and concatenation.
- Non-overlapping windows and feature column naming.
- One feature CSV per recording, followed by combined training data.
- LabelEncoder and training-only StandardScaler fitting.
- The complete original label/ANN section: Dense 64/32/16, ReLU, BatchNormalization, Dropout(0.5), conditional sigmoid/softmax output, corresponding loss and prediction branch.
- Adam, 100 maximum epochs, batch size 32, early stopping patience 10 and restoration of best weights.
- The previously calculated class weights remain as in your original code; they have not been newly applied to training. No random seed or extra hidden layer has been added.

## Required changes

- Cell 1 installs the required packages and selects BI2015b/BI2015a and subjects, rather than uploading EDF files. BI2015b/all are the defaults; 1,2,3 is an optional small preliminary check, not a complete 44-subject result.
- Cell 2 receives frequency/window settings once. It downloads one subject at a time and uses nested loops over all returned sessions and runs. MOABB separates the two participants in each paired BI2015b recording.
- Subject identities come from MOABB subject numbers. Sessions and runs are retained separately. EEG selection excludes the stimulus channel, producing 96 statistical features from 32 EEG channels.
- CSVs are saved to a dataset/settings-specific folder. Only CSVs generated in the current pass are combined; previous EDF files and partial runs are not automatically mixed in.
- NaN/Inf data/settings are rejected. Downloads/invalid recordings can still cause errors; there is no intentionally failing first-subject training step.
- Complete recordings are split within each subject for training/validation/testing. The two original 20% parameters and random state 42 are retained, but they apply to recording counts. Four recordings give two training, one validation and one test; three give one in each partition. Every identity appears in all partitions.
- Existing plots are shown for the first recording only, avoiding hundreds of plots for all subjects.
- An ANN test-accuracy print is appended to the original prediction section. SVM is not implemented in this version.

## Colab use

Open `bi_batch_two_cells.ipynb` in Colab. Run Cell 1 and press Enter for BI2015b, then Enter for all available subjects. Run Cell 2 once, and enter your chosen low frequency, high frequency and window duration. Using 2 Hz, 30 Hz and 2 seconds is an example consistent with your earlier settings, not a claim of the optimal preprocessing band. Use identical settings throughout an experiment.

There is no manual EDF upload or individual file-path prompt. Source files are downloaded through MOABB and cached. The all-subject experiment needs sufficient storage, internet access and runtime time. If Colab requests a package-related restart, restart and run Cell 1 again. This script re-extracts features when rerun; it is not a checkpoint/resume framework.

## Verification

Both code cells pass syntax checks and match the notebook. Synthetic orchestration checks execute the delivered processing code using real numpy/pandas, but mocked dataset, MNE, sklearn and TensorFlow components. These checks cover 2, 3 and 44 subjects, exactly three processing-setting prompts, all recordings processed before a single training call, 96 features, correct binary/multiclass branches, exclusion of a stale EDF CSV and disjoint recording partitions.

These are not end-to-end dataset or model tests. Real downloads, filtering/PSD, sklearn transforms and TensorFlow training have not been run here, and no real-data accuracy is claimed. Test performance measures enrolled-person identification on held-out recordings; it does not establish accuracy for unknown identities.

## References

- [MOABB BI2015b documentation](https://moabb.neurotechx.com/docs/generated/moabb.datasets.BI2015b.html)
- [MOABB BI2015a documentation](https://moabb.neurotechx.com/docs/generated/moabb.datasets.BI2015a.html)
