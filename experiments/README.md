# EEG project — hello.py

Run the script normally. It asks for inputs, like the earlier version.

```bash
cd /home/krishna/dev/EEG_Project
.region-venv/bin/python -B hello.py
```

There is one project Python file: hello.py. Read it from top to bottom.
The code uses ordinary input prompts, loops, pandas CSV tables and matplotlib.
It does not generate HTML or JSON or require command-line subcommands.

## Read these steps in order

1. STEP 1a: enter the recording folder, a NEW output folder, filter frequencies,
   window length, and artifact threshold.
2. STEP 1b: read recordings.csv or find recordings and ask for subject/group IDs.
3. STEP 1c: load EEG, check channels and sampling rate, filter, divide into windows,
   and calculate mean, standard deviation and variance for each channel.
4. STEP 1d: save the CSV tables and previews. Print the number of electrodes,
   people, and exact recording duration per person. Print the electrode groups.
5. STEP 2: keep recording/session groups separate; train the original statistics
   + SVM baseline. Choose its threshold on validation and measure test results.
6. STEP 3: optionally train the PyTorch CNN. You can use all electrodes only, or
   compare the seven regions and fixed four-electrode subsets too.
7. STEP 3a: train with three seeds, use validation loss for early stopping, and
   fit an SVM on the CNN's learned features. Save validation scores as CSV.
8. STEP 3b: choose a reduced electrode configuration using validation CNN+SVM
   results, then test that configuration and the full-channel baseline.

The data preparation, grouped split and original statistics-SVM calculations
follow the earlier saved script. With three recordings per person, the original
random_state=42 split gives one recording in each part. This differs from the
later fixed R03/R07/R11 protocol; older result folders still describe their own
runs and must not be attributed to a new run of this simplified script.

## Inputs for the existing four-person data

- EEG folder: press Enter to use professor_data/recordings.csv, which points to
  the existing 12 files. These are public recordings, not new lab acquisitions.
- Results folder: enter a NEW folder, or press Enter for beginner_results.
- Low frequency: 1
- High frequency: 40
- Window time: 2
- Artifact threshold: press Enter for 150 microvolts.

The original artifact-review question is retained. The existing data previously
flagged 729 of 738 windows. Answer yes only after investigating those flags;
otherwise the script stops before fitting. Preprocessing summaries remain saved.
For the optional CNN step, enter yes, choose an epoch limit (30 by default), then
enter yes if you want the region comparison.

## The main variables

- folder / output: input recordings and new results directory.
- channels / sfreq: electrode names and samples per second.
- lf / hf / time: filter bounds and window duration in seconds.
- windows: short filtered EEG segments.
- fdf: one CSV feature row per window, with its subject and recording group.
- train / validation / test: masks selecting windows from each recording split.
- tx / vx / ex: normalized CNN inputs for training, validation and testing.
- model: the PyTorch CNN; optimizer updates its weights.
- loss: training prediction error; val_loss chooses the best training epoch.
- svm: the classifier trained on statistical features or CNN features.
- threshold: a validation-selected score cutoff for accepting a claimed person.

## What the CNN does

Input -> convolution -> ReLU -> batch normalization -> pooling -> convolution
-> ReLU -> batch normalization -> time average -> 16 learned features
-> dropout -> final genuine score.

For each claimed person, that person's recordings are label 1 and the other
participants are label 0. The CNN+SVM path feeds the learned 16 features to an SVM;
it does not average CNN and SVM scores. Training statistics and feature scalers
are fitted on training data only. Seeds repeat the same people and recordings.

## Files written by a run

CSV: features, quality checks, people/durations, electrodes, split, training
history, validation/test scores and metrics. PNG: signal previews and plots.
NPY: filtered windows. PT: PyTorch weights and normalization. JOBLIB: trained
SVM and feature scaler. Model files are necessary to reuse trained models.

Only load model files you trust. The new script trains and tests in one run;
it has no separate prediction command or automatic download/reporting system.
The older expanded implementation and old original versions are preserved as ZIP
archives. Existing data, checkpoints and result folders have not been deleted.
