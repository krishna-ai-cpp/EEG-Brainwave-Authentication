# What changed for SVM

Cell 1 and Cell 2 are exactly unchanged from eeg_authentication_three_cells.ipynb. Original files are untouched.

Replace only Cell 3 with eeg_svm_cell3.py, or use eeg_ann_svm_three_cells.ipynb.

Removed from Cell 3: manually entered ANN probability threshold, direct final ANN prediction, sigmoid/softmax claimed-score extraction, mean probability accept/reject rule.

Added instead: read learned features from the ANN's last hidden block; scale these using training features only; fit a binary SVC for the claimed identity (1) versus all other enrolled training identities (0); compute mean SVM decision margin for the separate recording; accept when positive, reject otherwise. This is one shared ANN plus a binary SVM fitted for each requested identity, not a single multiclass identity SVM. It trains on x_train/y_train only, not validation, test or the check recording. Dropout and BatchNormalization operate in inference mode during predict; no ANN weights are retrained here.

Kept: input/loading of the separate EEG, claimed-label check, channel and sample-rate checks, finite-number checks, training filter/window settings, mean/std/variance extraction, training feature column order, and original StandardScaler transformation. SVM cannot replace these operations. The new code is needed to connect the ANN and SVM; deleting everything added would also remove verification.

The ANN final output remains in Cell 2 because supervised ANN training uses it. It is bypassed for Cell 3's SVM decision, not deleted from the trained ANN. Cell 2's printed predictions remain ANN predictions. There is no claimed improvement or measured hybrid accuracy.

The default margin boundary zero is still a decision threshold; removing the probability threshold prompt does not remove the need for security validation. Mean window margins define the recording-level demonstration rule. Validate recording-level genuine/impostor scores and choose a security operating point before evaluation. The score is not a probability. An unseen impostor can still get accepted.

The original random window split was deliberately retained. It is not a valid authentication evaluation on independent recordings. Reserve entire recordings before any ANN/SVM fitting and validate on separate genuine/impostor data before making performance claims. Never count a training recording loaded via the BI selector as a genuine held-out authentication result.

Reader coverage remains EDF/FIF uploads plus BI2015a/BI2015b. Other datasets require compatible readers, correct labels, channels, sampling rate, units and electrode references. Dataset-scoped labels are not a verified global person mapping.

Validation: syntax and notebook/source matching passed; Cells 1 and 2 were checked unchanged. Synthetic tests covered training-only claim-versus-other labels, the hidden-layer connection, positive/negative/zero-margin accept/reject decisions and early rejection of an unenrolled claim. Real NumPy/pandas feature processing ran with mocked MNE, TensorFlow and sklearn. Actual SVC fitting, ANN feature inference, Colab execution and biometric performance remain untested.

Reference methods:
https://keras.io/guides/sequential_model/
https://scikit-learn.org/stable/modules/generated/sklearn.svm.SVC.html
