# CELL 1 — run once.
%pip -q install mne tensorflow numpy matplotlib pandas scikit-learn moabb

from moabb.datasets import BI2015a, BI2015b

datasets = [BI2015a()]
# To train one ANN using both datasets, use:
# datasets = [BI2015a(), BI2015b()]

subjects = [1, 2]
# For all available subjects in each dataset, use:
# subjects = []

print("Run Cell 2 once. No EDF upload or file path is needed.")
