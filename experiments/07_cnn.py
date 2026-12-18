import numpy as np
import pandas as pd
import torch
from torch import nn
from sklearn.metrics import roc_curve, accuracy_score, balanced_accuracy_score
from sklearn.metrics import precision_score, recall_score, f1_score, confusion_matrix


class EEGCNN(nn.Module):
    def __init__(self, number_of_channels):
        super().__init__()
        self.conv1 = nn.Conv1d(number_of_channels, 16, kernel_size=7, padding=3)
        self.batch_norm1 = nn.BatchNorm1d(16, eps=0.001, momentum=0.01)
        self.pool = nn.MaxPool1d(kernel_size=2)
        self.conv2 = nn.Conv1d(16, 32, kernel_size=7, padding=3)
        self.batch_norm2 = nn.BatchNorm1d(32, eps=0.001, momentum=0.01)
        self.hidden = nn.Linear(32, 16)
        self.dropout = nn.Dropout(0.5)
        self.classifier = nn.Linear(16, 1)
        self.relu = nn.ReLU()
        self.sigmoid = nn.Sigmoid()

    def features(self, windows):
        values = self.relu(self.conv1(windows))
        values = self.batch_norm1(values)
        values = self.pool(values)
        values = self.relu(self.conv2(values))
        values = self.batch_norm2(values)
        values = values.mean(dim=2)
        return self.relu(self.hidden(values))

    def forward(self, windows):
        values = self.features(windows)
        values = self.dropout(values)
        return self.sigmoid(self.classifier(values))


def recording_scores(fdf, scores, split_rows, sid):
    table = fdf.loc[split_rows, ["recording_id", "subject_id"]].copy()
    table["score"] = scores
    table = table.groupby(["recording_id", "subject_id"], as_index=False)["score"].mean()
    table["genuine"] = (table["subject_id"] == sid).astype(int)
    return table


def validation_threshold(table):
    far, tpr, thresholds = roc_curve(table["genuine"], table["score"], drop_intermediate=False)
    finite = np.isfinite(thresholds)
    difference = np.abs(far[finite] - (1 - tpr[finite]))
    return float(thresholds[finite][np.argmin(difference)])


def save_scores(table, threshold, name, model_name, seed, sid, split_name):
    table = table.copy()
    table["threshold"] = threshold
    table["accepted"] = (table["score"] >= threshold).astype(int)
    table["configuration"] = name
    table["model"] = model_name
    table["seed"] = seed
    table["claimed_subject"] = sid
    table["split"] = split_name
    return table


def calculate_metrics(scores, configurations):
    rows = []
    for (name, model_name), table in scores.groupby(["configuration", "model"]):
        y = table["genuine"].to_numpy()
        predicted = table["accepted"].to_numpy()
        tn, fp, fn, tp = confusion_matrix(y, predicted, labels=[0, 1]).ravel()
        rows.append({"configuration": name, "model": model_name,
                     "electrodes": len(configurations[name]), "attempts": len(y),
                     "accuracy": accuracy_score(y, predicted),
                     "balanced_accuracy": balanced_accuracy_score(y, predicted),
                     "precision": precision_score(y, predicted, zero_division=0),
                     "recall": recall_score(y, predicted),
                     "F1": f1_score(y, predicted, zero_division=0),
                     "FAR": fp / (fp + tn), "FRR": fn / (fn + tp),
                     "TN": tn, "FP": fp, "FN": fn, "TP": tp})
    return pd.DataFrame(rows)
