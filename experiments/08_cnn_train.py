import os
import copy
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import TensorDataset, DataLoader
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
import joblib
import importlib
_cnn = importlib.import_module("07_cnn")
EEGCNN = _cnn.EEGCNN
recording_scores = _cnn.recording_scores
validation_threshold = _cnn.validation_threshold
save_scores = _cnn.save_scores


def train_cnns(output, records, fdf, all_windows, channels, configurations, epochs, device, sfreq, window_time, lf, hf):
    seeds = [42, 43, 44]
    validation_scores = []
    training_history = []
    checkpoint_folder = os.path.join(output, "models")
    os.makedirs(checkpoint_folder)

    for name, indices in configurations.items():
        x = all_windows[:, indices, :]

        train_mask = (fdf["split"] == "train").to_numpy()
        mean = x[train_mask].mean(axis=(0, 2), keepdims=True)
        std = x[train_mask].std(axis=(0, 2), keepdims=True)
        std = np.maximum(std, 1e-8)
        tx = torch.tensor((x[train_mask] - mean) / std, dtype=torch.float32)
        val_mask = (fdf["split"] == "validation").to_numpy()
        vx = torch.tensor((x[val_mask] - mean) / std, dtype=torch.float32, device=device)

        for seed in seeds:
            for sid in sorted(fdf["subject_id"].unique()):
                torch.manual_seed(seed)
                y_train = (fdf.loc[fdf["split"] == "train", "subject_id"].to_numpy() == sid).astype(np.float32)
                y_val = (fdf.loc[fdf["split"] == "validation", "subject_id"].to_numpy() == sid).astype(np.float32)
                ty = torch.tensor(y_train[:, None])
                vy = torch.tensor(y_val[:, None], device=device)

                dataset = TensorDataset(tx, ty)
                loader = DataLoader(dataset, batch_size=32, shuffle=True,
                                    generator=torch.Generator().manual_seed(seed))
                model = EEGCNN(len(indices)).to(device)
                optimizer = torch.optim.Adam(model.parameters(), lr=0.001, eps=1e-7)
                loss_function = nn.BCELoss(reduction="none")

                genuine_weight = len(y_train) / (2 * np.sum(y_train == 1))
                impostor_weight = len(y_train) / (2 * np.sum(y_train == 0))
                val_weights = np.where(y_val == 1, len(y_val) / (2 * np.sum(y_val == 1)),
                                       len(y_val) / (2 * np.sum(y_val == 0)))
                val_weights = torch.tensor(val_weights[:, None], dtype=torch.float32, device=device)
                best_loss = float("inf")
                best_weights = None
                waiting = 0

                for epoch in range(epochs):
                    model.train()
                    for windows, labels in loader:
                        windows = windows.to(device)
                        labels = labels.to(device)
                        optimizer.zero_grad()
                        prediction = model(windows)
                        weights = torch.where(labels == 1, genuine_weight, impostor_weight)
                        loss = (loss_function(prediction, labels) * weights).mean()
                        if not torch.isfinite(loss):
                            raise ValueError("Training loss is not finite. Check the data.")
                        loss.backward()
                        optimizer.step()

                    model.eval()
                    with torch.no_grad():
                        val_loss = float((loss_function(model(vx), vy) * val_weights).mean())
                    if not np.isfinite(val_loss):
                        raise ValueError("Validation loss is not finite. Check the data.")
                    training_history.append({"configuration": name, "seed": seed,
                                             "claimed_subject": sid, "epoch": epoch + 1,
                                             "validation_loss": val_loss})
                    if val_loss < best_loss - 1e-6:
                        best_loss = val_loss
                        best_weights = copy.deepcopy(model.state_dict())
                        waiting = 0
                    else:
                        waiting += 1
                    if waiting >= 6:
                        break

                model.load_state_dict(best_weights)
                model.eval()
                with torch.no_grad():
                    train_features = model.features(tx.to(device)).cpu().numpy()
                    val_features = model.features(vx).cpu().numpy()
                    cnn_scores = model(vx).cpu().numpy()[:, 0]

                scaler = StandardScaler()
                scaled_train = scaler.fit_transform(train_features)
                scaled_val = scaler.transform(val_features)
                svm = SVC(kernel="rbf", C=1.0, gamma="scale", class_weight="balanced")
                svm.fit(scaled_train, y_train)
                svm_scores = svm.decision_function(scaled_val)

                thresholds = {}
                for model_name, scores in [("CNN", cnn_scores), ("CNN + SVM", svm_scores)]:
                    table = recording_scores(fdf, scores, val_mask, sid)
                    threshold = validation_threshold(table)
                    thresholds[model_name] = threshold
                    validation_scores.append(save_scores(table, threshold, name, model_name, seed, sid, "validation"))

                filename = os.path.join(checkpoint_folder, f"{name}_{seed}_{sid}")
                torch.save({"state_dict": model.state_dict(), "mean": torch.tensor(mean),
                            "std": torch.tensor(std), "channels": [channels[i] for i in indices],
                            "thresholds": thresholds, "claimed_subject": sid,
                            "sampling_hz": sfreq, "window_seconds": window_time,
                            "low_hz": lf, "high_hz": hf}, filename + ".pt")
                # fill sampling/window/freq from closure not available; main should patch? We'll store via separate? 
                joblib.dump({"scaler": scaler, "svm": svm}, filename + ".joblib")
                print(name, "seed", seed, sid, "epochs:", epoch + 1, "best validation loss:", round(best_loss, 4))

    pd.DataFrame(training_history).to_csv(os.path.join(output, "cnn_training_history.csv"), index=False)
    pd.concat(validation_scores, ignore_index=True).to_csv(os.path.join(output, "cnn_validation_scores.csv"), index=False)

    return validation_scores, training_history
