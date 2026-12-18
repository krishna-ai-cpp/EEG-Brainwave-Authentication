import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import roc_curve, roc_auc_score, accuracy_score


def run_svm(output, fdf, channels, total_flagged):
    col = [f"{stat}_{ch}" for stat in ("mean", "std", "var") for ch in channels]

    if not np.isfinite(fdf[col].to_numpy()).all() or fdf.isna().any().any():
        raise ValueError("Missing or invalid values: review Step 1.")
    if fdf["subject_id"].nunique() < 2:
        raise SystemExit("Need at least two people for genuine-versus-impostor evaluation.")

    counts = fdf.groupby("subject_id")["group_id"].nunique()
    if (counts < 3).any():
        message = ("SVM not fitted: need at least 3 independent recordings/session groups per person. Found: "
                   + str(counts.to_dict()))
        with open(os.path.join(output, "baseline_status.txt"), "w", encoding="utf-8") as status_file:
            status_file.write(message)
        raise SystemExit(message)

    if total_flagged > 0:
        reviewed = input("Review recording previews/window_checks.csv. Have the artifact flags been investigated? Type yes to continue: ").strip().lower()
        if reviewed != "yes":
            raise SystemExit("Review artifacts before fitting the baseline. No windows were automatically removed.")

    fdf["split"] = ""
    for sid, group in fdf.groupby("subject_id", sort=True):
        groups = sorted(group["group_id"].unique())
        train_groups, test_groups = train_test_split(groups, test_size=0.2, random_state=42)
        train_groups, val_groups = train_test_split(train_groups, test_size=0.2, random_state=42)
        train_rows = group.index[group["group_id"].isin(train_groups)]
        val_rows = group.index[group["group_id"].isin(val_groups)]
        test_rows = group.index[group["group_id"].isin(test_groups)]
        fdf.loc[train_rows, "split"] = "train"
        fdf.loc[val_rows, "split"] = "validation"
        fdf.loc[test_rows, "split"] = "test"

    if (fdf.groupby("group_id")["split"].nunique() > 1).any():
        raise SystemExit("A shared session group crossed splits. Use a coordinated session protocol before evaluation.")
    assert (fdf.groupby("recording_id")["split"].nunique() == 1).all()
    fdf[["recording_id", "subject_id", "group_id", "split"]].drop_duplicates().to_csv(
        os.path.join(output, "recording_split.csv"), index=False)

    train = fdf["split"] == "train"
    validation = fdf["split"] == "validation"
    test = fdf["split"] == "test"
    s = StandardScaler()
    x_train = s.fit_transform(fdf.loc[train, col])
    x_val = s.transform(fdf.loc[validation, col])
    x_test = s.transform(fdf.loc[test, col])
    y_train = fdf.loc[train, "subject_id"].to_numpy()

    results = []
    all_scores = []
    plt.figure(figsize=(6, 5))
    for sid in sorted(fdf["subject_id"].unique()):
        svm_y_train = (y_train == sid).astype(int)
        svm = SVC(kernel="rbf", C=1.0, gamma="scale", class_weight="balanced")
        svm.fit(x_train, svm_y_train)

        val_table = fdf.loc[validation, ["recording_id", "subject_id"]].copy()
        val_table["score"] = svm.decision_function(x_val)
        val_table = val_table.groupby(["recording_id", "subject_id"], as_index=False)["score"].mean()
        val_y = (val_table["subject_id"] == sid).astype(int).to_numpy()

        far, true_acceptance, thresholds = roc_curve(val_y, val_table["score"], drop_intermediate=False)
        frr = 1 - true_acceptance
        finite = np.isfinite(thresholds)
        valid_thresholds = thresholds[finite]
        difference = np.abs(far[finite] - frr[finite])
        chosen = np.argmin(difference)
        threshold = float(valid_thresholds[chosen])

        test_table = fdf.loc[test, ["recording_id", "subject_id"]].copy()
        test_table["score"] = svm.decision_function(x_test)
        test_table = test_table.groupby(["recording_id", "subject_id"], as_index=False)["score"].mean()
        test_y = (test_table["subject_id"] == sid).astype(int).to_numpy()
        accepted = (test_table["score"].to_numpy() >= threshold).astype(int)
        test_far = float(accepted[test_y == 0].mean())
        test_frr = float((1 - accepted[test_y == 1]).mean())

        test_roc_far, test_tpr, test_thresholds = roc_curve(test_y, test_table["score"], drop_intermediate=False)
        test_roc_frr = 1 - test_tpr
        k = np.argmin(np.abs(test_roc_far - test_roc_frr))
        eer_approx = float((test_roc_far[k] + test_roc_frr[k]) / 2)

        results.append({
            "claimed_subject": sid,
            "validation_threshold": threshold,
            "test_genuine_recordings": int((test_y == 1).sum()),
            "test_impostor_recordings": int((test_y == 0).sum()),
            "FAR": test_far,
            "FRR": test_frr,
            "EER_approx": eer_approx,
            "ROC_AUC": roc_auc_score(test_y, test_table["score"]),
            "accuracy": accuracy_score(test_y, accepted),
        })

        for split_name, scores in [("validation", val_table), ("test", test_table)]:
            scores = scores.copy()
            scores["claimed_subject"] = sid
            scores["genuine"] = (scores["subject_id"] == sid).astype(int)
            scores["threshold"] = threshold
            scores["accepted"] = (scores["score"] >= threshold).astype(int)
            scores["split"] = split_name
            all_scores.append(scores)
        plt.plot(test_roc_far, test_tpr, label=sid)

    metrics = pd.DataFrame(results)
    metrics.to_csv(os.path.join(output, "svm_metrics.csv"), index=False)
    pd.concat(all_scores, ignore_index=True).to_csv(os.path.join(output, "svm_recording_scores.csv"), index=False)
    plt.plot([0, 1], [0, 1], "--", color="gray")
    plt.xlabel("False acceptance rate")
    plt.ylabel("True acceptance rate")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(output, "svm_test_roc.png"))
    plt.close()

    print(metrics.to_string(index=False))
    print("Macro means:", metrics[["FAR", "FRR", "EER_approx", "ROC_AUC", "accuracy"]].mean().to_dict())
    print("Rates are fractions (0.05 means 5%). Interpret alongside the recording counts.")

    return fdf
