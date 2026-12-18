import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import joblib
import importlib
_cnn = importlib.import_module("07_cnn")
EEGCNN = _cnn.EEGCNN
recording_scores = _cnn.recording_scores
calculate_metrics = _cnn.calculate_metrics
save_scores = _cnn.save_scores


def evaluate_cnns(output, fdf, all_windows, channels, configurations, device, validation_scores):
    validation_scores = pd.concat(validation_scores, ignore_index=True)
    validation_metrics = calculate_metrics(validation_scores, configurations)
    validation_metrics.to_csv(os.path.join(output, "cnn_validation_metrics.csv"), index=False)
    print("\nValidation comparison:")
    print(validation_metrics.to_string(index=False))

    test_configurations = ["all_electrodes"]
    if len(configurations) > 1:
        candidates = validation_metrics[(validation_metrics["model"] == "CNN + SVM") &
                                        (validation_metrics["configuration"] != "all_electrodes")]
        candidates = candidates.sort_values(["balanced_accuracy", "FAR", "electrodes", "configuration"],
                                           ascending=[False, True, True, True])
        best_region = candidates.iloc[0]["configuration"]
        test_configurations.append(best_region)
        candidates.head(1).to_csv(os.path.join(output, "selected_region.csv"), index=False)
        print("Selected using validation:", best_region)
        print("Electrodes:", [channels[i] for i in configurations[best_region]])

    test_scores = []
    for name in test_configurations:
        indices = configurations[name]
        for seed in [42, 43, 44]:
            for sid in sorted(fdf["subject_id"].unique()):
                filename = os.path.join(output, "models", f"{name}_{seed}_{sid}")
                saved = torch.load(filename + ".pt", map_location="cpu", weights_only=True)
                model = EEGCNN(len(indices)).to(device)
                model.load_state_dict(saved["state_dict"])
                model.eval()
                ex = (all_windows[(fdf["split"] == "test").to_numpy()][:, indices, :] - saved["mean"].numpy()) / saved["std"].numpy()
                ex = torch.tensor(ex, dtype=torch.float32, device=device)
                with torch.no_grad():
                    cnn_scores = model(ex).cpu().numpy()[:, 0]
                    test_features = model.features(ex).cpu().numpy()
                head = joblib.load(filename + ".joblib")
                svm_scores = head["svm"].decision_function(head["scaler"].transform(test_features))
                for model_name, scores in [("CNN", cnn_scores), ("CNN + SVM", svm_scores)]:
                    table = recording_scores(fdf, scores, (fdf["split"] == "test").to_numpy(), sid)
                    threshold = saved["thresholds"][model_name]
                    test_scores.append(save_scores(table, threshold, name, model_name, seed, sid, "test"))

    test_scores = pd.concat(test_scores, ignore_index=True)
    test_scores.to_csv(os.path.join(output, "cnn_test_scores.csv"), index=False)
    test_metrics = calculate_metrics(test_scores, configurations)
    test_metrics.to_csv(os.path.join(output, "cnn_test_metrics.csv"), index=False)
    print("\nFinal test results:")
    print(test_metrics.to_string(index=False))

    for split_name, scores in [("validation", validation_scores), ("test", test_scores)]:
        per_seed = []
        for seed in [42, 43, 44]:
            table = calculate_metrics(scores[scores["seed"] == seed], configurations)
            table.insert(0, "seed", seed)
            per_seed.append(table)
        pd.concat(per_seed, ignore_index=True).to_csv(os.path.join(output, f"cnn_{split_name}_per_seed.csv"), index=False)

    plt.figure(figsize=(10, 5))
    for model_name in ["CNN", "CNN + SVM"]:
        table = test_metrics[test_metrics["model"] == model_name]
        plt.plot(table["configuration"], table["balanced_accuracy"] * 100, marker="o", label=model_name)
    plt.ylabel("Test balanced accuracy (%)")
    plt.ylim(0, 100)
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(output, "cnn_test_comparison.png"))
    plt.close()

    print("Saved results to:", os.path.abspath(output))
    print("Seeds repeat the same people and recordings; they are not new participants.")
    print("A selected scalp group is a candidate for further testing, not a proven brain source.")
    print("Artifact-flagged windows were retained. Review them before making performance claims.")
