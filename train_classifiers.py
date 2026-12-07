"""
Train and compare baseline classifiers on the preprocessed VeReMi data.

Setup
-----
* Split by SIMULATION, not by row: 20% of simulations of every attack type are held out
  as the test set (consecutive BSMs are near-identical -> a row split would leak).
* Train set : rows of data/processed/veremi_sample.parquet from training simulations
              (class-balanced sample).
* Test set  : random rows from the FULL data of the test simulations, so the test has
              the real class mix (~80% genuine / 20% fake).
* Two tasks : binary     -> label (0 genuine, 1 fake)
              multiclass -> attacker_type (0 benign, 1, 2, 4, 8, 16)

Outputs
-------
results/metrics_binary.csv, results/metrics_multiclass.csv
results/per_attack_recall_binary.csv   (how many fakes of each attack were caught)
results/confusion_*.png, results/feature_importance.png
models/<task>_<model>.joblib

Usage
-----
python train_classifiers.py                 # everything
python train_classifiers.py --quick         # small subset, to test the pipeline
python train_classifiers.py --models rf xgb # only some models
"""
import argparse
import json
import time
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             ConfusionMatrixDisplay, f1_score, precision_score,
                             recall_score, roc_auc_score)
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / "processed"
RES = ROOT / "results"
MODELS = ROOT / "models"
SEED = 42

# pos_x / pos_y are left out on purpose: in VeReMi the constant-position attacker is
# hard-coded to the same map coordinates in every simulation, so a model would just
# memorise "this location = fake", which does not generalise.
# Noise columns are all zero in VeReMi v1 -> dropped.
FEATURES = [
    "spd_x", "spd_y", "rssi_db", "delay", "speed", "heading", "dist_to_receiver",
    "dt", "displacement", "implied_speed", "speed_mismatch", "position_error",
    "acceleration", "heading_change", "dist_change_to_receiver", "rssi_change",
    "msg_index_in_pair", "is_first_in_pair",
    # v2: signal-strength consistency + message history (target: constant-offset attack)
    "rssi_residual", "dist_rssi_log_ratio", "rssi_trend_mismatch",
    "rssi_residual_mean10", "rssi_residual_std10", "rssi_residual_cummean",
    "position_error_mean10", "speed_mismatch_mean10", "rssi_trend_mismatch_mean10",
]
ATTACK_NAMES = {0: "benign", 1: "const_pos", 2: "const_offset", 4: "random_pos",
                8: "random_offset", 16: "eventual_stop"}


def build_models(n_classes):
    """name -> (estimator, max training rows or None for all)."""
    multi = n_classes > 2
    return {
        "logreg": (make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)), None),
        "naive_bayes": (make_pipeline(StandardScaler(), GaussianNB()), None),
        "linear_svm": (make_pipeline(StandardScaler(), LinearSVC(C=1.0, dual=False)), None),
        "decision_tree": (DecisionTreeClassifier(max_depth=20, min_samples_leaf=5,
                                                 random_state=SEED), None),
        "knn": (make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=5, n_jobs=-1)),
                100_000),  # kNN prediction cost grows with training size
        "random_forest": (RandomForestClassifier(n_estimators=200, max_depth=25,
                                                 min_samples_leaf=2, n_jobs=-1,
                                                 random_state=SEED), None),
        "xgboost": (XGBClassifier(n_estimators=400, max_depth=8, learning_rate=0.1,
                                  subsample=0.8, colsample_bytree=0.8, tree_method="hist",
                                  n_jobs=-1, random_state=SEED,
                                  objective="multi:softprob" if multi else "binary:logistic"),
                    None),
        "mlp": (make_pipeline(StandardScaler(),
                              MLPClassifier(hidden_layer_sizes=(64, 32), early_stopping=True,
                                            max_iter=100, random_state=SEED)), None),
    }


def split_simulations(test_frac=0.2):
    summary = pd.read_csv(DATA / "summary.csv")
    rng = np.random.default_rng(SEED)
    test = []
    for _, g in summary.groupby("sim_attack_type"):
        ids = g["sim_id"].to_numpy()
        test += list(rng.choice(ids, size=max(1, round(len(ids) * test_frac)), replace=False))
    return set(summary["sim_id"]) - set(test), set(test)


def load_data(quick):
    train_sims, test_sims = split_simulations()

    def draw(sims, per_sim):
        parts = []
        for sid in sorted(sims):
            d = pd.read_parquet(DATA / "sims" / f"{sid}.parquet",
                                columns=FEATURES + ["label", "attacker_type", "sim_id"])
            parts.append(d.sample(min(len(d), per_sim), random_state=SEED))
        return pd.concat(parts, ignore_index=True)

    # same per-simulation random sampling for train and test -> both keep the real
    # class mix (~80% genuine), so the model learns the true prior.
    # full: 180 train sims x 3k = 540k rows, 45 test sims x 12k = 540k rows
    train = draw(train_sims, 200 if quick else 3_000)
    test = draw(test_sims, 2_000 if quick else 12_000)
    return train, test, train_sims, test_sims


def evaluate(task, name, model, X_test, y_test, attack_test, labels, class_names):
    t0 = time.time()
    pred = model.predict(X_test)
    pred_time = time.time() - t0
    row = {"model": name,
           "accuracy": accuracy_score(y_test, pred),
           "precision": precision_score(y_test, pred, average="binary" if task == "binary" else "macro", zero_division=0),
           "recall": recall_score(y_test, pred, average="binary" if task == "binary" else "macro", zero_division=0),
           "f1": f1_score(y_test, pred, average="binary" if task == "binary" else "macro", zero_division=0),
           "predict_s": round(pred_time, 2)}
    if task == "binary" and hasattr(model, "predict_proba"):
        row["roc_auc"] = roc_auc_score(y_test, model.predict_proba(X_test)[:, 1])

    per_attack = None
    if task == "binary":
        # recall of the fake class, broken down by attack type
        df = pd.DataFrame({"attack": attack_test, "pred": pred})
        fake = df[df["attack"] != 0]
        per_attack = fake.groupby("attack")["pred"].mean().rename(lambda a: ATTACK_NAMES[a])
        per_attack["false_alarm_rate"] = df.loc[df["attack"] == 0, "pred"].mean()
        per_attack.name = name

    report = classification_report(y_test, pred, labels=labels, target_names=class_names,
                                   digits=4, zero_division=0)
    return row, per_attack, pred, report


def plot_confusion(task, name, y_test, pred, labels):
    names = ["genuine", "fake"] if task == "binary" else [ATTACK_NAMES[l] for l in labels]
    cm = confusion_matrix(y_test, pred, labels=labels, normalize="true")
    fig, ax = plt.subplots(figsize=(5, 4) if task == "binary" else (8, 7))
    ConfusionMatrixDisplay(cm, display_labels=names).plot(ax=ax, values_format=".2f",
                                                          cmap="Blues", colorbar=False)
    ax.set_title(f"{task}: {name} (row-normalised)")
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()
    fig.savefig(RES / f"confusion_{task}_{name}.png", dpi=120)
    plt.close(fig)


def run_task(task, train, test, model_filter):
    target = "label" if task == "binary" else "attacker_type"
    X_train, X_test = train[FEATURES].to_numpy(np.float32), test[FEATURES].to_numpy(np.float32)
    y_train_raw, y_test_raw = train[target].to_numpy(), test[target].to_numpy()

    # XGBoost needs classes 0..k-1
    labels_orig = sorted(np.unique(y_train_raw))
    to_idx = {c: i for i, c in enumerate(labels_orig)}
    y_train = np.vectorize(to_idx.get)(y_train_raw)
    y_test = np.vectorize(to_idx.get)(y_test_raw)
    labels_idx = list(range(len(labels_orig)))

    print(f"\n===== {task.upper()}  train={len(X_train):,}  test={len(X_test):,} =====")
    print("train class counts:", dict(zip(*np.unique(y_train_raw, return_counts=True))))
    print("test  class counts:", dict(zip(*np.unique(y_test_raw, return_counts=True))))

    rows, per_attack_all, reports = [], [], {}
    for name, (model, max_rows) in build_models(len(labels_orig)).items():
        if model_filter and name not in model_filter:
            continue
        Xt, yt = X_train, y_train
        if max_rows and len(Xt) > max_rows:
            idx = np.random.default_rng(SEED).choice(len(Xt), max_rows, replace=False)
            Xt, yt = Xt[idx], yt[idx]
        t0 = time.time()
        model.fit(Xt, yt)
        fit_time = time.time() - t0

        class_names = (["genuine", "fake"] if task == "binary"
                       else [ATTACK_NAMES[c] for c in labels_orig])
        row, per_attack, pred, report = evaluate(task, name, model, X_test, y_test,
                                                 test["attacker_type"].to_numpy(), labels_idx,
                                                 class_names)
        row["train_rows"], row["fit_s"] = len(Xt), round(fit_time, 1)
        rows.append(row)
        reports[name] = report
        if per_attack is not None:
            per_attack_all.append(per_attack)

        # show original class ids in confusion matrix labels
        plot_confusion(task, name, np.array(labels_orig)[y_test], np.array(labels_orig)[pred],
                       labels_orig if task != "binary" else [0, 1])
        joblib.dump({"model": model, "features": FEATURES, "classes": labels_orig},
                    MODELS / f"{task}_{name}.joblib")
        print(f"  {name:14s} f1={row['f1']:.4f} acc={row['accuracy']:.4f} "
              f"fit={fit_time:.1f}s predict={row['predict_s']}s")

        if name == "random_forest" and task == "binary":
            imp = pd.Series(model.feature_importances_, index=FEATURES).sort_values()
            fig, ax = plt.subplots(figsize=(7, 6))
            imp.plot.barh(ax=ax)
            ax.set_title("Random forest feature importance (binary)")
            plt.tight_layout()
            fig.savefig(RES / "feature_importance.png", dpi=120)
            plt.close(fig)

    metrics = pd.DataFrame(rows).sort_values("f1", ascending=False)
    metrics.to_csv(RES / f"metrics_{task}.csv", index=False)
    with open(RES / f"reports_{task}.txt", "w") as f:
        for name, rep in reports.items():
            f.write(f"===== {name} =====\n{rep}\n")
    if per_attack_all:
        pa = pd.DataFrame(per_attack_all)
        pa.to_csv(RES / f"per_attack_recall_{task}.csv")
        print("\nRecall per attack type (fraction of fakes caught) + false alarm rate:")
        print(pa.round(4).to_string())
    print(f"\n{task} results (sorted by F1):")
    print(metrics.round(4).to_string(index=False))
    return metrics


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--task", choices=["binary", "multiclass", "both"], default="both")
    ap.add_argument("--models", nargs="*", default=None)
    args = ap.parse_args()

    RES.mkdir(exist_ok=True)
    MODELS.mkdir(exist_ok=True)
    train, test, train_sims, test_sims = load_data(args.quick)
    with open(RES / "split.json", "w") as f:
        json.dump({"train_sims": sorted(train_sims), "test_sims": sorted(test_sims)}, f, indent=1)
    print(f"train sims={len(train_sims)}  test sims={len(test_sims)}")

    for task in (["binary", "multiclass"] if args.task == "both" else [args.task]):
        run_task(task, train, test, args.models)


if __name__ == "__main__":
    main()
