"""
Hyperparameter tuning of XGBoost on VeReMi.

Three models are compared on the SAME held-out test simulations:
  (a) default : current settings (n_estimators=400, max_depth=8, lr=0.1, subsample=0.8,
                colsample_bytree=0.8)
  (b) paper   : Limouchi & Chan, "Adaptive Semi-supervised Learning-based Misbehavior
                Detection in Vehicular Networks", IEEE TDSC 2026, Section V-B:
                randomized search, n_iter=10, n_estimators=120 while tuning, maximise F1,
                search space max_depth{3,4,5}, eta[0.03,0.1], min_child_weight{1,3,5},
                subsample[0.7,0.9], colsample_bytree[0.7,0.9], lambda[1,10], alpha[0,0.5].
                The paper does not state the final number of trees, so the final model
                uses 400 (same as the default) to keep the comparison fair.
  (c) optuna  : TPE sampler, wider search space, gamma + scale_pos_weight, number of trees
                chosen by early stopping inside each fold, pruning of bad trials.

Validation rules
  * Tuning uses 5-fold GroupKFold grouped by sim_id on the TRAINING simulations only.
  * The 45 test simulations are never touched during tuning; each final model is
    evaluated on them exactly once.
  * Train/test data come from train_classifiers.load_data(), so numbers are comparable
    with results/metrics_*.csv.

Usage
  python tune_xgboost.py --quick                     # fast pipeline test
  python tune_xgboost.py --task binary               # full binary tuning
  python tune_xgboost.py --task multiclass --trials 30
"""
import argparse
import json
import os
import time
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import optuna
import pandas as pd
from scipy.stats import uniform
from sklearn.metrics import (accuracy_score, f1_score, precision_score, recall_score,
                             roc_auc_score)
from sklearn.model_selection import GroupKFold, RandomizedSearchCV
from xgboost import XGBClassifier

from train_classifiers import ATTACK_NAMES, FEATURES, SEED, load_data

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results" / "tuning"
MODELS = ROOT / "models"
N_JOBS = os.cpu_count() or 4
N_FOLDS = 5

DEFAULT_PARAMS = dict(n_estimators=400, max_depth=8, learning_rate=0.1, subsample=0.8,
                      colsample_bytree=0.8)

PAPER_SPACE = {
    "max_depth": [3, 4, 5],
    "learning_rate": uniform(0.03, 0.07),     # [0.03, 0.10]
    "min_child_weight": [1, 3, 5],
    "subsample": uniform(0.7, 0.2),           # [0.7, 0.9]
    "colsample_bytree": uniform(0.7, 0.2),    # [0.7, 0.9]
    "reg_lambda": uniform(1, 9),              # [1, 10]
    "reg_alpha": uniform(0, 0.5),             # [0, 0.5]
}


# --------------------------------------------------------------------------- #
def make_xgb(task, n_classes, **params):
    base = dict(tree_method="hist", n_jobs=N_JOBS, random_state=SEED, verbosity=0)
    if task == "binary":
        base.update(objective="binary:logistic", eval_metric="logloss")
    else:
        base.update(objective="multi:softprob", num_class=n_classes, eval_metric="mlogloss")
    base.update(params)
    return XGBClassifier(**base)


def score_f1(task, y_true, y_pred):
    return f1_score(y_true, y_pred, average="binary" if task == "binary" else "macro")


def prepare(task, train, test):
    target = "label" if task == "binary" else "attacker_type"
    classes = sorted(train[target].unique())
    to_idx = {c: i for i, c in enumerate(classes)}
    X_tr = train[FEATURES].to_numpy(np.float32)
    X_te = test[FEATURES].to_numpy(np.float32)
    y_tr = train[target].map(to_idx).to_numpy()
    y_te = test[target].map(to_idx).to_numpy()
    groups = train["sim_id"].astype(str).to_numpy()
    return X_tr, y_tr, X_te, y_te, groups, classes


# --------------------------------------------------------------------------- #
# (b) the paper's randomized search
# --------------------------------------------------------------------------- #
def tune_paper(task, X, y, groups, n_classes, n_iter):
    print(f"\n--- (b) paper method: RandomizedSearchCV n_iter={n_iter}, n_estimators=120, "
          f"{N_FOLDS}-fold GroupKFold ---")
    search = RandomizedSearchCV(
        make_xgb(task, n_classes, n_estimators=120),
        PAPER_SPACE, n_iter=n_iter,
        scoring="f1" if task == "binary" else "f1_macro",
        cv=GroupKFold(n_splits=N_FOLDS), random_state=SEED, n_jobs=1, refit=False,
        verbose=0, return_train_score=False)
    t0 = time.time()
    search.fit(X, y, groups=groups)
    elapsed = time.time() - t0
    cv = pd.DataFrame(search.cv_results_).sort_values("rank_test_score")
    cols = [c for c in cv.columns if c.startswith("param_")] + ["mean_test_score",
                                                                "std_test_score", "mean_fit_time"]
    cv[cols].to_csv(OUT / f"{task}_paper_search_cv.csv", index=False)
    best = {k: (v.item() if hasattr(v, "item") else v) for k, v in search.best_params_.items()}
    print(f"best CV F1 = {search.best_score_:.4f} ({elapsed / 60:.1f} min)  params = {best}")
    return best, float(search.best_score_), elapsed


# --------------------------------------------------------------------------- #
# (c) Optuna TPE
# --------------------------------------------------------------------------- #
def tune_optuna(task, X, y, groups, n_classes, n_trials, max_trees, depth_max=12, lr_min=0.01,
                study_suffix=""):
    print(f"\n--- (c) Optuna TPE: {n_trials} trials, {N_FOLDS}-fold GroupKFold, "
          f"early stopping (max {max_trees} trees), depth 3-{depth_max}, "
          f"lr {lr_min}-0.3 ---")
    folds = list(GroupKFold(n_splits=N_FOLDS).split(X, y, groups))

    def objective(trial):
        params = dict(
            max_depth=trial.suggest_int("max_depth", 3, depth_max),
            learning_rate=trial.suggest_float("learning_rate", lr_min, 0.3, log=True),
            min_child_weight=trial.suggest_float("min_child_weight", 1, 20, log=True),
            subsample=trial.suggest_float("subsample", 0.5, 1.0),
            colsample_bytree=trial.suggest_float("colsample_bytree", 0.5, 1.0),
            gamma=trial.suggest_float("gamma", 0.0, 5.0),
            reg_lambda=trial.suggest_float("reg_lambda", 1e-3, 10, log=True),
            reg_alpha=trial.suggest_float("reg_alpha", 1e-3, 10, log=True),
            max_bin=trial.suggest_categorical("max_bin", [128, 256, 512]),
        )
        if task == "binary":
            # >1 pushes the model to catch more fakes (trades precision for recall)
            params["scale_pos_weight"] = trial.suggest_float("scale_pos_weight", 1.0, 5.0)

        scores, best_iters = [], []
        for k, (tr, va) in enumerate(folds):
            m = make_xgb(task, n_classes, n_estimators=max_trees,
                         early_stopping_rounds=50, **params)
            m.fit(X[tr], y[tr], eval_set=[(X[va], y[va])], verbose=False)
            scores.append(score_f1(task, y[va], m.predict(X[va])))
            best_iters.append(m.best_iteration + 1)
            trial.report(float(np.mean(scores)), k)
            if trial.should_prune():
                raise optuna.TrialPruned()
        trial.set_user_attr("n_trees", int(np.mean(best_iters)))
        trial.set_user_attr("fold_f1_std", float(np.std(scores)))
        return float(np.mean(scores))

    storage = f"sqlite:///{(OUT / 'optuna.db').as_posix()}"
    study = optuna.create_study(
        study_name=f"xgb_{task}{study_suffix}", storage=storage, load_if_exists=True, direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=SEED, n_startup_trials=10),
        pruner=optuna.pruners.MedianPruner(n_startup_trials=8, n_warmup_steps=1))
    done = len([t for t in study.trials if t.state.is_finished()])
    remaining = max(0, n_trials - done)
    if done:
        print(f"resuming study: {done} trials already finished, {remaining} to go")

    t0 = time.time()

    def log(study, trial):
        best = study.best_value if study.best_trial else float("nan")
        state = trial.state.name.lower()
        val = f"{trial.value:.4f}" if trial.value is not None else "  -   "
        print(f"  trial {trial.number:3d} {state:8s} F1={val}  best={best:.4f}  "
              f"[{(time.time() - t0) / 60:.1f} min]", flush=True)

    study.optimize(objective, n_trials=remaining, callbacks=[log], gc_after_trial=True)
    elapsed = time.time() - t0

    trials = study.trials_dataframe()
    trials.to_csv(OUT / f"{task}_optuna_trials.csv", index=False)
    save_optuna_plots(task, study)

    best = dict(study.best_params)
    # final model trains on all folds (25% more data than one fold's training part)
    best["n_estimators"] = int(round(study.best_trial.user_attrs["n_trees"] * 1.1))
    print(f"best CV F1 = {study.best_value:.4f} ({elapsed / 60:.1f} min)  params = {best}")
    return best, float(study.best_value), elapsed


def save_optuna_plots(task, study):
    from optuna.visualization.matplotlib import (plot_optimization_history,
                                                 plot_param_importances)
    try:
        ax = plot_optimization_history(study)
        ax.figure.set_size_inches(8, 5)
        ax.figure.tight_layout()
        ax.figure.savefig(OUT / f"{task}_optuna_history.png", dpi=120)
        plt.close(ax.figure)
    except Exception as e:
        print("history plot failed:", e)
    try:
        ax = plot_param_importances(study)
        ax.figure.set_size_inches(8, 5)
        ax.figure.tight_layout()
        ax.figure.savefig(OUT / f"{task}_optuna_param_importance.png", dpi=120)
        plt.close(ax.figure)
    except Exception as e:  # needs >1 completed trial
        print("importance plot failed:", e)


# --------------------------------------------------------------------------- #
# final fit on all training data + ONE evaluation on the test set
# --------------------------------------------------------------------------- #
def fit_and_evaluate(task, name, params, X_tr, y_tr, X_te, y_te, attack_te, classes):
    model = make_xgb(task, len(classes), **params)
    t0 = time.time()
    model.fit(X_tr, y_tr)
    fit_s = time.time() - t0
    t0 = time.time()
    proba = model.predict_proba(X_te)
    pred = proba.argmax(1)
    pred_s = time.time() - t0

    avg = "binary" if task == "binary" else "macro"
    row = dict(model=name,
               accuracy=accuracy_score(y_te, pred),
               precision=precision_score(y_te, pred, average=avg, zero_division=0),
               recall=recall_score(y_te, pred, average=avg, zero_division=0),
               f1=f1_score(y_te, pred, average=avg, zero_division=0),
               roc_auc=(roc_auc_score(y_te, proba[:, 1]) if task == "binary"
                        else roc_auc_score(y_te, proba, multi_class="ovr", average="macro")),
               fit_s=round(fit_s, 1), predict_s=round(pred_s, 2),
               n_trees=params.get("n_estimators"))

    # "flagged as fake" = predicted anything other than benign (class index 0)
    flagged = pred != 0
    benign = attack_te == 0
    row["false_alarm_rate"] = flagged[benign].mean()
    for a in sorted(set(attack_te) - {0}):
        row[f"caught_{ATTACK_NAMES[a]}"] = flagged[attack_te == a].mean()
    if task == "multiclass":  # exact attack type correct
        true_cls = np.array(classes)[y_te]
        pred_cls = np.array(classes)[pred]
        for a in sorted(set(attack_te) - {0}):
            m = true_cls == a
            row[f"correct_type_{ATTACK_NAMES[a]}"] = (pred_cls[m] == a).mean()

    joblib.dump({"model": model, "features": FEATURES, "classes": classes, "params": params},
                MODELS / f"xgb_{task}_{name}.joblib")
    print(f"  {name:8s} F1={row['f1']:.4f}  acc={row['accuracy']:.4f}  "
          f"const_offset={row.get('caught_const_offset', float('nan')):.4f}  "
          f"false_alarm={row['false_alarm_rate']:.5f}  fit={fit_s:.1f}s")
    return row


def run_task(task, train, test, args):
    X_tr, y_tr, X_te, y_te, groups, classes = prepare(task, train, test)
    attack_te = test["attacker_type"].to_numpy()
    n_classes = len(classes)
    print(f"\n================ {task.upper()}  train={len(X_tr):,} "
          f"({len(set(groups))} sims)  test={len(X_te):,} ================")

    # rows used for the SEARCH (fast mode: a random 1/3 of every training simulation).
    # Final models below are always trained on all training rows.
    idx = np.arange(len(X_tr))
    if args.tune_frac < 1:
        rng = np.random.default_rng(SEED)
        idx = np.concatenate([rng.choice(ix, max(1, round(len(ix) * args.tune_frac)), replace=False)
                              for ix in pd.Series(idx).groupby(groups).apply(np.array)])
        idx.sort()
        print(f"search uses {len(idx):,} of {len(X_tr):,} training rows "
              f"(fraction {args.tune_frac:.2f} of every training simulation)")
    Xs, ys, gs = X_tr[idx], y_tr[idx], groups[idx]

    best_paper, cv_paper, t_paper = tune_paper(task, Xs, ys, gs, n_classes, args.n_iter)
    best_optuna, cv_optuna, t_optuna = tune_optuna(
        task, Xs, ys, gs, n_classes, args.trials, args.max_trees,
        depth_max=args.depth_max, lr_min=args.lr_min, study_suffix=args.suffix)

    configs = {
        "default": dict(DEFAULT_PARAMS),
        "paper": dict(best_paper, n_estimators=400),
        "optuna": best_optuna,
    }
    info = {
        "default": dict(cv_f1=None, tuning_minutes=0.0),
        "paper": dict(cv_f1=cv_paper, tuning_minutes=t_paper / 60),
        "optuna": dict(cv_f1=cv_optuna, tuning_minutes=t_optuna / 60),
    }
    with open(OUT / f"{task}_best_params.json", "w") as f:
        json.dump({k: dict(params=configs[k], **info[k]) for k in configs}, f, indent=2)

    print(f"\n--- final models: fit on all training data, evaluate ONCE on the test set ---")
    rows = []
    for name, params in configs.items():
        row = fit_and_evaluate(task, name, params, X_tr, y_tr, X_te, y_te, attack_te, classes)
        row["cv_f1"] = info[name]["cv_f1"]
        row["tuning_minutes"] = round(info[name]["tuning_minutes"], 1)
        rows.append(row)
    table = pd.DataFrame(rows)
    table.to_csv(OUT / f"{task}_comparison.csv", index=False)
    pd.set_option("display.width", 250)
    print(f"\n{task} comparison:\n{table.round(4).T.to_string()}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", choices=["binary", "multiclass", "both"], default="binary")
    ap.add_argument("--quick", action="store_true", help="small data + few trials")
    ap.add_argument("--trials", type=int, default=60, help="Optuna trials")
    ap.add_argument("--n-iter", type=int, default=10, help="paper randomized search iters")
    ap.add_argument("--max-trees", type=int, default=1500, help="cap for early stopping")
    ap.add_argument("--fast", action="store_true",
                    help="search on 1/3 of training rows, depth<=10, lr>=0.03, <=800 trees, "
                         "25 trials (final models still use all training rows)")
    args = ap.parse_args()
    args.tune_frac, args.depth_max, args.lr_min, args.suffix = 1.0, 12, 0.01, ""

    global OUT
    if args.fast:
        args.tune_frac, args.depth_max, args.lr_min, args.suffix = 1 / 3, 10, 0.03, "_fast"
        args.max_trees = min(args.max_trees, 800)
        if args.trials == 60:  # not set explicitly
            args.trials = 25
    if args.quick:
        OUT = OUT / "quick"
        args.trials, args.n_iter, args.max_trees = 6, 3, 300
    OUT.mkdir(parents=True, exist_ok=True)
    MODELS.mkdir(exist_ok=True)
    optuna.logging.set_verbosity(optuna.logging.WARNING)

    train, test, train_sims, test_sims = load_data(args.quick)
    assert not set(train["sim_id"].astype(str)) & set(test["sim_id"].astype(str)), \
        "train and test simulations overlap!"

    for task in (["binary", "multiclass"] if args.task == "both" else [args.task]):
        run_task(task, train, test, args)


if __name__ == "__main__":
    main()
