# VeReMi misbehavior detection: fake BSM classification

## Step 1: Preprocessing (`preprocess.py`)

```
python preprocess.py              # all 225 simulations (re-runs skip finished ones)
python preprocess.py --limit 5    # quick test
python preprocess.py --force      # rebuild everything
```

The script reads `VeReMi_Dataset.zip` directly, so you don't need to extract it.

### What the raw data looks like
- 225 simulations. Each has 5 attack types × 3 densities × 3 attacker fractions × 5 repetitions.
- Each simulation has a `GroundTruthJSONlog.json` file, which records every sent BSM and whether its sender was an attacker.
- Each simulation also has one `JSONlog-<idx>-<vehicleId>-A<k>.json` file per receiving vehicle:
  - `type 2`: the receiver's own GPS reading
  - `type 3`: a BSM it received (sender, messageID, pos, spd, RSSI, ...)

### Pipeline
1. **Label**: each received BSM is joined to the ground truth on `messageID`. `label = 1` means the sender is an attacker (a fake BSM).
2. **Clean**: drops rows with no ground truth, NaN/inf values, duplicate (receiver, messageID) pairs, negative delays and self-messages. Counts per simulation go to `summary.csv`.
3. **Features**: see the tables below.
4. **Save**: writes one Parquet file per simulation, then combines them.

### Outputs (`data/processed/`)
| file | content |
|---|---|
| `sims/*.parquet` | one file per simulation |
| `veremi_features.parquet` | all rows combined |
| `veremi_sample.parquet` | stratified sample, up to 200k rows per attack type, for quick experiments |
| `summary.csv` | rows, fakes and dropped counts per simulation |

### Columns
**IDs and metadata.** These are not features: `sim_id, receiver, sender, messageID, sendTime, rcvTime, sim_attack_type, density, attacker_fraction, repetition`

**Labels**
- `label`: 0 = genuine, 1 = fake. Use this for binary classification.
- `attacker_type`: 0/1/2/4/8/16. Use this for multi-class classification.
- `attack_name`: the readable name of the attack type.

**Raw BSM features:** `pos_x, pos_y, spd_x, spd_y, pos_noise_*, spd_noise_*, rssi_db`

**Single-message features**
| feature | meaning |
|---|---|
| `delay` | rcvTime − sendTime |
| `speed`, `heading` | magnitude and direction of the claimed velocity |
| `dist_to_receiver` | claimed position vs. the receiver's own GPS position |

**Pair features.** Each compares a BSM with the previous BSM from the same sender, as seen by the same receiver.
| feature | meaning |
|---|---|
| `dt`, `displacement` | time and distance since the previous BSM |
| `implied_speed` | displacement / dt |
| `speed_mismatch` | \|implied speed − claimed speed\| |
| `position_error` | claimed position vs. position predicted from the previous BSM |
| `acceleration`, `heading_change` | change in speed and in direction |
| `dist_change_to_receiver`, `rssi_change` | change in distance to the receiver and in signal strength |
| `msg_index_in_pair`, `is_first_in_pair` | how many BSMs this receiver has seen from this sender. Pair features are 0 for the first BSM. |

**v2 features: signal strength and message history.** These target the constant-offset attack.

A real signal gets weaker with distance. On genuine BSMs from the training simulations, the fit is `rssi ≈ -47.57 − 14.71·log10(distance)`. A sender that lies about its position claims a distance its signal strength doesn't match.

| feature | meaning |
|---|---|
| `rssi_residual` | measured RSSI − RSSI expected at the claimed distance |
| `dist_rssi_log_ratio` | claimed distance vs. distance estimated from RSSI (log ratio) |
| `rssi_trend_mismatch` | change in RSSI vs. change expected from the change in claimed distance |
| `*_mean10`, `rssi_residual_std10` | average / spread over the last 10 BSMs from this sender |
| `rssi_residual_cummean` | average residual over all BSMs seen from this sender so far |

### Attack types
| id | name | behaviour |
|---|---|---|
| 1 | constant_position | always reports the same fixed position |
| 2 | constant_position_offset | true position + a fixed offset |
| 4 | random_position | a random position on the map |
| 8 | random_position_offset | true position + a random offset |
| 16 | eventual_stop | behaves normally, then claims to be stopped |

### Notes for the classification step
- **Split train/test by `sim_id`** (for example with `GroupShuffleSplit`), not by random rows. Consecutive BSMs from the same vehicle are nearly identical, so a random row split leaks information and inflates accuracy.
- Don't use the ID or metadata columns as features. `sim_attack_type` in particular reveals which attack is in the simulation.
- The classes are imbalanced: most BSMs are genuine. Use F1, precision and recall, not accuracy alone.
- `pos_noise_*` and `spd_noise_*` are 0 in every row, because VeReMi v1 has no sensor noise. Drop them before training.
- 110,778 BSMs labelled fake come from eventual_stop attackers *before* they stop, so their content is actually honest. These rows are impossible to detect from content alone. They cap the recall you can reach on attack 16.

### Full-run result
39,136,291 received BSMs, of which 7,692,190 (19.7%) are fake. Each attack type has about 7.8M rows. The cleaning step found no NaN, duplicate or invalid rows to drop.

## Step 2: Classifiers (`train_classifiers.py`)
- **Models:** 8 classifiers (Logistic Regression, Naive Bayes, Linear SVM, Decision Tree, kNN, Random Forest, XGBoost, MLP), each trained for two tasks: binary (fake vs. genuine) and multi-class (which attack).
- **Data:** 540k training BSMs from 180 simulations. Testing uses 413k BSMs from 45 held-out simulations, keeping the real 80/20 class mix.
- **Outputs:** `results/`, with the v1 baseline kept in `results/baseline_v1/`. Run `python compare_versions.py` to compare v1 and v2.

| model | binary F1 v1 → v2 | multi-class F1 v1 → v2 | const-offset caught v1 → v2 |
|---|---|---|---|
| XGBoost | 0.943 → **0.957** | 0.906 → **0.923** | 64.9% → **74.5%** |
| Random Forest | 0.931 → 0.947 | 0.886 → 0.907 | 54.4% → 66.6% |
| MLP | 0.927 → 0.940 | 0.870 → 0.886 | 60.6% → 70.0% |
| Decision Tree | 0.920 → 0.939 | 0.874 → 0.893 | 58.7% → 68.2% |
| Logistic Regression | 0.835 → 0.889 | 0.717 → 0.799 | 14.2% → 46.3% |
| Linear SVM | 0.836 → 0.888 | 0.702 → 0.785 | 3.7% → 34.6% |
| Naive Bayes | 0.792 → 0.840 | 0.525 → 0.689 | 0.6% → 12.6% |
| kNN | 0.581 → 0.818 | 0.494 → 0.628 | 5.5% → 50.9% |

## Step 3: XGBoost hyperparameter tuning (`tune_xgboost.py`)
Three XGBoost models are tested once on the same 45 held-out test simulations. All tuning uses 5-fold `GroupKFold` cross-validation, grouped by `sim_id`, on the 180 training simulations only.

- **(a) default:** the current settings (400 trees, depth 8, lr 0.1).
- **(b) paper:** the method of Limouchi & Chan (IEEE TDSC 2026, Sec. V-B): randomized search with `n_iter=10` over the paper's search space, 120 trees while tuning and 400 for the final model.
- **(c) optuna:** TPE search over a wider space (depth 3–12, lr 0.01–0.3 log scale, gamma, `scale_pos_weight`, `max_bin`). Early stopping picks the number of trees, and unpromising trials are stopped early. The search was stopped after 49 finished trials because the best score had plateaued at about 0.9707 from trial 18 on.

| binary, test set | default | paper | optuna |
|---|---|---|---|
| cross-validation F1 | n/a | 0.9432 | **0.9707** |
| test F1 | 0.9565 | 0.9492 | **0.9598** |
| precision | 0.9961 | **0.9970** | 0.9917 |
| recall | 0.9199 | 0.9057 | **0.9298** |
| ROC-AUC | 0.9934 | 0.9911 | **0.9937** |
| const-offset caught | 74.5% | 68.9% | **78.1%** |
| eventual-stop caught | 87.4% | 86.4% | **88.5%** |
| false alarm rate | 0.07% | **0.06%** | 0.16% |
| training time | 13 s | **10 s** | 41 s |
| tuning time | n/a | 2 min | 9.5 h |

Best Optuna parameters: depth 12, lr 0.032, 1118 trees, `scale_pos_weight` 2.55, gamma 0.40, `colsample_bytree` 0.60, `subsample` 0.88. All outputs are in `results/tuning/` and `models/xgb_binary_*.joblib`.

The paper reports higher absolute numbers, but they aren't directly comparable. The paper uses a random row split plus SMOTE; this project splits by simulation, which is stricter and avoids leakage between near-identical BSMs.

### Multi-class tuning (fast mode)
Run with `python tune_xgboost.py --task multiclass --fast`. Fast mode searches on one-third of every training simulation (180k rows), with depth ≤ 10, lr ≥ 0.03, ≤ 800 trees and 25 trials. The final models are still trained on all 540k rows.

| multi-class, test set | default | paper | optuna |
|---|---|---|---|
| cross-validation macro F1 (search data) | 0.9336* | 0.9092 | 0.9299 |
| test macro F1 | **0.9230** | 0.9100 | 0.9193 |
| accuracy | **0.9792** | 0.9758 | 0.9782 |
| const-offset correctly identified | **73.6%** | 67.7% | 72.0% |
| eventual-stop correctly identified | **82.7%** | 80.6% | 82.3% |
| false alarm rate | 0.05% | **0.04%** | 0.05% |
| training time | 97 s | 54 s | **30 s** |
| tuning time | n/a | 11 min | 58 min |

\* Computed afterwards as a check (`results/tuning/multiclass_default_cv_check.txt`).

For multi-class, tuning didn't beat the default. The paper's shallow search space (depth 3–5) again made results worse. Optuna came close (−0.004 F1) with a model that trains 3× faster. It stopped too early, because early stopping on multi-class log loss isn't the same as maximising macro F1.
