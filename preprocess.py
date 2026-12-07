"""
VeReMi preprocessing.

Reads VeReMi_Dataset.zip directly (no full extraction), and for every simulation:
  1. reads the ground truth log  -> which messageID was sent by an attacker
  2. reads every receiver log    -> received BSMs (type 3) + receiver's own GPS (type 2)
  3. labels each received BSM    -> label = 1 if the sender was an attacker (fake BSM)
  4. cleans it                   -> drops constant/useless columns, bad rows, duplicates
  5. engineers features          -> plausibility features per (receiver, sender) pair
  6. writes one Parquet file per simulation into data/processed/sims/

Then combines everything into:
  data/processed/veremi_features.parquet   (all rows)
  data/processed/veremi_sample.parquet     (stratified sample, quick experiments)
  data/processed/summary.csv               (row / attack counts per simulation)

Usage:
  python preprocess.py                 # full dataset
  python preprocess.py --limit 5       # first 5 simulations only (quick test)
"""
import argparse
import io
import json
import re
import tarfile
import zipfile
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
ZIP_PATH = ROOT / "VeReMi_Dataset.zip"
OUT_DIR = ROOT / "data" / "processed"
SIM_DIR = OUT_DIR / "sims"

# VeReMi attack types (sender's attackerType)
ATTACK_NAMES = {
    0: "benign",
    1: "constant_position",
    2: "constant_position_offset",
    4: "random_position",
    8: "random_position_offset",
    16: "eventual_stop",
}
# simulation start hour -> traffic density used in the VeReMi paper
DENSITY = {3: "low", 5: "medium", 7: "high"}

SCA_RE = re.compile(r"AttackerType(\d+)-start=(\d+),([\d.]+)-#(\d+)\.sca$")
RCV_RE = re.compile(r"JSONlog-(\d+)-(\d+)-A(\d+)\.json$")


# --------------------------------------------------------------------------- #
# 1-3. read + label one simulation
# --------------------------------------------------------------------------- #
def read_simulation(tgz_bytes: bytes):
    tar = tarfile.open(fileobj=io.BytesIO(tgz_bytes))
    members = tar.getmembers()

    meta = None
    for m in members:
        mm = SCA_RE.search(m.name)
        if mm:
            meta = dict(
                sim_attack_type=int(mm.group(1)),
                start_hour=int(mm.group(2)),
                attacker_fraction=float(mm.group(3)),
                repetition=int(mm.group(4)),
            )
            break
    if meta is None:
        raise ValueError("no .sca file with simulation parameters found")

    # ground truth: messageID -> sender attackerType (+ true position, for validation)
    gt_member = next(m for m in members if m.name.endswith("GroundTruthJSONlog.json"))
    gt_attacker, gt_x, gt_y = {}, {}, {}
    for line in tar.extractfile(gt_member):
        r = json.loads(line)
        mid = r["messageID"]
        gt_attacker[mid] = r["attackerType"]
        gt_x[mid], gt_y[mid] = r["pos"][0], r["pos"][1]

    bsm_rows, gps_rows = [], []
    for m in members:
        mm = RCV_RE.search(m.name)
        if not mm:
            continue
        receiver = int(mm.group(2))
        for line in tar.extractfile(m):
            r = json.loads(line)
            if r["type"] == 2:  # receiver's own GPS reading
                gps_rows.append((receiver, r["rcvTime"], r["pos"][0], r["pos"][1],
                                 r["spd"][0], r["spd"][1]))
            elif r["type"] == 3:  # received BSM
                bsm_rows.append((
                    receiver, r["sender"], r["messageID"], r["sendTime"], r["rcvTime"],
                    r["pos"][0], r["pos"][1], r["spd"][0], r["spd"][1],
                    r["pos_noise"][0], r["pos_noise"][1],
                    r["spd_noise"][0], r["spd_noise"][1], r["RSSI"],
                ))

    bsm = pd.DataFrame(bsm_rows, columns=[
        "receiver", "sender", "messageID", "sendTime", "rcvTime",
        "pos_x", "pos_y", "spd_x", "spd_y",
        "pos_noise_x", "pos_noise_y", "spd_noise_x", "spd_noise_y", "rssi",
    ])
    gps = pd.DataFrame(gps_rows, columns=["receiver", "rcvTime", "rcv_x", "rcv_y",
                                          "rcv_spd_x", "rcv_spd_y"])

    bsm["attacker_type"] = bsm["messageID"].map(gt_attacker)
    bsm["true_x"] = bsm["messageID"].map(gt_x)
    bsm["true_y"] = bsm["messageID"].map(gt_y)
    return meta, bsm, gps


# --------------------------------------------------------------------------- #
# 4. cleaning
# --------------------------------------------------------------------------- #
def clean(bsm: pd.DataFrame, stats: dict) -> pd.DataFrame:
    n0 = len(bsm)

    # messages that are not in the ground truth cannot be labelled
    bsm = bsm.dropna(subset=["attacker_type"])
    stats["dropped_no_ground_truth"] = n0 - len(bsm)

    # NaN / inf in numeric fields
    num = bsm.select_dtypes("number").columns
    bad = ~np.isfinite(bsm[num]).all(axis=1)
    stats["dropped_non_finite"] = int(bad.sum())
    bsm = bsm[~bad]

    # same message logged twice by the same receiver
    n1 = len(bsm)
    bsm = bsm.drop_duplicates(subset=["receiver", "messageID"])
    stats["dropped_duplicates"] = n1 - len(bsm)

    # physically impossible values: negative delay, receiving your own message
    n2 = len(bsm)
    bsm = bsm[(bsm["rcvTime"] >= bsm["sendTime"]) & (bsm["receiver"] != bsm["sender"])]
    stats["dropped_invalid"] = n2 - len(bsm)

    bsm = bsm.copy()
    bsm["attacker_type"] = bsm["attacker_type"].astype(int)
    return bsm


# --------------------------------------------------------------------------- #
# 5. feature engineering
# --------------------------------------------------------------------------- #
def add_features(bsm: pd.DataFrame, gps: pd.DataFrame) -> pd.DataFrame:
    # --- receiver's own position at reception time (latest GPS before rcvTime)
    bsm = bsm.sort_values("rcvTime")
    gps = gps.sort_values("rcvTime")
    bsm = pd.merge_asof(bsm, gps, on="rcvTime", by="receiver", direction="backward")

    # --- single-message features
    bsm["delay"] = bsm["rcvTime"] - bsm["sendTime"]
    bsm["speed"] = np.hypot(bsm["spd_x"], bsm["spd_y"])
    bsm["heading"] = np.arctan2(bsm["spd_y"], bsm["spd_x"])
    bsm["dist_to_receiver"] = np.hypot(bsm["pos_x"] - bsm["rcv_x"], bsm["pos_y"] - bsm["rcv_y"])
    bsm["rssi_db"] = 10 * np.log10(bsm["rssi"].clip(lower=1e-20))

    # --- pair features: compare with the previous BSM from the same sender,
    #     as seen by the same receiver (this is how a receiver can spot a liar)
    bsm = bsm.sort_values(["receiver", "sender", "sendTime"]).reset_index(drop=True)
    g = bsm.groupby(["receiver", "sender"], sort=False)

    dt = g["sendTime"].diff()
    dx = g["pos_x"].diff()
    dy = g["pos_y"].diff()
    bsm["dt"] = dt
    bsm["displacement"] = np.hypot(dx, dy)
    # speed implied by the change in position vs. claimed speed
    bsm["implied_speed"] = bsm["displacement"] / dt.where(dt > 0)
    prev_speed = g["speed"].shift()
    bsm["speed_mismatch"] = (bsm["implied_speed"] - (bsm["speed"] + prev_speed) / 2).abs()
    # where it should be (dead reckoning from previous msg) vs where it claims to be
    pred_x = g["pos_x"].shift() + g["spd_x"].shift() * dt
    pred_y = g["pos_y"].shift() + g["spd_y"].shift() * dt
    bsm["position_error"] = np.hypot(bsm["pos_x"] - pred_x, bsm["pos_y"] - pred_y)
    bsm["acceleration"] = (bsm["speed"] - prev_speed) / dt.where(dt > 0)
    dh = bsm["heading"] - g["heading"].shift()
    bsm["heading_change"] = np.abs(np.arctan2(np.sin(dh), np.cos(dh)))
    bsm["dist_change_to_receiver"] = g["dist_to_receiver"].diff()
    bsm["rssi_change"] = g["rssi_db"].diff()
    bsm["msg_index_in_pair"] = g.cumcount()  # 0 = first message seen from this sender
    bsm["is_first_in_pair"] = (bsm["msg_index_in_pair"] == 0).astype(np.int8)

    # first message in a pair has no "previous": fill with 0 and keep the flag
    pair_cols = ["dt", "displacement", "implied_speed", "speed_mismatch", "position_error",
                 "acceleration", "heading_change", "dist_change_to_receiver", "rssi_change"]
    bsm[pair_cols] = bsm[pair_cols].fillna(0.0)

    # receiver had no GPS yet (very first instant) -> fill with 0
    bsm[["dist_to_receiver", "rcv_x", "rcv_y", "rcv_spd_x", "rcv_spd_y"]] = \
        bsm[["dist_to_receiver", "rcv_x", "rcv_y", "rcv_spd_x", "rcv_spd_y"]].fillna(0.0)

    bsm = add_v2_features(bsm)
    return bsm


# --------------------------------------------------------------------------- #
# v2 features: signal-strength consistency + message history
# --------------------------------------------------------------------------- #
# Path-loss model fitted on GENUINE BSMs of training simulations only:
#     rssi_db ~= RSSI_A + RSSI_B * log10(distance)
# A sender that lies about its position (e.g. constant offset) claims a distance that
# does not match how strong its signal really is.
RSSI_A, RSSI_B = -47.57, -14.71
WINDOW = 10  # last N messages from the same sender, seen by the same receiver


def add_v2_features(bsm: pd.DataFrame) -> pd.DataFrame:
    log_d = np.log10(bsm["dist_to_receiver"].clip(lower=1.0))
    # how much stronger/weaker the signal is than the claimed distance allows
    bsm["rssi_residual"] = bsm["rssi_db"] - (RSSI_A + RSSI_B * log_d)
    # distance the signal strength suggests vs. distance the message claims (log ratio)
    est_d = 10 ** ((bsm["rssi_db"] - RSSI_A) / RSSI_B)
    bsm["dist_rssi_log_ratio"] = log_d - np.log10(est_d.clip(lower=1.0))
    # change in signal strength vs. change predicted from the change in claimed distance
    bsm["_log_d"] = log_d
    d_logd = bsm.groupby(["receiver", "sender"], sort=False)["_log_d"].diff()
    bsm["rssi_trend_mismatch"] = (bsm["rssi_change"] - RSSI_B * d_logd).fillna(0.0)

    # history over the last WINDOW messages of this (receiver, sender) pair
    gg = bsm.groupby(["receiver", "sender"], sort=False)
    roll_src = ["rssi_residual", "position_error", "speed_mismatch", "rssi_trend_mismatch"]
    roll = gg[roll_src].rolling(WINDOW, min_periods=1)
    means = roll.mean().reset_index(level=[0, 1], drop=True)
    bsm["rssi_residual_mean10"] = means["rssi_residual"]
    bsm["position_error_mean10"] = means["position_error"]
    bsm["speed_mismatch_mean10"] = means["speed_mismatch"]
    bsm["rssi_trend_mismatch_mean10"] = means["rssi_trend_mismatch"].abs()
    bsm["rssi_residual_std10"] = (gg["rssi_residual"].rolling(WINDOW, min_periods=2).std()
                                  .reset_index(level=[0, 1], drop=True).fillna(0.0))
    # all evidence collected so far about this sender (grows over time)
    bsm["rssi_residual_cummean"] = gg["rssi_residual"].cumsum() / (bsm["msg_index_in_pair"] + 1)
    bsm = bsm.drop(columns="_log_d")
    return bsm


FEATURES = [
    # raw BSM content
    "pos_x", "pos_y", "spd_x", "spd_y", "pos_noise_x", "pos_noise_y",
    "spd_noise_x", "spd_noise_y", "rssi_db",
    # single-message
    "delay", "speed", "heading", "dist_to_receiver",
    # pair / plausibility
    "dt", "displacement", "implied_speed", "speed_mismatch", "position_error",
    "acceleration", "heading_change", "dist_change_to_receiver", "rssi_change",
    "msg_index_in_pair", "is_first_in_pair",
    # v2: signal-strength consistency + history
    "rssi_residual", "dist_rssi_log_ratio", "rssi_trend_mismatch",
    "rssi_residual_mean10", "rssi_residual_std10", "rssi_residual_cummean",
    "position_error_mean10", "speed_mismatch_mean10", "rssi_trend_mismatch_mean10",
]
ID_COLS = ["sim_id", "receiver", "sender", "messageID", "sendTime", "rcvTime"]
META_COLS = ["sim_attack_type", "density", "attacker_fraction", "repetition"]
LABEL_COLS = ["label", "attacker_type", "attack_name"]


def process_one(tgz_name: str, force: bool = False):
    sim_id = tgz_name.replace("veins_maat.uc1.", "").replace(".tgz", "")
    out_file = SIM_DIR / f"{sim_id}.parquet"
    if out_file.exists() and not force:
        return pd.read_parquet(out_file, columns=["sim_attack_type", "label"]).pipe(
            lambda d: dict(sim_id=sim_id, cached=True, rows=len(d),
                           fake=int(d["label"].sum()),
                           sim_attack_type=int(d["sim_attack_type"].iloc[0]) if len(d) else -1))

    with zipfile.ZipFile(ZIP_PATH) as z:
        meta, bsm, gps = read_simulation(z.read(tgz_name))

    stats = dict(sim_id=sim_id, cached=False, raw_rows=len(bsm))
    bsm = clean(bsm, stats)
    bsm = add_features(bsm, gps)

    bsm["label"] = (bsm["attacker_type"] != 0).astype(np.int8)
    bsm["attack_name"] = bsm["attacker_type"].map(ATTACK_NAMES).fillna("unknown")
    # sanity check of the ground truth: fake BSMs should not be at the true position
    lie = np.hypot(bsm["pos_x"] - bsm["true_x"], bsm["pos_y"] - bsm["true_y"])
    stats["fake_but_at_true_pos"] = int(((bsm["label"] == 1) & (lie < 1e-6)).sum())

    bsm["sim_id"] = sim_id
    bsm["sim_attack_type"] = meta["sim_attack_type"]
    bsm["density"] = DENSITY.get(meta["start_hour"], str(meta["start_hour"]))
    bsm["attacker_fraction"] = meta["attacker_fraction"]
    bsm["repetition"] = meta["repetition"]

    out = bsm[ID_COLS + META_COLS + FEATURES + LABEL_COLS].copy()
    float_cols = out.select_dtypes("float64").columns.difference(["sendTime", "rcvTime"])
    out[float_cols] = out[float_cols].astype(np.float32)
    for c in ["receiver", "sender"]:
        out[c] = out[c].astype(np.int32)
    out[["density", "attack_name", "sim_id"]] = out[["density", "attack_name", "sim_id"]].astype("category")

    SIM_DIR.mkdir(parents=True, exist_ok=True)
    out.to_parquet(out_file, index=False, compression="zstd")

    stats.update(rows=len(out), fake=int(out["label"].sum()),
                 sim_attack_type=meta["sim_attack_type"],
                 density=out["density"].iloc[0] if len(out) else None,
                 attacker_fraction=meta["attacker_fraction"], repetition=meta["repetition"])
    return stats


# --------------------------------------------------------------------------- #
# 6. combine
# --------------------------------------------------------------------------- #
def combine(sample_per_class: int, seed: int = 42):
    files = sorted(SIM_DIR.glob("*.parquet"))
    print(f"\nCombining {len(files)} simulation files ...")

    import pyarrow.parquet as pq
    writer = None
    sample_parts = []
    rng = np.random.default_rng(seed)
    for f in files:
        df = pd.read_parquet(f)
        for c in ["density", "attack_name", "sim_id"]:
            df[c] = df[c].astype(str)
        import pyarrow as pa
        table = pa.Table.from_pandas(df, preserve_index=False)
        if writer is None:
            writer = pq.ParquetWriter(OUT_DIR / "veremi_features.parquet", table.schema,
                                      compression="zstd")
        writer.write_table(table)
        # keep a random 5% per file for the sample pool (keeps memory small)
        sample_parts.append(df.sample(frac=0.05, random_state=int(rng.integers(1e9))))
    if writer:
        writer.close()

    pool = pd.concat(sample_parts, ignore_index=True)
    # stratified on attack_name so every attack type is represented
    sample = (pool.sample(frac=1, random_state=seed)
                  .groupby("attack_name").head(sample_per_class)
                  .reset_index(drop=True))
    sample.to_parquet(OUT_DIR / "veremi_sample.parquet", index=False, compression="zstd")
    print("Sample class counts:\n", sample["attack_name"].value_counts().to_string())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None, help="only first N simulations")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--force", action="store_true", help="re-process cached simulations")
    ap.add_argument("--sample-per-class", type=int, default=200_000)
    args = ap.parse_args()

    with zipfile.ZipFile(ZIP_PATH) as z:
        names = sorted(n for n in z.namelist() if n.endswith(".tgz"))
    if args.limit:
        names = names[: args.limit]
    print(f"Processing {len(names)} simulations with {args.workers} workers")

    results = []
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(process_one, n, args.force): n for n in names}
        for i, fut in enumerate(as_completed(futs), 1):
            try:
                s = fut.result()
                results.append(s)
                print(f"[{i}/{len(names)}] {s['sim_id']}  rows={s['rows']:,}  fake={s['fake']:,}"
                      + ("  (cached)" if s.get("cached") else ""))
            except Exception as e:  # keep going, report at the end
                print(f"[{i}/{len(names)}] FAILED {futs[fut]}: {e!r}")
                results.append(dict(sim_id=futs[fut], error=repr(e)))

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    summary_path = OUT_DIR / "summary.csv"
    fresh = pd.DataFrame([r for r in results if not r.get("cached")])
    if summary_path.exists():  # keep full stats of simulations processed in earlier runs
        prev = pd.read_csv(summary_path)
        if len(fresh):
            prev = prev[~prev["sim_id"].isin(fresh["sim_id"])]
        fresh = pd.concat([prev, fresh], ignore_index=True)
    fresh.sort_values("sim_id").to_csv(summary_path, index=False)

    combine(args.sample_per_class)
    print(f"\nDone. Outputs in {OUT_DIR}")


if __name__ == "__main__":
    main()
