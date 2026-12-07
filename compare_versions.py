"""Compare baseline (v1 features, results/baseline_v1/) with new features (v2, results/)."""
from pathlib import Path

import pandas as pd

RES = Path(__file__).resolve().parent / "results"
V1 = RES / "baseline_v1"

pd.set_option("display.width", 200)
out = []
for task in ["binary", "multiclass"]:
    a = pd.read_csv(V1 / f"metrics_{task}.csv").set_index("model")["f1"]
    b = pd.read_csv(RES / f"metrics_{task}.csv").set_index("model")["f1"]
    t = pd.DataFrame({"f1_before": a, "f1_after": b})
    t["change"] = t["f1_after"] - t["f1_before"]
    t = t.sort_values("f1_after", ascending=False).round(4)
    out.append(f"===== {task} F1 =====\n{t.to_string()}\n")

a = pd.read_csv(V1 / "per_attack_recall_binary.csv", index_col=0)
b = pd.read_csv(RES / "per_attack_recall_binary.csv", index_col=0)
for col in ["const_offset", "eventual_stop", "false_alarm_rate"]:
    t = pd.DataFrame({"before": a[col], "after": b[col]})
    t["change"] = t["after"] - t["before"]
    out.append(f"===== binary: {col} (recall; for false_alarm_rate lower is better) =====\n"
               f"{t.sort_values('after', ascending=col == 'false_alarm_rate').round(4).to_string()}\n")

text = "\n".join(out)
print(text)
(RES / "comparison_v1_vs_v2.txt").write_text(text)
