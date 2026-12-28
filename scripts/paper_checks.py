"""Check the published numerical inputs without model checkpoints."""

from pathlib import Path
import pandas as pd
import numpy as np
import re

root = Path(__file__).resolve().parents[1]
a = root / "analysis"
e = a / "revision_code" / "multistart"
d = e.parent / "diagnostics"
g = pd.read_csv(a / "grid_check/grid_daily.csv")
assert len(g) == 357 * 5 * 5 and set(g.model) == {"e13"}
means = g.groupby(["size", "field"])[["rmse", "r"]].mean()
ref = (
    pd.read_csv(a / "grid_check/grid_summary.csv")
    .set_index(["grid", "field"])
    .sort_index()
)
np.testing.assert_allclose(means, ref[["mean_rmse", "mean_r"]])
print("Grid comparison verified")
x = pd.read_csv(a / "validation2019/daily.csv")
assert x.start.nunique() == 356 and x.target.max() == "2019-12-31"
m = x[x.lead.isin([3, 5, 7, 9])].groupby("R")[["zos", "vo"]].mean()
assert (m.idxmin() == 3).all()
print("Rollout length check", m)
scores = pd.read_csv(a / "table8.csv")["sst_rmse"]
record = root / "reproduction/table8/results_ablation.txt"
if record.exists():
    original = re.findall(r"Temperature Metrics - RMSE Mean: ([0-9.]+)", record.read_text())
    np.testing.assert_allclose(scores, np.array(original, dtype=float))
assert len(scores) == 9
print("Table 8 SST RMSE", *[round(float(s), 3) for s in scores])
for field in ["thetao", "so"]:
    one, rt = [
        np.load(
            a / f"uncertainty/inputs/results/AFNO_BoB_Surf_E{i}/rmse_histograms.npz"
        )[f"rmse_{field}_9"]
        for i in [13, 14]
    ]
    print(
        "Day nine",
        field,
        "wins",
        sum(rt < one),
        "99th percentiles",
        np.percentile([one, rt], 99, axis=1),
    )
b = pd.read_csv(e / "results/by_start.csv")
assert len(b) == 4500 and b.start.nunique() == 20
np.testing.assert_allclose(b.spread / b.rmse, b.spread_skill)
keys = ["start", "lead", "variable"]
for path, mode in [("original_joint", "joint"), ("controls", "full")]:
    t = pd.read_csv(d / (path + ".csv"))
    if mode == "full":
        t = t[t["product"] == "tigge"]
    j = t.merge(b[b["mode"] == mode], on=keys, validate="one_to_one")
    assert len(j) == len(t)
    for col in ["spread", "spread_skill", "rmse", "crps"]:
        np.testing.assert_allclose(j[col + "_x"], j[col + "_y"])
print("Ensemble inputs verified")
