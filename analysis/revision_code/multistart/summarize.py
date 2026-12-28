import pandas as pd, os
from pathlib import Path

out = Path(os.environ["R"]) / "results"
a = pd.concat(
    [pd.read_csv(p) for p in sorted((out / "ensemble").glob("*.csv"))],
    ignore_index=True,
)
keys = ["mode", "lead", "variable"]
assert len(a) == 20 * 5 * 9 * 5 and not a.duplicated(["start"] + keys).any()
assert a.groupby(keys).start.nunique().eq(20).all()
a.to_csv(out / "by_start.csv", index=False)
for label, subset in [
    ("all", a),
    ("new", a[a.start >= 20210101]),
    ("original", a[a.start < 20210101]),
]:
    b = subset.groupby(keys).mean(numeric_only=True).drop(columns="start")
    b["n_starts"] = subset.groupby(keys).start.nunique()
    b["pooled_crpss"] = 1 - b.crps / b.clim_crps
    b.to_csv(out / (label + ".csv"))
