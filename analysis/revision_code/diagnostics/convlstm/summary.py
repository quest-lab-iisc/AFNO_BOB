"""Regenerate ConvLSTM scores and update the comparison curves without GPU access."""

from pathlib import Path
import numpy as np, pandas as pd, re

d = Path(__file__).resolve().parent
data = np.load(d / "per_start.npz")
assert list(data["fields"]) == "thetao so uo vo zos".split() and list(
    data["segments"]
) == [357, 1703]
fields = ["SST", "SSS", "U", "V", "SSH"]
report = (d / "forecast_metrics_combined.txt").read_text()
for key, label in [("rmse", "RMSE"), ("pearson", "Pearson Corr")]:
    x = data[key]
    assert x.shape == (2060, 9, 5) and np.isfinite(x).all()
    vals = re.findall(label + r":\s+([-0-9.]+)", report)[:45]
    np.testing.assert_allclose(
        x.mean(0), np.array(vals, float).reshape(9, 5), atol=5.1e-7
    )
rows = []
for period, i in [("all", 0), ("2021-25", 357)]:
    for k in range(10):
        for j, f in enumerate(fields):
            vals = [data[key][i:, :, j].mean(0) for key in ["rmse", "pearson"]]
            rows.append(
                [
                    "ConvLSTM",
                    period,
                    k + 1 if k < 9 else "1-9",
                    f,
                    *[z[k] if k < 9 else z.mean() for z in vals],
                ]
            )
p = d.parent / "curves.csv"
a = pd.read_csv(p)
c = pd.DataFrame(rows, columns=a.columns)
t = pd.concat([a[a.model != "ConvLSTM"], c[c.lead != "1-9"]])
assert len(t) == 900 and not t.duplicated(["model", "period", "field", "lead"]).any()
t.to_csv(p, index=False)
out = t.groupby(["model", "period", "field"])[["rmse", "r"]].mean().reset_index()
out.to_csv(d.parent / "comparison.csv", index=False)
for v in fields:
    b = t[(t.field == v) & (t.period == "all")].pivot(
        index="lead", columns="model", values="rmse"
    )
    print(
        v,
        "ConvLSTM better than persistence at leads",
        list(b.index[b.ConvLSTM < b.P]),
        "AFNO RT beats ConvLSTM",
        sum(b.AFNO14 < b.ConvLSTM),
        "reduction vs P, AFNO RT vs Conv",
        100 * (1 - b.ConvLSTM.mean() / b.P.mean()),
        100 * (1 - b.AFNO14.mean() / b.ConvLSTM.mean()),
    )
