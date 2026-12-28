"""Reproduce Table 4 from the nine lead-specific RMSEs before tabular rounding."""

from pathlib import Path
import pandas as pd
import numpy as np

d = Path(__file__).resolve().parent
models = [
    "P",
    "ConvLSTM",
    "FNO03",
    "FNO04",
    "UNO03",
    "UNO04",
    "TFNO03",
    "TFNO04",
    "AFNO13",
    "AFNO14",
]
labels = [
    "Persistence",
    "ConvLSTM",
    "FNO 1T",
    "FNO RT",
    "U-NO 1T",
    "U-NO RT",
    "TFNO 1T",
    "TFNO RT",
    "AFNO 1T",
    "AFNO RT",
]
fields = ["SST", "SSS", "SSH", "U", "V"]
a = pd.read_csv(d / "curves.csv")
a = a[(a.period == "all") & (a.lead.astype(str) != "1-9")]
assert len(a) == 450 and not a.duplicated(["model", "lead", "field"]).any()
m = a.groupby(["model", "field"]).rmse.mean().unstack().loc[models, fields]
b = (
    pd.read_csv(d / "comparison.csv")
    .query('period=="all"')
    .pivot(index="model", columns="field", values="rmse")
)
np.testing.assert_allclose(m, b.loc[models, fields], atol=1e-10)
s = 100 * (1 - m / m.loc["P"])
s.index = labels
s.to_csv(d / "skill.csv", index_label="model")
print(s.to_string(float_format=lambda x: f"{x:.1f}"))
