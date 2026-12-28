import os, pandas as pd, numpy as np
from pathlib import Path

W = Path(__file__).resolve().parent
fields = ["rmse", "mae", "bias", "spread", "crps", "coverage90", "width90"]
idx = ["start", "lead", "variable"]
ref = pd.read_csv(W / "original_joint.csv")
alt = pd.concat([pd.read_csv(f) for f in (W / "shift").glob("*.csv")])


def paired(a, b, name):
    a = a.set_index(idx)[fields].sort_index()
    b = b.set_index(idx)[fields].sort_index()
    assert a.index.equals(b.index) and not a.index.duplicated().any()
    d = b - a
    assert np.isfinite(d).all().all()
    z = pd.concat(
        [a, b, d], keys=["reference", "alternative", "difference"], names=["case"]
    ).reset_index()
    z.to_csv(W / (name + "_detail.csv"), index=False)
    t = z.groupby(["case", "variable"])[fields].mean()
    print(t.loc["difference"].round(5).to_string())
    t.to_csv(W / (name + "_means.csv"))
    z.groupby(["case", "variable", "lead"])[fields].mean().to_csv(
        W / (name + "_lead.csv")
    )
    print(
        "lower CRPS by start",
        d.groupby(["start", "variable"]).crps.mean().unstack().lt(0).sum(),
    )


assert len(alt) == 800
paired(ref[ref.lead < 9], alt, "shifted")
c = pd.read_csv(W / "controls.csv")
paired(c[c["product"] == "tigge"], c[c["product"] == "era5"], "era5")
