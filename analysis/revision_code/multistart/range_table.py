"""Rebuild Table 11 from member extrema on the common GLORYS ocean grid."""

from pathlib import Path
import numpy as np
import pandas as pd


def table(folder):
    root = Path(folder)
    x = pd.read_csv(root / "member_ranges.csv.gz", float_precision="round_trip")
    upper = float(np.load(root / "bounds.npz")["hi"][1])
    assert (
        len(x) == 50000 and not x.duplicated(["mode", "start", "member", "lead"]).any()
    )
    assert x.groupby(["mode", "start", "lead"]).size().eq(50).all()
    assert set(x.lead) == set(range(10)) and set(x.member) == set(range(1, 51))
    assert np.isfinite(x.to_numpy()[:, 2:].astype(float)).all()
    x["SST"] = (x.sst_min < 15) | (x.sst_max > 35)
    x["SSS low"] = x.sss_min < 0
    x["SSS high"] = x.sss_max > upper
    modes = {
        "forcing_only": "Forcing only",
        "full": "Full EOF",
        "half": "Half EOF",
        "joint": "Screened joint",
        "ocean_only": "Ocean only",
    }
    keys = ["mode", "start", "lead"]
    assert set(x["mode"]) == set(modes)
    saved = pd.read_csv(root / "results/by_start.csv")
    for v, col, flag in [("thetao", "sst", "SST"), ("so", "sss", "SSS low")]:
        a = x[x.lead > 0].groupby(keys)
        b = saved[saved.variable == v].set_index(keys).sort_index()
        assert a.size().index.equals(b.index)
        np.testing.assert_allclose(
            a[col + "_min"].min(), b.minimum, rtol=1e-7, atol=1e-7
        )
        np.testing.assert_allclose(
            a[col + "_max"].max(), b.maximum, rtol=1e-7, atol=1e-7
        )
        np.testing.assert_array_equal(a[flag].sum(), b.flagged_members)
    counts = x.groupby(["mode", "lead"])[["SST", "SSS low", "SSS high"]].sum()
    assert counts.loc["joint"].loc[0].sum() == 0
    rows = []
    for i, label in enumerate(counts.columns):
        if i:
            rows.append(r"\midrule")
        for j, (mode, name) in enumerate(modes.items()):
            cells = [label if not j else "", name] + [
                str(counts.loc[(mode, k), label]) for k in [0, 1, 2, 3, 6, 9]
            ]
            rows.append(" & ".join(cells) + r"\\")
    return rows


if __name__ == "__main__":
    here = Path(__file__).resolve().parent
    print("\n".join(table(here)))
