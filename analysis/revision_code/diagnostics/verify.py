from pathlib import Path
import pandas as pd, numpy as np
import stats

w = Path(__file__).resolve().parent
z = np.load(w / "paired_input.npz")
assert np.array_equal(z["dates"], stats.dates.values)
cv = np.load(w / "convlstm" / "per_start.npz")
x = cv["rmse"]
assert x.shape == (2060, 9, 5)
paired = pd.read_csv(w.parent.parent / "uncertainty" / "paired_rmse.csv")
assert len(paired) == 930
for name, series in [
    ("AFNO RT", z["AFNO14"]),
    ("ConvLSTM", x),
    ("Persistence", z["P"]),
]:
    for col in ["A", "B"]:
        for r in paired[
            (paired["model_" + col] == name) & (paired.lead == "1-9")
        ].itertuples():
            np.testing.assert_allclose(
                getattr(r, "mean_" + col),
                series[:, :, list(cv["fields"]).index(r.field)].mean(),
                atol=1e-7,
            )
print("ConvLSTM paired means verified.")
s = np.load(w / "ssh_samples.npz")
a = pd.read_csv(w / "ssh.csv")
assert len(a) == 72
for code, u in a.groupby("model"):
    rm, ma, b, r, f, y, n = s[code].transpose(2, 0, 1)
    terms = np.stack([b * b, (f - y) ** 2, 2 * f * y * (1 - r)], -1)
    np.testing.assert_allclose(terms.sum(-1), rm**2, atol=1e-10)
    np.testing.assert_allclose(
        terms.mean(0) * 10000, u[["bias2_cm2", "amplitude_cm2", "pattern_cm2"]]
    )
for name in ["shifted", "era5"]:
    t = pd.read_csv(w / (name + "_detail.csv"))
    k = ["start", "lead", "variable"]
    q = [
        t[t.case == c].set_index(k).drop(columns="case")
        for c in ["reference", "alternative", "difference"]
    ]
    np.testing.assert_allclose(q[1] - q[0], q[2], atol=1e-12)
    assert len(q[2]) == (800 if name == "shifted" else 36)
orig = pd.read_csv(w / "AFNO_minus_persistence.csv")
stats.intervals(z["AFNO14"], z["P"], "repeat")
pd.testing.assert_frame_equal(
    orig.iloc[:, 1:], pd.read_csv(w / "repeat.csv").iloc[:, 1:]
)
print(
    "Persistence, SSH decomposition, forcing contrasts and paired intervals verified."
)
