"""Run with Python 3 and NumPy from any directory. No model inference required."""

import csv
from pathlib import Path
import numpy as np

root = Path(__file__).resolve().parent
names = ["AFNO", "FNO", "TFNO", "UNO"]
fields = ["thetao", "so", "uo", "vo", "zos"]
leads = [1, 3, 5, 7, 9]
models = [x + " " + y for x in names for y in ("1T", "RT")]
# Archive order in compute_rmse_histograms.py, confirmed in all eight logs (0 skips).
dates = np.r_[
    np.arange("2020-01-01", "2020-12-23", dtype="datetime64[D]"),
    np.arange("2021-01-01", "2025-08-31", dtype="datetime64[D]"),
]
assert len(dates) == 2060 and str(dates[357]) == "2021-01-01"


def load(model):
    name, training = model.split()
    code = (13 if name == "AFNO" else 3) + int(training == "RT")
    run = f"{name}_BoB_Surf_E{code:02d}"
    with np.load(root / "inputs" / "results" / run / "rmse_histograms.npz") as z:
        a = np.array([[z[f"rmse_{field}_{k}"] for k in leads] for field in fields])
    assert a.shape == (5, 5, len(dates)) and np.isfinite(a).all()
    a = a.transpose(2, 0, 1)
    combined = (root / "combined_metrics.txt").read_text().splitlines()
    i = combined.index(run + "/forecast_metrics_combined.txt")
    ref = np.array(
        [float(l.split(":")[1]) for l in combined[i + 1 : i + 91 : 2]]
    ).reshape(9, 5)
    error = abs(a.mean(0) - ref[::2].T).max()
    print(run, "full period maximum absolute difference:", error)
    assert error < 0.00001
    return a


x = np.stack([load(m) for m in models], axis=1)
# Multiple comparisons are descriptive. Never resample models or fields independently.
pairs = [(i + 1, i) for i in range(0, 8, 2)] + [(1, i) for i in range(2, 8)]
d = root.parent / "revision_code" / "diagnostics"
c = np.load(d / "convlstm" / "per_start.npz")
p = np.load(d / "paired_input.npz")
assert list(c["fields"]) == fields and list(c["segments"]) == [357, 1703]
assert np.array_equal(p["dates"], dates)
extra = np.stack([c["rmse"], p["P"]], axis=1).transpose(0, 1, 3, 2)
x = np.concatenate([x, extra[:, :, :, ::2]], axis=1)
models += ["ConvLSTM", "Persistence"]
pairs += [(1, 8), (8, 9)]
# Append one lead-average contrast per field, preserving the paired resampling indices.
avg = np.stack([p["AFNO14"], c["rmse"], p["P"]], axis=1).mean(2)
n = len(x)
for v in (0, 1):
    print(fields[v], "RT wins at lead 9", int((x[:, 1, v, 4] < x[:, 0, v, 4]).sum()))
R = 10000
rng_late = np.random.default_rng(20261221)
rng_early = np.random.default_rng(20261222)


def sample_weights(length, n, rng):
    # Draw circular blocks, trim final block at n. Compute counts by range updates.
    q = (n + length - 1) // length
    starts = rng.integers(0, n, size=(R, q))
    stops = starts + length
    stops[:, -1] -= length * q - n
    w = np.zeros((R, n + 1), dtype=np.int16)
    rows = np.arange(R)[:, None]
    np.add.at(w, (rows, starts), 1)
    np.add.at(w, (rows, stops % n), -1)
    w[:, 0] += (stops >= n).sum(1)
    w = np.cumsum(w[:, :n], axis=1, dtype=np.int16)
    assert np.all(w.sum(axis=1) == n) and w.min() >= 0
    return w.astype(float) / n


with open(root / "paired_rmse.csv", "w", newline="") as f:
    out = csv.writer(f)
    out.writerow(
        [
            "period",
            "n_starts",
            "block_days",
            "model_A",
            "model_B",
            "field",
            "lead",
            "mean_A",
            "mean_B",
            "A_minus_B",
            "lower_95",
            "upper_95",
        ]
    )
    for length in [30, 14, 60]:
        # Keep both segment lengths fixed and never bridge the missing start dates.
        weights = sample_weights(length, 357, rng_early)
        early = (weights @ x[:357].reshape(357, -1)).reshape(R, *x.shape[1:])
        avge = weights @ avg[:357].reshape(357, -1)
        weights = sample_weights(length, 1703, rng_late)
        later = (weights @ x[357:].reshape(1703, -1)).reshape(R, *x.shape[1:])
        avgl = weights @ avg[357:].reshape(1703, -1)
        full = (357 * early + 1703 * later) / n
        period, y, sim = "2020-2025", x, full
        for i, j in pairs:
            bounds = np.quantile(sim[:, i] - sim[:, j], [0.025, 0.975], axis=0)
            for v, field in enumerate(fields):
                for k, lead in enumerate(leads):
                    a, b = y[:, [i, j], v, k].mean(0)
                    out.writerow(
                        [
                            period,
                            len(y),
                            length,
                            models[i],
                            models[j],
                            field,
                            lead,
                            a,
                            b,
                            a - b,
                            *bounds[:, v, k],
                        ]
                    )
        simu = ((357 * avge + 1703 * avgl) / n).reshape(R, 3, 5)
        for i, j in [(0, 1), (1, 2)]:
            bounds = np.quantile(simu[:, i] - simu[:, j], [0.025, 0.975], axis=0)
            names_avg = ["AFNO RT", "ConvLSTM", "Persistence"]
            for v, field in enumerate(fields):
                a, b = avg[:, [i, j], v].mean(0)
                out.writerow(
                    [
                        period,
                        n,
                        length,
                        names_avg[i],
                        names_avg[j],
                        field,
                        "1-9",
                        a,
                        b,
                        a - b,
                        *bounds[:, v],
                    ]
                )
