from inference.run_ensemble_verification import *
from datetime import date, timedelta
import csv

base = Path("results/AFNO_BoB_Surf_E14")
root = Path("data")
means = load_norm_stats(root / "mean")
mask = np.isfinite(means["thetao"].squeeze())
origin = date(1993, 1, 1)
with (
    nc.Dataset(root / "ocean.nc") as ds,
    open(Path(__file__).with_name("intervals.csv"), "w") as out,
):
    writer = csv.writer(out)
    writer.writerow(
        ["month", "lead", "variable", "forecast", "coverage", "width", "crps"]
    )
    for m, mon in [(1, "Jan"), (4, "Apr"), (6, "Jun"), (10, "Oct")]:
        paths = [
            next(base.glob("ensemble_ic_" + mon + "*")),
            base / "half_amplitude" / mon,
        ]
        arrays = [np.load(p / "ensemble_predictions.npy", mmap_mode="r") for p in paths]
        for k in range(1, 10):
            dt = date(2020, m, 14) + timedelta(days=k)
            print(dt, flush=True)
            for vi, v in enumerate(["thetao", "so"]):

                def obs(day):
                    return np.ma.filled(ds[v][(day - origin).days, 0], np.nan).astype(
                        np.float32
                    )

                truth = obs(dt)
                ref = np.stack([obs(dt.replace(year=y)) for y in range(1993, 2019)])
                for name, A in zip(
                    ["climatology", "full", "half"],
                    [ref]
                    + [
                        np.stack(
                            [
                                denormalize(interp_to_glorys(z), v, means)
                                for z in a[:, k - 1, vi]
                            ]
                        )
                        for a in arrays
                    ],
                ):
                    assert (
                        np.isfinite(A[:, mask]).all() and np.isfinite(truth[mask]).all()
                    )
                    lo, hi = np.quantile(A[:, mask], [0.05, 0.95], axis=0)
                    writer.writerow(
                        [
                            m,
                            k,
                            v,
                            name,
                            ((truth[mask] >= lo) & (truth[mask] <= hi)).mean(),
                            (hi - lo).mean(),
                            compute_crps(A, truth, mask),
                        ]
                    )
            out.flush()
