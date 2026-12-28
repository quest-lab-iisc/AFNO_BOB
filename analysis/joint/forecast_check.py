from inference.run_ensemble_verification import *
import os, csv, time
from datetime import date, timedelta

R = Path(os.environ["R"])
root = Path("data")
means = load_norm_stats(root / "mean")
mask = np.isfinite(means["thetao"].squeeze())
origin = date(1993, 1, 1)
with nc.Dataset(root / "ocean.nc") as ds, open(R / "forecast_check.csv", "w") as out:
    w = csv.writer(out)
    w.writerow(
        [
            "month",
            "lead",
            "variable",
            "coverage",
            "width",
            "crps",
            "min",
            "max",
            "flagged",
            "members",
        ]
    )
    for m, mon in [(1, "Jan"), (4, "Apr"), (6, "Jun"), (10, "Oct")]:
        d = R / mon
        for _ in range(150):
            if (d / "ensemble_metadata.json").exists():
                break
            time.sleep(2)
        a = np.load(d / "ensemble_predictions.npy", mmap_mode="r")
        assert a.shape == (50, 9, 5, 224, 224)
        for k in range(1, 10):
            dt = date(2020, m, 14) + timedelta(days=k)
            for vi, v in enumerate(["thetao", "so"]):
                truth = np.ma.filled(ds[v][(dt - origin).days, 0], np.nan).astype(
                    np.float32
                )
                A = np.stack(
                    [
                        denormalize(interp_to_glorys(z), v, means)
                        for z in a[:, k - 1, vi]
                    ]
                )
                B = A[:, mask]
                assert np.isfinite(B).all() and np.isfinite(truth[mask]).all()
                lo, hi = np.quantile(B, [0.05, 0.95], axis=0)
                flag = (
                    ((B.min(1) < 15) | (B.max(1) > 35)) if vi == 0 else (B.min(1) < 0)
                )
                w.writerow(
                    [
                        mon,
                        k,
                        v,
                        ((truth[mask] >= lo) & (truth[mask] <= hi)).mean(),
                        (hi - lo).mean(),
                        compute_crps(A, truth, mask),
                        B.min(),
                        B.max(),
                        flag.sum(),
                        " ".join(map(str, np.where(flag)[0] + 1)),
                    ]
                )
            out.flush()
        print(mon, "complete")
