"""Count members with at least one out-of-range ocean value after native-grid reconstruction."""

from pathlib import Path
import csv
import numpy as np
from inference.run_ensemble_verification import (
    load_norm_stats,
    denormalize,
    interp_to_glorys,
)

base = Path("results/AFNO_BoB_Surf_E14")
means = load_norm_stats(Path("data/mean"))
with open("member_screens.csv", "w", newline="") as dest:
    w = csv.writer(dest)
    w.writerow(["month", "experiment", "lead", "field", "flagged_members", "total"])
    for month in ["Jan", "Apr", "Jun", "Oct"]:
        paths = {
            "full": next(base.glob("ensemble_ic_" + month + "*")),
            "half": base / "half_amplitude" / month,
        }
        if month in ["Jan", "Oct"]:
            paths["ERA5"] = base / "era5_matched" / month
        for model, path in paths.items():
            a = np.load(path / "ensemble_predictions.npy", mmap_mode="r")
            assert len(a) == 50
            for k in range(1, 10):
                for vi, v in enumerate(["thetao", "so"]):
                    mask = np.isfinite(means[v].squeeze())
                    count = 0
                    for z in a[:, k - 1, vi]:
                        x = denormalize(interp_to_glorys(z), v, means)[mask]
                        assert np.isfinite(x).all()
                        count += int(
                            x.min() < 0 if vi else (x.min() < 15 or x.max() > 35)
                        )
                    w.writerow([month, model, k, v, count, len(a)])
