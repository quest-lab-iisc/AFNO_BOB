from base import *
from inference.run_ensemble_verification import compute_crps
import csv

with open(R / "reference.csv", "w") as f, open(R / "initial_counts.csv", "w") as g:
    w = csv.writer(f)
    w.writerow(["start", "lead", "variable", "crps", "coverage90", "width90"])
    a = csv.writer(g)
    a.writerow(["start", "mode", "variable", "flagged_members"])
    for name, m in months.items():
        eof = load_season_eofs(Path("data/eof_perturbations"), get_season(m))
        for y in range(2020, 2025):
            src, i = locate(y, m)
            ref = from_ds(cfg, i, src, tr, means)
            day = f"{y}{m:02d}14"
            for mode, scale in [("full", 1.0), ("half", 0.5)]:
                rng = np.random.default_rng(42)
                counts = np.zeros(2, int)
                for n in range(50):
                    state = apply_perturbation_to_ocean_state(
                        ref, generate_ic_perturbation(eof, rng, scale=scale)
                    )
                    z = native(torch.cat([state[v] for v in OCEAN_VARS]).numpy())[
                        :, mask
                    ]
                    counts += np.array(
                        [((z[0] < 15) | (z[0] > 35)).any(), (z[1] < 0).any()]
                    )
                for v, count in zip(OCEAN_VARS, counts):
                    a.writerow([day, mode, v, count])
        for k in range(1, 10):
            ii = [
                np.where(dates == np.datetime64(f"{t}-{m:02d}-{14 + k}"))[0][0]
                for t in range(1993, 2019)
            ]
            for v in OCEAN_VARS[:2]:
                z = ds[v].isel(time=ii).values.squeeze()
                p, q = np.percentile(z[:, mask], [5, 95], axis=0)
                for y in range(2020, 2025):
                    src, i = locate(y, m)
                    truth = src[v][i + k].values.squeeze()
                    a0 = truth[mask]
                    w.writerow(
                        [
                            f"{y}{m:02d}14",
                            k,
                            v,
                            compute_crps(z, truth, mask),
                            np.mean((a0 >= p) & (a0 <= q)),
                            np.mean(q - p),
                        ]
                    )
