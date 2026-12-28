from base import *
from inference.run_ensemble_verification import compute_metrics, compute_crps
import pandas as pd

out = Path(__file__).resolve().parent
rows = []
for name, m in months.items():
    for k in range(1, 10):
        ii = [
            np.where(dates == np.datetime64(f"{t}-{m:02d}-{14 + k}"))[0][0]
            for t in range(1993, 2019)
        ]
        for v in OCEAN_VARS[:2]:
            z = ds[v].isel(time=ii).values.squeeze()
            assert z.shape[0] == 26 and np.isfinite(z[:, mask]).all()
            spread = z[:, mask].astype(float).std(axis=0).mean()
            p, q = np.percentile(z[:, mask], [5, 95], axis=0)
            for y in range(2020, 2025):
                src, i = locate(y, m)
                truth = src[v][i + k].values.squeeze()
                a = truth[mask]
                rmse = compute_metrics(z.mean(0), truth, mask)["rmse"]
                rows.append(
                    [
                        int(f"{y}{m:02d}14"),
                        k,
                        v,
                        compute_crps(z, truth, mask),
                        np.mean((a >= p) & (a <= q)),
                        np.mean(q - p),
                        spread,
                        rmse,
                        spread / rmse,
                    ]
                )
idx = ["start", "lead", "variable"]
q = pd.DataFrame(
    rows,
    columns=idx + ["crps", "coverage90", "width90", "spread", "rmse", "spread_skill"],
)
old = pd.read_csv(R / "reference_original.csv")
pd.testing.assert_frame_equal(
    old.sort_values(idx).reset_index(drop=True),
    q[old.columns].sort_values(idx).reset_index(drop=True),
    atol=1e-7,
    rtol=1e-7,
)
assert len(q) == 360 and np.isfinite(q.spread_skill).all()
q.to_csv(out / "reference.csv", index=False)
print(q.groupby(["variable", "lead"]).spread_skill.mean())
