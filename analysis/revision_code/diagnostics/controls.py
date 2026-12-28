from ensemble_ready import *
import pandas as pd

D = Path("results/AFNO_BoB_Surf_E14")
rows = []
for m, name in [(1, "Jan"), (10, "Oct")]:
    src, i = locate(2020, m)
    for kind, path in [
        ("era5", D / "era5_matched" / name),
        ("tigge", D / f"ensemble_ic_{name}_14{m:02d}2020"),
    ]:
        a = np.load(path / "ensemble_predictions.npy", mmap_mode="r")
        assert a.shape == (50, 9, 5, 224, 224)
        for k in range(1, 10):
            for j, v in enumerate(OCEAN_VARS[:2]):
                rows.append(
                    dict(
                        start=20200014 + 100 * m,
                        lead=k,
                        variable=v,
                        product=kind,
                        **score(a, src, i, m, k, v, j),
                    )
                )
b = pd.DataFrame(rows)
b.to_csv(Path(os.environ["W"]) / "controls.csv", index=False)
print(
    b.groupby(["product", "variable"])[["rmse", "coverage90", "spread", "crps"]].mean()
)
