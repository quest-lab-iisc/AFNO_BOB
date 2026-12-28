from data_pipeline.prepare_tigge_ensemble import (
    ATM_VARS,
    PARAM_ID,
    load_norm_stats,
    build_regrid_interpolators,
    regrid_field,
    normalize_and_interp,
)
from pathlib import Path
import eccodes as ec, numpy as np, os, sys, csv, time

root = Path(__file__).resolve().parent
means, std = load_norm_stats(Path(os.environ["MEAN_DIR"]))


def convert(day, name, f):
    old = day.startswith("2020")
    out = root / "forcing" / day
    out.mkdir(exist_ok=True)
    marker = out / "verified"
    if marker.exists():
        return
    print("Reading", day)
    arrays = {}
    seen = set()
    with open(f, "rb") as h:
        while (g := ec.codes_grib_new_from_file(h)) is not None:
            try:
                date, hour, num, p, step, start, npts = [
                    ec.codes_get(g, k)
                    for k in (
                        "dataDate",
                        "dataTime",
                        "number",
                        "paramId",
                        "endStep",
                        "startStep",
                        "numberOfPoints",
                    )
                ]
                assert (
                    str(date) == day
                    and hour == 0
                    and 1 <= num <= 50
                    and p in PARAM_ID.values()
                    and step in range(24, 217, 24)
                ), (date, hour, num, p, step)
                if p in (176, 228228):
                    assert start == 0, (p, start, step)
                assert (num, p, step) not in seen
                seen.add((num, p, step))
                if p not in arrays:
                    coords = np.array(
                        [ec.codes_get_array(g, k) for k in ("latitudes", "longitudes")]
                    )
                    if not arrays:
                        grid = coords
                        interp = build_regrid_interpolators(*grid)
                    assert np.array_equal(grid, coords)
                    arrays[p] = np.empty((50, 9, npts), np.float32)
                arrays[p][num - 1, step // 24 - 1] = ec.codes_get_values(g)
            finally:
                ec.codes_release(g)
    assert len(seen) == 2700, len(seen)
    for p in (176, 228228):
        a = arrays[p]
        a[:, 1:] = np.diff(a, axis=1)
    for i in range(50):
        file = out / f"{day}_m{i + 1:02d}.npy"
        if old:
            file = (
                Path("data/tigge_ensemble") / f"Tigge_{name}_2020_ens_m{i + 1:02d}.npy"
            )
        if not old or i == 0:
            a = np.empty((1, 9, 6, 224, 224), np.float32)
            for j, v in enumerate(ATM_VARS):
                for k in range(9):
                    a[0, k, j] = normalize_and_interp(
                        regrid_field(arrays[PARAM_ID[v]][i, k], *interp), v, means, std
                    )
            assert np.isfinite(a).all()
            if old:
                print(day, "replay max difference", abs(np.load(file) - a).max())
                np.testing.assert_allclose(np.load(file), a, rtol=1e-5, atol=1e-5)
            else:
                with open(file.with_suffix(".tmp"), "wb") as h:
                    np.save(h, a)
                file.with_suffix(".tmp").replace(file)
        arr = np.load(file, mmap_mode="r")
        assert arr.shape == (1, 9, 6, 224, 224) and np.isfinite(arr).all()
    marker.write_text(str(len(seen)))
    print("verified", day)


while True:
    rows = []
    for y in range(2020, 2025):
        for m, name in zip((1, 4, 6, 10), ("Jan", "Apr", "Jun", "Oct")):
            day = f"{y}{m:02d}14"
            f = (
                Path(f"data/Tigge_{name}_2020_ens.grib")
                if y == 2020
                else root / "raw" / (day + ".grib")
            )
            if f.exists():
                convert(day, name, f)
            rows.append(
                [
                    day,
                    day[:6] + "15",
                    day[:6] + "23",
                    f.exists(),
                    (root / "forcing" / day / "verified").exists(),
                    (root / "states" / str(y) / "audit.csv").exists(),
                ]
            )
    with open(root / "manifest.tmp", "w") as h:
        w = csv.writer(h)
        w.writerow(
            [
                "start_00UTC",
                "first_valid",
                "last_valid",
                "raw",
                "forcing_verified",
                "states_screened",
            ]
        )
        w.writerows(rows)
    (root / "manifest.tmp").replace(root / "manifest.csv")
    if all(all(r[3:]) for r in rows) or "--watch" not in sys.argv:
        break
    time.sleep(45)
