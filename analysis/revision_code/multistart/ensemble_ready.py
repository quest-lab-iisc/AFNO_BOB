from screen import *
from inference.run_ensemble_verification import compute_metrics, compute_crps
import sys

modes = ("joint", "forcing_only", "full", "half")


def score(pred, source, index, m, k, v, vi):
    y = source[v][index + k].values.squeeze()
    x = pred[:, k - 1, vi]
    z = np.stack([denormalize(interp_to_glorys(a), v, means) for a in x])
    assert np.isfinite(z[:, mask]).all() and np.isfinite(y[mask]).all()
    avg = denormalize(interp_to_glorys(x.mean(0)), v, means)
    r = compute_metrics(avg, y, mask)
    r["crps"] = compute_crps(z, y, mask)
    r["spread"] = float(z[:, mask].std(axis=0, dtype=np.float64).mean())
    r["spread_skill"] = r["spread"] / r["rmse"]
    p, q = np.percentile(z[:, mask], [5, 95], axis=0)
    r["coverage90"] = np.mean((p <= y[mask]) & (y[mask] <= q))
    r["width90"] = np.mean(q - p)
    r["minimum"] = z[:, mask].min()
    r["maximum"] = z[:, mask].max()
    if vi < 2:
        flags = (z[:, mask] < 15) | (z[:, mask] > 35) if vi == 0 else z[:, mask] < 0
        r["flagged_members"] = int(flags.any(1).sum())
        r["flagged_fraction"] = flags.mean()
    hist = np.array(
        [
            np.searchsorted(dates, np.datetime64(f"{yr}-{m:02d}-{14 + k}"))
            for yr in range(1993, 2019)
        ]
    )
    climate = ds[v].isel(time=hist).values.squeeze()
    assert np.isfinite(climate[:, mask]).all()
    r["clim_crps"] = compute_crps(climate, y, mask)
    r["crpss"] = 1 - r["crps"] / r["clim_crps"]
    return r


def forcing(day, name, n):
    f = (
        Path("data/tigge_ensemble") / f"Tigge_{name}_2020_ens_m{n:02d}.npy"
        if day.startswith("2020")
        else R / "forcing" / day / f"{day}_m{n:02d}.npy"
    )
    a = np.load(f)[0]
    assert a.shape == (9, 6, 224, 224) and np.isfinite(a).all()
    return a


def main(check):
    device = torch.device("cpu" if check else "cuda:0")
    model = AFNONet(cfg)
    model.load_state_dict(
        torch.load(
            "results/models/AFNO_BoB_Surf_E14.pth",
            map_location="cpu",
            weights_only=True,
        )
    )
    model.to(device).eval()
    dest = R / "results" / "ensemble"
    dest.mkdir(exist_ok=True)
    for year in range(2020, 2025):
        root = R / "states" / str(year)
        rows = list(csv.DictReader(open(root / "audit.csv")))
        assert len(rows) == 600 and all(r["valid"] == "True" for r in rows)
        for name, m in months.items():
            day = f"{year}{m:02d}14"
            if not (R / "forcing" / day / "verified").exists():
                print("Awaiting forcing", day)
                continue
            assert (R / "forcing" / day / "verified").read_text() == "2700", day
            source, index = locate(year, m)
            states = np.load(root / name / "initial.npy", mmap_mode="r")
            assert states.shape == (50, 5, 224, 224)
            ref = from_ds(cfg, index, source, tr, means)
            eof = load_season_eofs(Path("data/eof_perturbations"), get_season(m))
            for mode in modes:
                path = dest / f"{day}_{mode}.csv"
                if path.exists() and not check:
                    continue
                rng = np.random.default_rng(42)
                forecasts = []
                bad = 0
                for i, z in enumerate(states):
                    if mode == "joint":
                        assert ok(stats(native(z)[:, mask])) and ok(
                            stats((z + offset)[:, wet])
                        )
                        state = {
                            v: torch.tensor(z[j : j + 1])
                            for j, v in enumerate(OCEAN_VARS)
                        }
                    elif mode == "forcing_only":
                        state = ref
                    else:
                        state = apply_perturbation_to_ocean_state(
                            ref,
                            generate_ic_perturbation(
                                eof, rng, scale=1.0 if mode == "full" else 0.5
                            ),
                        )
                    initial = native(torch.cat([state[v] for v in OCEAN_VARS]).numpy())[
                        :, mask
                    ]
                    bad += int(
                        initial[0].min() < 15
                        or initial[0].max() > 35
                        or initial[1].min() < 0
                    )
                    if check:
                        if mode == "joint":
                            archived = np.load(
                                old / name / "ensemble_predictions.npy", mmap_mode="r"
                            )
                            row = score(archived, source, index, m, 1, "thetao", 0)
                            prev = next(
                                csv.DictReader(
                                    open(
                                        old
                                        / name
                                        / "verification/verification_metrics.csv"
                                    )
                                )
                            )
                            for key in ["crps", "rmse", "bias", "mae"]:
                                assert abs(row[key] - float(prev[key])) < 0.000051, (
                                    key,
                                    row[key],
                                    prev[key],
                                )
                            print("Original verification reproduced", row)
                            print("Input", forcing(day, name, 1).shape)
                        print(mode, initial.shape)
                        break
                    a = forcing(day, name, i + 1)
                    p = run_forecast(
                        cfg, model, state, a, index, tr, means, var, device
                    )
                    assert np.isfinite(p).all()
                    forecasts.append(p)
                if check:
                    continue
                if mode in ("joint", "forcing_only"):
                    assert bad == 0
                pred = np.stack(forecasts)
                del forecasts
                records = []
                for k in range(1, 10):
                    for vi, v in enumerate(OCEAN_VARS):
                        records.append(
                            dict(
                                start=day,
                                mode=mode,
                                lead=k,
                                variable=v,
                                initial_flagged=bad,
                                **score(pred, source, index, m, k, v, vi),
                            )
                        )
                with open(path.with_suffix(".tmp"), "w") as h:
                    w = csv.DictWriter(h, fieldnames=list(records[0]))
                    w.writeheader()
                    w.writerows(records)
                path.with_suffix(".tmp").replace(path)
                del pred
                print("Saved", path)
            if check:
                return


if __name__ == "__main__":
    main("--check" in sys.argv)
