from ensemble_ready import *

out = R / "results" / "ensemble"
out.mkdir(exist_ok=True)
device = torch.device("cuda:0")
model = AFNONet(cfg)
model.load_state_dict(
    torch.load(
        "results/models/AFNO_BoB_Surf_E14.pth", map_location="cpu", weights_only=True
    )
)
model.to(device).eval()
for year in range(2020, 2025):
    root = R / "states" / str(year)
    audit = list(csv.DictReader(open(root / "audit.csv")))
    assert len(audit) == 600 and all(x["valid"] == "True" for x in audit)
    for name, m in months.items():
        day = f"{year}{m:02d}14"
        dest = out / (day + "_ocean_only.csv")
        if dest.exists():
            continue
        source, index = locate(year, m)
        states = np.load(root / name / "initial.npy")
        assert states.shape == (50, 5, 224, 224)
        total = np.zeros((9, 6, 224, 224), dtype="float64")
        for n in range(1, 51):
            total += forcing(day, name, n)
        shared = (total / 50).astype("float32")
        preds = []
        for z in states:
            assert ok(stats(native(z)[:, mask])) and ok(stats((z + offset)[:, wet]))
            state = {v: torch.tensor(z[j : j + 1]) for j, v in enumerate(OCEAN_VARS)}
            preds.append(
                run_forecast(
                    cfg, model, state, shared.copy(), index, tr, means, var, device
                )
            )
        pred = np.stack(preds)
        del preds
        assert np.isfinite(pred).all()
        rows = [
            dict(
                start=day,
                mode="ocean_only",
                lead=k,
                variable=v,
                initial_flagged=0,
                **score(pred, source, index, m, k, v, vi),
            )
            for k in range(1, 10)
            for vi, v in enumerate(OCEAN_VARS)
        ]
        with open(dest.with_suffix(".tmp"), "w") as h:
            w = csv.DictWriter(h, fieldnames=rows[0])
            w.writeheader()
            w.writerows(rows)
        dest.with_suffix(".tmp").replace(dest)
        print(day, len(rows), flush=True)
