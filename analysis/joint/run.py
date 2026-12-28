from screen import *
import time

rows = list(csv.DictReader(open(R / "audit.csv")))
assert len(rows) == 600 and all(r["valid"] == "True" for r in rows)

device = torch.device("cpu")
model = AFNONet(cfg)
model.load_state_dict(
    torch.load(
        "results/models/AFNO_BoB_Surf_E14.pth", map_location=device, weights_only=False
    )
)
model.to(device).eval()
tic = time.time()
for name, m in months.items():
    d = R / name
    a = np.load(d / "initial.npy")
    assert a.shape == (50, 5, 224, 224)
    for z in a:
        assert (
            np.isfinite(z).all()
            and ok(stats(native(z)[:, mask]))
            and ok(stats((z + offset)[:, wet]))
        )
    label = f"14-{m:02d}-2020"
    index = date_to_day_index(label, cfg.evaluation.reference_date)
    assert str(dates[index]) == f"2020-{m:02d}-14"
    preds = []
    for n, z in enumerate(a, 1):
        state = {v: torch.from_numpy(z[i : i + 1]) for i, v in enumerate(OCEAN_VARS)}
        atm = load_tigge_member(Path("data/tigge_ensemble"), name, n, 13)
        assert np.isfinite(atm).all() and atm.shape == (9, 6, 224, 224)
        y = run_forecast(cfg, model, state, atm, index, tr, means, var, device)
        assert np.isfinite(y).all()
        preds.append(y)
        if n == 1 or n % 10 == 0:
            print(name, n, round(time.time() - tic, 1), "seconds")
    y = np.stack(preds)
    np.save(d / "ensemble_predictions.npy", y)
    np.save(d / "ensemble_mean.npy", y.mean(0))
    np.save(d / "ensemble_std.npy", y.std(0))
    meta = dict(
        input_date=label,
        model=cfg.name,
        n_members=50,
        seed=42,
        variables=OCEAN_VARS,
        lead_days=list(range(1, 10)),
        lead_times_h=list(range(24, 217, 24)),
        atm_forcing="TIGGE " + name,
        season=get_season(m),
        initialization="Symmetric joint historical differences; see audit.csv",
    )
    (d / "ensemble_metadata.json").write_text(json.dumps(meta, indent=2))
