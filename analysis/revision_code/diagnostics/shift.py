from ensemble_ready import *
from data_pipeline.prepare_tigge_ensemble import ATM_VARS

assert (
    ATM_VARS == list(cfg.data.atm_variable) == ["ssr", "tp", "u10", "v10", "msl", "tcc"]
)
device = torch.device("cuda:0")
model = AFNONet(cfg)
model.load_state_dict(
    torch.load(
        "results/models/AFNO_BoB_Surf_E14.pth", map_location="cpu", weights_only=True
    )
)
model.to(device).eval()
out = Path(os.environ["W"]) / "shift"
out.mkdir(exist_ok=True)


@torch.inference_mode()
def predict(z, a):
    x = torch.tensor(z, device=device)
    y = []
    for k in range(8):
        atm = torch.tensor(np.concatenate((a[k + 1, :2], a[k, 2:])), device=device)
        x = model(torch.cat([atm, x])[None])[0]
        y.append(x.cpu().numpy())
    return np.stack(y)


for year in range(2020, 2025):
    for name, m in months.items():
        day = f"{year}{m:02d}14"
        path = out / (day + ".csv")
        if path.exists():
            continue
        source, index = locate(year, m)
        states = np.load(R / "states" / str(year) / name / "initial.npy")
        pred = np.stack(
            [predict(z, forcing(day, name, i + 1)) for i, z in enumerate(states)]
        )
        assert np.isfinite(pred).all()
        rows = [
            dict(
                start=day, lead=k, variable=v, **score(pred, source, index, m, k, v, vi)
            )
            for k in range(1, 9)
            for vi, v in enumerate(OCEAN_VARS)
        ]
        with open(path.with_suffix(".tmp"), "w") as f:
            w = csv.DictWriter(f, fieldnames=rows[0])
            w.writeheader()
            w.writerows(rows)
        path.with_suffix(".tmp").replace(path)
        print(day, len(rows))
