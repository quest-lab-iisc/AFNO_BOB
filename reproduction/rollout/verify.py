from inference.run_metrics import *
import torch.nn.functional as F
import csv, hashlib

out = Path(__file__).resolve().parent
c = ConfigPipeline(
    [
        YamlConfig(
            "config.yaml", config_name="default", config_folder="reproduction/rollout"
        ),
        YamlConfig(config_folder="reproduction/rollout"),
    ]
).read_conf()
dev = torch.device("cuda:0")
vs = list(c.data.variable)
assert vs == list(c.data.out_variable) == ["thetao", "so", "uo", "vo", "zos"]
dates = np.arange("2019-01-01", "2020-01-01", dtype="datetime64[D]")
idx = (dates[0] - np.datetime64("1993-01-01")).astype(int)


def read(f, fields):
    d = xr.open_dataset(Path(c.data.data_dir) / f)[list(fields)].isel(
        time=slice(idx, idx + 365)
    )
    print(f, d.time.values[[0, -1]])
    assert np.array_equal(d.time.values.astype("datetime64[D]"), dates)
    return d.load()


o = read("ocean.nc", vs)
a = read("atm.nc", c.data.atm_variable)
mean, std = load_normalization_stats(c)
tf = PreprocessTransform(c)
n = 356
print("Preparing inputs", dates[0], dates[n - 1], dates[-1])


def init(i):
    state = load_initial_ocean_state(c, i, o, tf, mean)
    x = torch.cat([state[v] for v in vs], 0)
    x[:, -c.data.north_mask_rows :, :] = 0
    return x


X = torch.stack([init(i) for i in range(n)]).to(dev)
A = torch.stack(
    [load_atmospheric_forcing(c, i, a, tf, mean, std) for i in range(365)]
).to(dev)
Y = torch.stack(
    [
        torch.as_tensor(o[v].values.squeeze(), device=dev, dtype=torch.float32)
        for v in vs
    ],
    1,
)
M = torch.stack(
    [
        torch.as_tensor(mean[v].squeeze(), dtype=torch.float32)
        if v in ("thetao", "so")
        else torch.zeros(Y.shape[-2:])
        for v in vs
    ]
).to(dev)
assert X.isfinite().all() and A.isfinite().all() and A.abs().max() < 10000
valid = Y.isfinite() & M.isfinite()
if c.data.north_mask_rows:
    valid[:, :, -c.data.north_mask_rows :] = False
print("Inputs", X.shape, A.shape, Y.shape, "mask rows", c.data.north_mask_rows)
with (
    (out / "summary.csv").open("w") as summ,
    (out / "daily.csv").open("w") as daily,
    torch.inference_mode(),
):
    w = csv.writer(summ)
    z = csv.writer(daily)
    w.writerow(["R", "best_epoch_zero_based", "best_1step_loss", "lead_group", *vs])
    z.writerow(["R", "start", "target", "lead", *vs])
    for r in range(1, 6):
        c.name = f"AFNO_Ablation_rs{r}"
        path = Path("results/models") / (c.name + ".pth")
        rows = list(
            csv.DictReader(
                open("results/experiments/logs/" + c.name + "_train_val_losses.csv")
            )
        )
        best = min(rows, key=lambda r: float(r["Validation Loss"]))
        print(
            c.name,
            len(rows),
            best,
            "sha256",
            hashlib.sha256(path.read_bytes()).hexdigest(),
        )
        model = load_model(c, str(path), dev)
        e = torch.empty((n, 9, 5), device=dev)
        for i in range(0, n, 16):
            j = min(i + 16, n)
            x = X[i:j]
            for k in range(1, 10):
                x = model(torch.cat([A[i + k : j + k], x], 1))
                pred = (
                    F.interpolate(x, Y.shape[-2:], mode="bilinear", align_corners=False)
                    + M
                )
                mask = valid[i + k : j + k]
                err = (pred - Y[i + k : j + k]).masked_fill(~mask, 0)
                e[i:j, k - 1] = (err.square().sum((-2, -1)) / mask.sum((-2, -1))).sqrt()
        scores = e.cpu().numpy().astype(float)
        assert np.isfinite(scores).all()
        for i in range(n):
            for k in range(1, 10):
                z.writerow([r, dates[i], dates[i + k], k, *scores[i, k - 1]])
        for g, leads in [(str(k), [k]) for k in range(1, 10)] + [
            ("3_5_7_9", [3, 5, 7, 9]),
            ("1_to_9", list(range(1, 10))),
        ]:
            avg = scores[:, np.array(leads) - 1, :].mean((0, 1))
            w.writerow([r, best["Epoch"], best["Validation Loss"], g, *avg])
            if "_" in g:
                print(r, g, avg)
        summ.flush()
        daily.flush()
