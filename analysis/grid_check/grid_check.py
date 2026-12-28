"""Run from BoB_Surf with PYTHONPATH=src:. in BoB_Surf_2. No training or checkpoint writes."""

from pathlib import Path
from datetime import date, timedelta
import torch, numpy as np, torch.nn.functional as F, netCDF4 as nc, csv
from inference.run_metrics import (
    AFNONet,
    ConfigPipeline,
    YamlConfig,
    load_normalization_stats,
)

root = Path(__file__).parent
dev = "cuda:0"
base = Path("data")
oc = nc.Dataset(base / "ocean.nc")
at = nc.Dataset(base / "atm.nc")


def field(ds, v, i):
    return torch.as_tensor(
        np.ma.filled(ds[v][i], np.nan).squeeze(), dtype=torch.float32
    )


def scale(x, n):
    return F.interpolate(x[None], size=n, mode="bilinear", align_corners=False)[0]


def stats(pred, truth, valid):
    assert torch.isfinite(pred[valid]).all()
    a, b = (pred[valid].double(), truth[valid].double())
    return [
        ((a - b) ** 2).mean().sqrt().item(),
        torch.corrcoef(torch.stack([a, b]))[0, 1].item(),
    ]


sizes = [224, 128, 256, 512, 1024]
with torch.inference_mode(), open(root / "grid_daily.csv", "w") as out:
    w = csv.writer(out)
    w.writerow(["model", "start", "size", "field", "n_ocean", "rmse", "r"])
    for run in ["e13"]:
        c = ConfigPipeline(
            [
                YamlConfig(
                    "afno_bob_surf_" + run + ".yaml",
                    config_name="default",
                    config_folder="config",
                ),
                YamlConfig(config_folder="config"),
            ]
        ).read_conf()
        m, v = load_normalization_stats(c)
        state = torch.load(
            "results/models/" + c.name + ".pth", weights_only=True, map_location="cpu"
        )
        models = {}
        for n in sizes:
            c.data.img_size = [n, n]
            model = AFNONet(c)
            emb = state["pos_embed"]
            if n != 224:
                emb = F.interpolate(
                    emb.transpose(1, 2),
                    size=(n // 8) ** 2,
                    mode="linear",
                    align_corners=False,
                ).transpose(1, 2)
            model.load_state_dict(dict(state, pos_embed=emb))
            models[n] = model.eval().to(dev)
        for k in range(357):
            day = date(2020, 1, 1) + timedelta(days=k)
            i = (day - date(1993, 1, 1)).days
            for ds in (oc, at):
                t = ds["time"]
                assert nc.num2date(t[i], t.units).strftime("%Y-%m-%d") == str(day)
            atm = []
            for key in c.data.atm_variable:
                x = field(at, key, i + 1)
                if key in ["ssr", "msl", "tp"]:
                    x = (x - torch.as_tensor(m[key].squeeze())) / torch.as_tensor(
                        v[key + "_std"].squeeze()
                    )
                atm.append(x.float())
            atm = torch.stack(atm).to(dev)
            old = []
            truth = []
            means = []
            for key in c.data.variable:
                mean = (
                    torch.as_tensor(m[key].squeeze()).float()
                    if key in ["thetao", "so"]
                    else torch.zeros(229, 265)
                )
                x = field(oc, key, i) - mean
                old.append(torch.nan_to_num(x, nan=x.nanmean().item()))
                means.append(mean)
                truth.append(field(oc, key, i + 1))
            old = torch.stack(old).to(dev)
            truth = torch.stack(truth)
            means = torch.stack(means)
            valid = torch.isfinite(truth) & torch.isfinite(means)
            for n in sizes:
                ocean = scale(old, (n, n))
                inputs = torch.cat([scale(atm, (n, n)), ocean])
                assert torch.isfinite(inputs).all() and inputs.abs().max() < 10000.0, (
                    day,
                    n,
                )
                pred = scale(models[n](inputs[None])[0].cpu(), (229, 265)) + means
                for j, key in enumerate(c.data.variable):
                    w.writerow(
                        [
                            run,
                            day,
                            n,
                            key,
                            int(valid[j].sum()),
                            *stats(pred[j], truth[j], valid[j]),
                        ]
                    )
            if k % 50 == 0:
                out.flush()
                print(run, day, flush=True)
        del models, model
print("Complete")
