from inference.run_ensemble_inference_ic import *
from inference.run_ensemble_verification import interp_to_glorys, denormalize
import xarray as xr, os

R = Path(os.environ["R"])
cfg = ConfigPipeline(
    [
        YamlConfig(
            "afno_bob_surf_e14.yaml", config_name="default", config_folder="config"
        ),
        YamlConfig(config_folder="config"),
    ]
).read_conf()
tr = PreprocessTransform(cfg)
means, var = load_normalization_stats(cfg)
ds = xr.open_dataset(Path(cfg.data.data_dir) / "ocean.nc")
dates = ds.time.values.astype("datetime64[D]")
months = {"Jan": 1, "Apr": 4, "Jun": 6, "Oct": 10}


def get(y, m):
    d = f"{y}-{m:02d}-14"
    i = int(np.where(dates == np.datetime64(d))[0][0])
    a = load_initial_ocean_state(cfg, i, tr, means)
    return torch.cat([a[v] for v in OCEAN_VARS]).numpy()


def native(x):
    return np.stack(
        [denormalize(interp_to_glorys(z), v, means) for v, z in zip(OCEAN_VARS, x)]
    )


mask = np.isfinite(means["thetao"].squeeze())
if __name__ == "__main__":
    print(ds.thetao.shape, dates[:2], mask.sum())
    for k, m in months.items():
        x = get(2020, m)
        a = native(x)[:, mask]
        print(k, x.shape, a.min(1), a.max(1), np.hypot(a[2], a[3]).max())
