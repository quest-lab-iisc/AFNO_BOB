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


def native(x):
    return np.stack(
        [denormalize(interp_to_glorys(z), v, means) for v, z in zip(OCEAN_VARS, x)]
    )


mask = np.isfinite(means["thetao"].squeeze())
from inference.run_metrics import load_initial_ocean_state as from_ds

extra = xr.open_dataset(os.environ["EXTRA_OCEAN"])
for coord in ("latitude", "longitude"):
    assert np.allclose(extra[coord], ds[coord])


def locate(y, m):
    source = ds if y <= 2020 else extra
    day = np.datetime64(f"{y}-{m:02d}-14")
    i = int(np.where(source.time.values.astype("datetime64[D]") == day)[0][0])
    assert np.array_equal(
        source.time.values[i : i + 10].astype("datetime64[D]"), day + np.arange(10)
    )
    return source, i


def get(y, m):
    source, i = locate(y, m)
    a = from_ds(cfg, i, source, tr, means)
    return torch.cat([a[v] for v in OCEAN_VARS]).numpy()


old = Path("results/AFNO_BoB_Surf_E14/joint")
