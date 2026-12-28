from base import *
from scipy.spatial import cKDTree
from inference.run_metrics import load_atmospheric_forcing

W = Path(os.environ["W"])
C = W / "cache"
C.mkdir(exist_ok=True)


def save(f, x):
    with open(f.with_suffix(".tmp"), "wb") as h:
        np.save(h, x)
    f.with_suffix(".tmp").replace(f)


lon, lat = np.meshgrid(
    np.radians(ds.longitude.values.astype(float)),
    np.radians(ds.latitude.values.astype(float)),
)
xyz = np.stack(
    [np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)], axis=-1
)
d = 12742 * np.arcsin(cKDTree(xyz[~mask]).query(xyz)[0] / 2)
np.savez(
    W / "coordinates.npz",
    dist=d,
    lat=ds.latitude.values,
    lon=ds.longitude.values,
    mask=mask,
)
print("coast counts", [((d <= x) & mask).sum() for x in (50, 100, 150)])
for yr, src, atmfile, n in [
    (2020, ds, Path(cfg.data.data_dir) / "atm.nc", 357),
    (2021, extra, Path(os.environ["EXTRA_OCEAN"]).with_name("atm_2021_2025.nc"), 1703),
]:
    atm = xr.open_dataset(atmfile)
    t = np.datetime64(str(yr) + "-01-01") + np.arange(n + 9)

    def sl(a):
        dates = a.time.values.astype("datetime64[D]")
        i = int(np.where(dates == t[0])[0][0])
        assert np.array_equal(dates[i : i + n + 9], t)
        return slice(i, i + n + 9)

    so = sl(src)
    sa = sl(atm)
    for v in OCEAN_VARS + list(cfg.data.atm_variable):
        file = C / f"{yr}_{v}.npy"
        if file.exists():
            continue
        ocean = v in OCEAN_VARS
        a = (src if ocean else atm)[v].isel(time=so if ocean else sa).values.squeeze()
        assert a.shape[0] == n + 9
        print(file.name, a.shape, a.dtype, np.isfinite(a[0]).sum())
        save(file, a)
    for kind, names, num in [("O", OCEAN_VARS, n), ("A", cfg.data.atm_variable, n + 9)]:
        f = C / f"{yr}_{kind}.npy"
        if f.exists():
            continue
        q = np.lib.format.open_memmap(
            f.with_suffix(".tmp"),
            mode="w+",
            dtype=np.float32,
            shape=(num, len(names), 224, 224),
        )
        for j, v in enumerate(names):
            x = np.load(C / f"{yr}_{v}.npy", mmap_mode="r")
            for i in range(0, num, 40):
                a = x[i : min(i + 40, num)]
                if v != "zos":
                    a = a[:, None]
                if kind == "A":
                    z = tr(
                        a,
                        means[v],
                        variable=v,
                        type="atm",
                        variance=var.get(v + "_std"),
                    )
                else:
                    z = torch.cat(
                        [tr(a[h : h + 1], means[v], variable=v) for h in range(len(a))]
                    )
                assert torch.isfinite(z).all()
                q[i : i + len(a), j] = z[:, 0].numpy()
        for i in [0, n - 1]:
            if kind == "O":
                b = from_ds(cfg, so.start + i, src, tr, means)
                sample = torch.cat([b[v] for v in names])
            else:
                sample = load_atmospheric_forcing(
                    cfg, sa.start + i, atm, tr, means, var
                )
            np.testing.assert_allclose(q[i], sample.numpy(), atol=1e-6)
        q.flush()
        del q
        f.with_suffix(".tmp").replace(f)
        print("verified", f)
print("Ready")
