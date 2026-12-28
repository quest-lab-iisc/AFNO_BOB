from screen import *
from scipy.ndimage import binary_erosion

lat = np.deg2rad(ds.latitude.values.astype(float))
lon = np.deg2rad(ds.longitude.values.astype(float))
f = 2 * 7.292115e-5 * np.sin(lat[:, None])
use = binary_erosion(mask, iterations=3) & (lat[:, None] > np.deg2rad(5))
print("offshore cells", use.sum())


def mismatch(z):
    a = native(z)
    dy, dx = np.gradient(a[4], lat, lon)
    ug = -9.81 * dy / (6371000 * f)
    vg = 9.81 * dx / (6371000 * np.cos(lat[:, None]) * f)
    return np.sqrt(np.mean(((a[2] - ug) ** 2 + (a[3] - vg) ** 2)[use]))


with open(R / "balance.csv", "w") as dest:
    w = csv.writer(dest)
    w.writerow(["month", "source", "year_or_member", "rms_ageostrophic_m_s"])
    for name, m in months.items():
        d = R / name
        with np.load(d / "inputs.npz") as a:
            z = a["z"]
            ref = a["ref"]
        hist = np.array([mismatch(v) for v in z])
        ctrl = mismatch(ref)
        new = np.array([mismatch(v) for v in np.load(d / "initial.npy")])
        for tag, start, values in [
            ("historical", 1993, hist),
            ("control", 2020, [ctrl]),
            ("joint", 1, new),
        ]:
            for n, value in enumerate(values, start):
                w.writerow([name, tag, n, value])
        print(
            name,
            "historical",
            hist.min(),
            hist.max(),
            "control",
            ctrl,
            "new",
            new.min(),
            new.max(),
            "above historical max",
            sum(new > hist.max()),
        )
