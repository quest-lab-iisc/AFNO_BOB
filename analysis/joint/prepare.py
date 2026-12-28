from base import *
from itertools import combinations
import csv


def raw(y, m):
    i = np.searchsorted(dates, np.datetime64(f"{y}-{m:02d}-14"))
    return np.stack([ds[v][i].values.squeeze() for v in OCEAN_VARS])


def resize(a):
    return torch.nn.functional.interpolate(
        torch.tensor(a[None], dtype=torch.float32),
        size=(224, 224),
        mode="bilinear",
        align_corners=False,
    )[0].numpy()


def pair_inputs(m):
    years = list(range(1993, 2019))
    x = np.stack([raw(y, m) for y in years])
    z = np.stack([get(y, m) for y in years])
    control = raw(2020, m)
    ref = get(2020, m)
    return x, z, control, ref


if __name__ == "__main__":
    for name, m in months.items():
        d = R / name
        d.mkdir(exist_ok=True)
        x, z, control, ref = pair_inputs(m)
        np.savez(d / "inputs.npz", x=x, z=z, control=control, ref=ref)
        print(name, control[:, mask].min(1), control[:, mask].max(1))
