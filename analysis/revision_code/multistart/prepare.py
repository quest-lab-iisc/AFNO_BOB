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
