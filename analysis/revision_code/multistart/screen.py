from prepare import *
from geostrophy import mismatch

bounds = np.load(R / "bounds.npz")
lo = bounds["lo"].copy()
hi = bounds["hi"].copy()
speed = bounds["speed"].item()
lo[:2] = [15.0, 0.0]
hi[0] = 35.0
frac = resize(mask[None])[0]
wet = frac > 0
offset = np.zeros((5, 224, 224))
for j, v in enumerate(OCEAN_VARS[:2]):
    offset[j, wet] = resize(np.nan_to_num(means[v].squeeze())[None])[0, wet] / frac[wet]


def stats(x):
    assert np.isfinite(x).all()
    return np.r_[x.min(1), x.max(1), np.sqrt((x[2] ** 2 + x[3] ** 2).max())]


def ok(a):
    return bool((a[:5] >= lo).all() and (a[5:10] <= hi).all() and a[-1] <= speed)


def audit(u, z):
    assert np.isfinite(z).all()
    return np.stack(
        [stats(u[:, mask]), stats((z + offset)[:, wet]), stats(native(z)[:, mask])]
    )
