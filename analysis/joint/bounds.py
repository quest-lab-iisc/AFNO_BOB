from base import *

lo = np.full(5, np.inf)
hi = -lo
speed = 0
for i in range(0, 9496, 96):
    j = min(i + 96, int(np.searchsorted(dates, np.datetime64("2019-01-01"))))
    if j <= i:
        break
    x = np.array(
        [ds[v][i:j].values.reshape(j - i, 229, 265)[:, mask] for v in OCEAN_VARS]
    )
    assert np.isfinite(x).all()
    lo = np.minimum(lo, x.min((1, 2)))
    hi = np.maximum(hi, x.max((1, 2)))
    speed = max(speed, np.sqrt((x[2] ** 2 + x[3] ** 2).max()))
    if i % 960 == 0:
        print(i, lo, hi, speed)
print(j, dates[j - 1], lo, hi, speed)
assert str(dates[j - 1]) == "2018-12-31"
np.savez(R / "bounds.npz", lo=lo, hi=hi, speed=speed)
