from base import *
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
