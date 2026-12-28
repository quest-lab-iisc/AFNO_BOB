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


def generate():
    print("bounds", lo, hi, speed)
    pairs = list(combinations(range(26), 2))
    rng = np.random.default_rng(42)
    with open(R / "audit.csv", "w") as dest:
        w = csv.writer(dest)
        w.writerow(
            ["month", "member", "year_a", "year_b", "sign", "scale", "grid"]
            + [v + "_" + k for k in ["min", "max"] for v in OCEAN_VARS]
            + ["max_speed", "valid"]
        )
        for name, m in months.items():
            d = R / name
            with np.load(d / "inputs.npz") as a:
                x, z, control, ref = [a[v] for v in ["x", "z", "control", "ref"]]
            limit = max(mismatch(v) for v in z)
            base = audit(control, ref)
            assert all(map(ok, base)), (name, base)
            records = []
            attempts = 0
            for idx in rng.permutation(len(pairs)):
                i, j = pairs[idx]
                attempts += 1
                du = (x[i] - x[j]) / np.sqrt(2.0)
                dz = (z[i] - z[j]) / np.float32(np.sqrt(2.0))
                for k in range(12):
                    scale = 0.8**k
                    cand = []
                    for sign in [1, -1]:
                        state = ref + np.float32(sign * scale) * dz
                        check = audit(control + sign * scale * du, state)
                        if not all(map(ok, check)) or mismatch(state) > limit:
                            break
                        cand.append((state, check, i, j, sign, scale))
                    if len(cand) == 2:
                        records.extend(cand)
                        break
                if len(records) == 50:
                    break
            assert len(records) == 50
            rng.shuffle(records)
            states = np.stack([r[0] for r in records])
            assert np.max(abs(states.mean(axis=0, dtype=float) - ref)) < 1e-6
            assert len({r.tobytes() for r in states}) == 50
            for n, (state, checks, i, j, sign, scale) in enumerate(records, 1):
                for grid, st in zip(["raw", "model", "reconstructed"], checks):
                    w.writerow(
                        [name, n, i + 1993, j + 1993, sign, scale, grid, *st, ok(st)]
                    )
            np.save(d / "initial.npy", states)
            print(
                name,
                "pairs tried",
                attempts,
                "mean scale",
                np.mean([r[-1] for r in records]),
                "min",
                min(r[-1] for r in records),
            )


if __name__ == "__main__":
    generate()
