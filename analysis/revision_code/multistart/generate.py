from screen import *
import sys

year = int(sys.argv[1])
root = R / "states" / str(year)
root.mkdir(parents=True, exist_ok=True)


def generate():
    print("bounds", lo, hi, speed)
    pairs = list(combinations(range(26), 2))
    rng = np.random.default_rng(42)
    with open(root / "audit.tmp", "w") as dest:
        w = csv.writer(dest)
        w.writerow(
            ["month", "member", "year_a", "year_b", "sign", "scale", "grid"]
            + [v + "_" + k for k in ["min", "max"] for v in OCEAN_VARS]
            + ["max_speed", "valid"]
        )
        for name, m in months.items():
            d = root / name
            d.mkdir(exist_ok=True)
            if (old / name / "inputs.npz").exists():
                with np.load(old / name / "inputs.npz") as a:
                    x, z = a["x"], a["z"]
            else:
                x = np.stack([raw(y, m) for y in range(1993, 2019)])
                z = np.stack([get(y, m) for y in range(1993, 2019)])
            source, index = locate(year, m)
            control = np.stack([source[v][index].values.squeeze() for v in OCEAN_VARS])
            ref = get(year, m)
            assert np.isfinite(
                np.stack(
                    [source[v][index : index + 10].values.squeeze() for v in OCEAN_VARS]
                )[:, :, mask]
            ).all()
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
            if year == 2020 and (old / name / "initial.npy").exists():
                assert np.array_equal(states, np.load(old / name / "initial.npy"))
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
    (root / "audit.tmp").replace(root / "audit.csv")


if __name__ == "__main__":
    generate()
