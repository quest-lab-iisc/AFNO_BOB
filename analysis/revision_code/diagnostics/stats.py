from pathlib import Path
import pandas as pd, numpy as np, os, sys

W = Path(__file__).resolve().parent
dates = pd.DatetimeIndex(
    np.r_[
        np.arange("2020-01-01", "2020-12-23", dtype="datetime64[D]"),
        np.arange("2021-01-01", "2025-08-31", dtype="datetime64[D]"),
    ]
)
assert len(dates) == 2060
seasons = np.array("DJF DJF MAM MAM MAM JJAS JJAS JJAS JJAS ON ON DJF".split())[
    dates.month - 1
]
fields = ["SST", "SSS", "U", "V", "SSH"]
regions = [
    "basin",
    "coast50",
    "offshore50",
    "coast100",
    "offshore100",
    "coast150",
    "offshore150",
]
metrics = ["rmse", "mae", "bias", "r", "sd_f", "sd_y", "n"]


def load(code, key="a"):
    return np.concatenate([np.load(W / f"{code}_{yr}.npz")[key] for yr in [2020, 2021]])


def save(df, name):
    tmp = W / (name + ".tmp")
    df.to_csv(tmp, index=False)
    tmp.replace(W / (name + ".csv"))


def block(x, block=30):
    rng = np.random.default_rng(42)
    boot = np.zeros((10000, x.shape[1]))
    for a in [x[:357], x[357:]]:
        n = len(a)
        q, r = divmod(n, block)
        cs = np.vstack(
            [np.zeros((1, x.shape[1])), np.cumsum(np.vstack([a, a[:block]]), 0)]
        )
        sums = cs[block : block + n] - cs[:n]
        for i in range(0, len(boot), 250):
            ix = rng.integers(n, size=(250, q + 1))
            boot[i : i + 250] += (
                sums[ix[:, :q]].sum(1) + cs[ix[:, q] + r] - cs[ix[:, q]]
            )
    return np.quantile(boot / len(x), [0.025, 0.975], axis=0)


def intervals(a, b, name):
    x = a - b
    assert x.shape == (2060, 9, 5)
    out = []
    z = np.concatenate([x, x.mean(axis=1, keepdims=True)], 1).reshape(len(x), -1)
    for size in (14, 30, 60):
        lo, hi = block(z, size)
        for j, v in enumerate(z.mean(0)):
            out.append(
                [
                    name,
                    size,
                    fields[j % 5],
                    j // 5 + 1 if j < 45 else "1-9",
                    v,
                    lo[j],
                    hi[j],
                ]
            )
    save(
        pd.DataFrame(
            out,
            columns=["comparison", "block", "field", "lead", "delta_rmse", "lo", "hi"],
        ),
        name,
    )


def pooled(a):
    return np.concatenate([a, a.mean(axis=1, keepdims=True)], 1)


def regional(models):
    vals = []
    summary = []
    for model, a in models.items():
        assert np.allclose(a[:, :, :, :, 6], models["P"][:, :, :, :, 6])
        for period, l in [
            ("all", np.ones(len(a), bool)),
            ("2021-25", dates.year > 2020),
        ] + [(s, seasons == s) for s in ["DJF", "MAM", "JJAS", "ON"]]:
            x = pooled(a[l].mean(0)[None])[0]
            for k in range(10):
                for j, v in enumerate(fields):
                    for h, region in enumerate(regions):
                        vals.append(
                            [
                                model,
                                period,
                                l.sum(),
                                region,
                                k + 1 if k < 9 else "1-9",
                                v,
                                *x[k, j, h],
                            ]
                        )
    df = pd.DataFrame(
        vals, columns=["model", "period", "starts", "region", "lead", "field", *metrics]
    )
    ix = ["period", "region", "lead", "field"]
    for ref, col in [("P", "persistence"), ("AFNO14", "unmodified")]:
        df = df.merge(
            df[df.model == ref][ix + ["rmse"]].rename(columns={"rmse": col}),
            on=ix,
            validate="many_to_one",
        )
    df["skill_pct"] = 100 * (1 - df.rmse / df.persistence)
    df["delta_vs_L0"] = df.rmse - df.unmodified
    save(df, "regional")
    print(
        df[(df.period == "all") & (df.lead == "1-9") & (df.region == "basin")][
            ["model", "field", "rmse", "r", "skill_pct"]
        ].round(5)
    )


def maps(models):
    output = {}
    for code in models:
        sums = load(code, "sums").reshape(2, 9, 5, 229, 265).sum(0)
        counts = load(code, "counts").reshape(2, 9, 5, 229, 265).sum(0)
        if code == "P":
            base = counts
        assert np.array_equal(base, counts)
        output[code] = np.sqrt(
            np.divide(sums, counts, out=np.full_like(sums, np.nan), where=counts > 0)
        ).astype("float32")
    np.savez_compressed(W / "maps.npz", **output)


def ssh(codes):
    rows = []
    for code in codes:
        a = load(code)[:, :, -1, 0, :]
        rm, ma, bi, r, s, t, n = a.transpose(2, 0, 1)
        terms = np.stack([bi**2, (s - t) ** 2, 2 * s * t * (1 - r)], -1)
        np.testing.assert_allclose(terms.sum(-1), rm**2, atol=1e-10)
        for k in range(9):
            comp = terms[:, k].mean(0) * 1e4
            rows.append(
                [
                    code,
                    k + 1,
                    rm[:, k].mean() * 100,
                    bi[:, k].mean() * 100,
                    (s[:, k] / t[:, k]).mean(),
                    r[:, k].mean(),
                    np.sqrt(terms[:, k, 1:].sum(1)).mean() * 100,
                    *comp,
                    comp.sum(),
                    *(100 * comp / comp.sum()),
                ]
            )
    save(
        pd.DataFrame(
            rows,
            columns="model lead mean_rmse_cm bias_cm amplitude_ratio correlation mean_centered_rmse_cm bias2_cm2 amplitude_cm2 pattern_cm2 mse_cm2 bias_pct amplitude_pct pattern_pct".split(),
        ),
        "ssh",
    )


if __name__ == "__main__":
    p = load("P")
    a = load("AFNO14")
    models = {"P": p, "AFNO14": a}
    for m in ["L1", "L2"]:
        if (W / (m + "_2021.npz")).exists():
            models[m] = load(m)
    regional(models)
    np.savez_compressed(
        W / "paired_input.npz",
        dates=dates.values,
        **{m: z[:, :, :, 0, 0] for m, z in models.items()},
    )
    intervals(a[:, :, :, 0, 0], p[:, :, :, 0, 0], "AFNO_minus_persistence")
    if "maps" in sys.argv:
        maps(models)
    codes = [
        m
        for m in "AFNO13 AFNO14 FNO03 FNO04 TFNO03 TFNO04 UNO03 UNO04".split()
        if (W / (m + "_2021.npz")).exists()
    ]
    ssh(codes)
    print("SSH", codes)
