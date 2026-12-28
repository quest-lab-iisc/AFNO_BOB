import numpy as np, pandas as pd, matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
from matplotlib.colors import TwoSlopeNorm

out = Path("figures")
out.mkdir(exist_ok=True)
mpl.rcParams.update(
    {
        "font.size": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "axes.titlecolor": "#123349",
        "axes.labelcolor": "#123349",
        "axes.edgecolor": "#8498a3",
        "pdf.fonttype": 42,
    }
)


def save(name):
    for ext in ["pdf", "png"]:
        plt.savefig(
            out / (name + "." + ext), dpi=300, bbox_inches="tight", pad_inches=0.08
        )
    plt.close()


g = np.load("coordinates.npz")
m = np.load("maps.npz")
f = ["SST", "SSS", "SSH", "U", "V"]


def skill():
    fig, ax = plt.subplots(2, 3, figsize=(10.4, 6.3), layout="constrained")
    x, y = g["lon"], g["lat"]
    for a, j, label in zip(ax.flat, [0, 1, 4, 2, 3], f):
        v = 100 * (1 - m["AFNO14"][8, j] / m["P"][8, j])
        assert np.isfinite(v).sum() == 40975
        a.set_facecolor("#d5dbde")
        im = a.pcolormesh(
            x, y, v, cmap="RdBu", vmin=-50, vmax=50, rasterized=True, shading="nearest"
        )
        a.set_aspect(1.03)
        a.set_title(label)
        a.set_xticks([80, 85, 90, 95], ["80°E", "85°E", "90°E", "95°E"])
        a.set_yticks([5, 10, 15, 20], ["5°N", "10°N", "15°N", "20°N"])
        a.tick_params(labelsize=9)
    a = ax[1, -1]
    a.axis("off")
    a.text(0.04, 0.85, "Day 9", size=15, weight="bold", color="#123349")
    a.text(0.04, 0.72, "Reduction in RMSE (%)", size=12)
    fig.colorbar(
        im,
        cax=a.inset_axes([0.04, 0.54, 0.87, 0.09]),
        orientation="horizontal",
        extend="both",
        ticks=[-50, -25, 0, 25, 50],
    )
    a.text(0.04, 0.28, "Blue favours AFNO RT", color="#145882")
    a.text(0.04, 0.16, "Red favours persistence", color="#a33222")
    save("day9")


def season():
    r = pd.read_csv("regional.csv")
    d = r[(r.model == "AFNO14") & (r.lead == "1-9")]
    fig, axes = plt.subplots(1, 3, figsize=(10.6, 3.45), layout="constrained")
    for a, reg, label in zip(
        axes,
        ["basin", "coast100", "offshore100"],
        ["Basin", "Within 100 km", "Beyond 100 km"],
    ):
        q = (
            d[d.region == reg]
            .pivot(index="period", columns="field", values="skill_pct")
            .loc[["all", "DJF", "MAM", "JJAS", "ON"], f]
        )
        im = a.imshow(q, cmap="RdBu", vmin=-45, vmax=45)
        for (i, j), v in np.ndenumerate(q.values):
            a.text(
                j,
                i,
                format(v if abs(v) >= 0.05 else 0, ".1f"),
                ha="center",
                va="center",
                color="white" if abs(v) > 25 else "#153141",
            )
        a.set_xticks(range(5), f)
        a.set_yticks(range(5), ["All", "DJF", "MAM", "JJAS", "ON"])
        a.set_title(label)
        a.tick_params(length=0)
    fig.colorbar(im, ax=axes, label="RMSE reduction (%)", shrink=0.84)
    save("season")


def ssh():
    d = pd.read_csv("ssh.csv")
    labels = ["AFNO", "FNO", "TFNO", "U-NO"]
    codes = ["AFNO13", "AFNO14", "FNO03", "FNO04", "TFNO03", "TFNO04", "UNO03", "UNO04"]
    fig, axes = plt.subplots(
        1, 3, figsize=(10.8, 3.8), sharey=True, layout="constrained"
    )
    for a, k in zip(axes, [1, 5, 9]):
        t = d[d.lead == k].set_index("model").loc[codes]
        x = np.array([0, 0.82, 2, 2.82, 4, 4.82, 6, 6.82])
        b = np.zeros(8)
        for c, label, color in zip(
            ["bias2_cm2", "amplitude_cm2", "pattern_cm2"],
            ["Mean bias squared", "Amplitude mismatch", "Pattern mismatch"],
            ["#17466b", "#df8a3c", "#51ae9e"],
        ):
            a.bar(x, t[c], bottom=b, width=0.74, label=label, color=color)
            b += t[c].values
        a.set_xticks(x, ["1T", "RT"] * 4, fontsize=8)
        for i, l in enumerate(labels):
            a.text(
                i * 2 + 0.41,
                -0.14,
                l,
                transform=a.get_xaxis_transform(),
                ha="center",
                fontsize=9,
            )
        a.set_title("Day " + str(k))
        a.set_axisbelow(True)
        a.grid(axis="y", alpha=0.25)
    axes[0].set_ylabel("Mean squared error (cm²)")
    fig.legend(
        *axes[0].get_legend_handles_labels(),
        loc="outside lower center",
        frameon=False,
        ncol=3,
    )
    save("ssh")


if __name__ == "__main__":
    skill()
    season()
    if len(pd.read_csv("ssh.csv")) == 72:
        ssh()
models = [
    "AFNO13",
    "AFNO14",
    "FNO03",
    "FNO04",
    "TFNO03",
    "TFNO04",
    "UNO03",
    "UNO04",
    "ConvLSTM",
    "P",
]


def style(code):
    if code == "ConvLSTM":
        return dict(
            label="ConvLSTM",
            color="#161924",
            ls="-.",
            lw=1.6,
            marker="o",
            ms=4,
            mfc="white",
        )
    if code == "P":
        return dict(label="Persistence", color="#777777", ls=(0, (4, 2)), lw=1.35)
    a = code[:-2]
    rt = code.endswith("4")
    return dict(
        label=a.replace("UNO", "U-NO") + (" RT" if rt else " 1T"),
        color=dict(AFNO="#0067ae", FNO="#cf4f00", TFNO="#008464", UNO="#99478b")[a],
        lw=1.6 if a == "AFNO" else 1.16,
        ls="--" if rt else "-",
        marker="^" if rt else None,
        ms=3.8,
    )


def legend(fig, a):
    fig.legend(
        *a.get_legend_handles_labels(),
        loc="outside lower center",
        ncol=5,
        frameon=False,
        columnspacing=1.1,
        fontsize=10,
    )


units = ["°C", "psu", "m", "m/s", "m/s"]


def curves():
    d = pd.read_csv("curves.csv").query("period=='all'")
    fig, ax = plt.subplots(
        5, 2, figsize=(8.25, 10.2), sharex=True, layout="constrained"
    )
    for i, (field, unit) in enumerate(zip(f, units)):
        for j, metric in enumerate(["rmse", "r"]):
            a = ax[i, j]
            for code in models:
                t = d[(d.field == field) & (d.model == code)].sort_values("lead")
                assert len(t) == 9
                a.plot(t.lead, t[metric], **style(code))
            a.grid(alpha=0.22)
            a.set_xticks(range(1, 10))
            a.set_ylabel(field + (" (" + unit + ")" if j == 0 else "  r"))
            if i == 0:
                a.set_title(["Root mean square error", "Spatial correlation"][j])
            if i == 4:
                a.set_xlabel("Forecast lead (days)")
    legend(fig, ax[0, 0])
    save("Fig3")


def cdf():
    from matplotlib.ticker import MaxNLocator

    keys = ["thetao", "so", "zos", "uo", "vo"]
    leads = [1, 3, 5, 7, 9]
    scores = {}
    for c in models[:8]:
        z = np.load(
            Path("../../uncertainty/inputs/results")
            / (c[:-2] + "_BoB_Surf_E" + c[-2:])
            / "rmse_histograms.npz"
        )
        scores[c] = np.array([[z[f"rmse_{v}_{k}"] for v in keys] for k in leads])
    scores["ConvLSTM"] = np.load("convlstm/per_start.npz")["rmse"][
        :, ::2, [0, 1, 4, 2, 3]
    ].transpose(1, 2, 0)
    scores["P"] = np.load("paired_input.npz")["P"][:, ::2, [0, 1, 4, 2, 3]].transpose(
        1, 2, 0
    )
    fig, axes = plt.subplots(5, 5, sharey=True, figsize=(9.55, 10.2))
    fig.subplots_adjust(
        left=0.085, right=0.99, bottom=0.122, top=0.955, hspace=0.32, wspace=0.17
    )
    y = 100 * np.arange(1, 2061) / 2060
    for i, k in enumerate(leads):
        for j, v in enumerate(f):
            a = axes[i, j]
            series = np.stack([scores[c][i, j] for c in models])
            assert series.shape == (10, 2060) and np.isfinite(series).all()
            scale = 100 if j == 2 else 1
            for n, c in enumerate(models):
                st = style(c)
                st["lw"] *= 0.85
                a.step(
                    np.sort(series[n]) * scale,
                    y,
                    where="post",
                    **st,
                    markevery=(70, 480),
                    clip_on=True,
                )
            lo, hi = np.quantile(series, [0.005, 0.995]) * scale
            a.set_xlim(max(0, lo - 0.04 * (hi - lo)), hi + 0.04 * (hi - lo))
            a.set_ylim(-1, 101)
            a.set_yticks([0, 25, 50, 75, 100])
            a.xaxis.set_major_locator(MaxNLocator(nbins=3, prune="both", min_n_ticks=2))
            a.grid(alpha=0.21)
            a.tick_params(labelsize=9, length=2, pad=2)
            if not i:
                a.set_title(
                    v + " (" + ("cm" if j == 2 else units[j]) + ")", fontsize=11
                )
            if not j:
                a.set_ylabel("Day " + str(k), weight="bold", fontsize=11)
            if not j:
                print(
                    k,
                    "median winner",
                    *[
                        models[np.argmin([np.median(scores[c][i, h]) for c in models])]
                        for h in range(5)
                    ],
                )
    fig.text(0.54, 0.073, "Spatial RMSE", ha="center", fontsize=11)
    fig.text(
        0.01,
        0.54,
        "Cumulative share of starts (%)",
        rotation=90,
        va="center",
        fontsize=11,
    )
    legend(fig, axes[0, 0])
    save("Fig5")


if __name__ == "__main__":
    curves()
    cdf()
