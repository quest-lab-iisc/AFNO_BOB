"""Run from any directory using Python, pandas, NumPy, matplotlib and Pillow."""

import pandas as pd, numpy as np
from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

r = Path(__file__).resolve().parent
a = pd.read_csv(r / "results/by_start.csv")
assert len(a) == 4500 and not a.duplicated(["start", "mode", "lead", "variable"]).any()
assert (
    a.start.nunique() == 20
    and a.groupby(["lead", "mode", "variable"]).size().eq(20).all()
)
assert (
    np.isfinite(a[["crps", "rmse", "width90", "spread_skill", "coverage90"]])
    .all()
    .all()
)
a = a[a.variable.isin(["thetao", "so"])]
b = pd.read_csv(r / "reference.csv")
assert len(b) == 360
x = a.merge(b, on=["start", "lead", "variable"], validate="many_to_one")
assert len(x) == 1800 and np.allclose(x.clim_crps, x.crps_y)
d = pd.read_csv(r / "initial_counts.csv")
audit = pd.concat([pd.read_csv(f) for f in r.glob("states/*/audit.csv")])
assert len(audit) == 3000 and audit.valid.all()
print("Pairs reduced", sum(audit.scale < 1) // 6)
assert not a[a["mode"].isin(["joint", "forcing_only"])].initial_flagged.any()
modes = ["forcing_only", "full", "half", "joint", "ocean_only"]
labels = ["Forcing only", "Full EOF", "Half EOF", "Screened joint", "Ocean only"]
colors = ["#535967", "#B34814", "#0072AD", "#008064", "#9241a1"]
fig, ax = plt.subplots(2, 2, figsize=(7.35, 5.65))
fig.subplots_adjust(
    top=0.835, bottom=0.105, left=0.101, right=0.979, hspace=0.38, wspace=0.31
)
out = [[], [], []]
for j, v in enumerate(["thetao", "so"]):
    s = a[a.variable == v]
    field = ["SST", "SSS"][j]
    clim = b[b.variable == v].mean(numeric_only=True)

    def row(k, items):
        out[k].append(" & ".join(map(str, items)) + r"\\")

    if j:
        for table in out:
            table.append(r"\midrule")

    def main(t):
        return [f"{t.crps:.3f}", f"{100 * t.coverage90:.1f}", f"{t.width90:.3f}"]

    C = b[b.variable == v].groupby("lead").spread_skill.mean()
    row(0, [field, "Climatology", *main(clim), f"{C.loc[1]:.2f}", f"{C.loc[9]:.2f}"])
    by = s.query("lead==9").pivot(index="start", columns="mode", values="crps")
    for i, (mode, label) in enumerate(zip(modes, labels)):
        t = s[s["mode"] == mode]
        L = t.groupby("lead").mean(numeric_only=True)
        last = L.loc[9]
        row(
            0,
            [
                "",
                label,
                *main(L.mean()),
                f"{L.loc[1].spread_skill:.2f}",
                f"{last.spread_skill:.2f}",
            ],
        )
        row(
            1,
            [
                field if not i else "",
                label,
                *main(last),
                f"{last.rmse:.3f}",
                int((by[mode] < by.forcing_only).sum()) if i else "--",
            ],
        )
        for k, y in enumerate([L.crps, L.coverage90 * 100]):
            axis = ax[k, j]
            axis.plot(
                L.index,
                y,
                label=label,
                c=colors[i],
                lw=1.65,
                marker=["s", "^", "o", "D", "v"][i],
                ms=4.6,
                ls=["--", "-.", "-", ":", (0, (5, 2, 1, 2))][i],
                mfc="none" if i in (2, 4) else colors[i],
                mew=1,
            )
    print(field, "joint below half on day 9", sum(by.joint < by.half))
    for k in range(2):
        axis = ax[k, j]
        axis.set_title(
            "(" + "abcd"[2 * k + j] + ")  " + field,
            loc="left",
            size=11,
            fontweight="bold",
        )
        axis.set_xticks(range(1, 10))
        axis.tick_params(labelsize=9, length=3)
        axis.set_axisbelow(True)
        axis.grid(axis="y", color="#dce2e6", lw=0.6)
        axis.spines[["top", "right"]].set_visible(False)
        axis.set_ylabel("Coverage (%)" if k else "CRPS (" + ["°C", "psu"][j] + ")")
        if k:
            axis.set_xlabel("Lead (days)")
            axis.set_ylim(0, 102)
            axis.set_yticks([0, 25, 50, 75, 90, 100])
            axis.axhline(90, c="black", lw=0.85, ls=(0, (4, 3)), zorder=1)
fig.legend(
    *ax[0, 0].get_legend_handles_labels(),
    ncol=3,
    loc="upper center",
    frameon=False,
    fontsize=9.3,
    columnspacing=1.5,
    bbox_to_anchor=(0.52, 1.0),
)
fig.savefig(r / "Fig21.png", dpi=400)
im = Image.open(r / "Fig21.png").convert("RGB")
im.save(r / "Fig21.tif", compression="tiff_lzw", dpi=(400, 400))
from range_table import table

out[2] = table(r)
for i, rows in enumerate(out, 9):
    (r / f"Table{i}.tex").write_text("\n".join(rows) + "\n")
