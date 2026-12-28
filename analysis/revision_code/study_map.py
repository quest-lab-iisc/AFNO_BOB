"""Generate the two-panel study locator using Natural Earth 1:50m land and coastlines."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import cartopy.crs as ccrs
import cartopy.feature as cf
from cartopy.mpl.ticker import LatitudeFormatter, LongitudeFormatter
from PIL import Image

plt.rcParams.update(
    {"font.size": 9, "axes.edgecolor": "#40535b", "axes.linewidth": 0.55}
)
f = plt.figure(figsize=(7.4, 3.54))
pc = ccrs.PlateCarree()
for i, (pos, ext, xt, yt) in enumerate(
    [
        (
            [0.061, 0.14, 0.387, 0.73],
            (32, 137, -34, 48),
            [40, 70, 100, 130],
            [-20, 0, 20, 40],
        ),
        (
            [0.558, 0.14, 0.425, 0.73],
            (77, 99, 4, 23),
            [78, 83, 88, 93, 98],
            [5, 10, 15, 20],
        ),
    ]
):
    a = f.add_axes(pos, projection=pc)
    a.set_extent(ext, crs=pc)
    a.set_facecolor("#c7e5eb")
    a.add_feature(cf.LAND.with_scale("50m"), facecolor="#f5efe0", edgecolor="none")
    a.add_feature(cf.COASTLINE.with_scale("50m"), edgecolor="#344e55", lw=0.45)
    a.set_xticks(xt, crs=pc)
    a.set_yticks(yt, crs=pc)
    a.xaxis.set_major_formatter(LongitudeFormatter())
    a.yaxis.set_major_formatter(LatitudeFormatter())
    a.tick_params(labelsize=8, length=2, pad=3)
    a.gridlines(
        xlocs=xt, ylocs=yt, linewidth=0.35, color="#677d84", alpha=0.55, linestyle=":"
    )
    a.set_title(
        ["A   Indian Ocean", "B   Bay of Bengal study domain"][i],
        loc="left",
        fontsize=10,
        fontweight="bold",
        pad=8,
    )
    if not i:
        a.add_patch(
            Rectangle(
                (77, 4),
                22,
                19,
                fill=False,
                edgecolor="#ac3411",
                linewidth=1.5,
                zorder=6,
            )
        )
        a.text(78, -10, "Indian Ocean", ha="center", color="#225b6b", style="italic")
    else:
        for x, y, name in [
            (81.4, 19.5, "India"),
            (80.7, 7.35, "Sri Lanka"),
            (90.2, 22.2, "Bangladesh"),
            (96.9, 20.3, "Myanmar"),
        ]:
            a.text(
                x,
                y,
                name,
                ha="center",
                va="center",
                bbox=dict(fc="#f5efe0", ec="none", pad=0.55, alpha=0.94),
                fontsize=7.5,
                color="#303938",
                zorder=6,
            )
        a.text(
            88.6,
            13.8,
            "Bay of Bengal",
            ha="center",
            color="#225b6b",
            style="italic",
            fontsize=10,
        )
f.savefig("Fig1.png", dpi=450, bbox_inches="tight", pad_inches=0.08)
Image.open("Fig1.png").convert("RGB").save(
    "Fig1.tif", compression="tiff_lzw", dpi=(450, 450)
)
