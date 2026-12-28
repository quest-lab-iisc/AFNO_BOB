from stats import *
import re

out = []
for code in "AFNO13 AFNO14 FNO03 FNO04 TFNO03 TFNO04 UNO03 UNO04".split():
    for per, suffix in [("all", "combined"), ("2021-25", "extended")]:
        text = (
            Path("results")
            / (code[:-2] + "_BoB_Surf_E" + code[-2:])
            / f"forecast_metrics_{suffix}.txt"
        ).read_text()
        leads = text.split("LEAD TIME: +")[1:]
        assert len(leads) == 9
        for k, l in enumerate(leads, 1):
            for v, f in zip("THETAO SO UO VO ZOS".split(), fields):
                t = l.split("  " + v + ":")[1]
                out.append(
                    [
                        code,
                        per,
                        str(k),
                        f,
                        float(t.split("RMSE:")[1].split()[0]),
                        float(t.split("Pearson Corr:")[1].split()[0]),
                    ]
                )
a = pd.DataFrame(out, columns="model period lead field rmse r".split())
b = pd.read_csv(W / "regional.csv")
p = b[
    (b.region == "basin")
    & b.period.isin(["all", "2021-25"])
    & (b.lead != "1-9")
    & b.model.isin(["P", "AFNO14"])
][a.columns]
c = pd.merge(a, p, on=["model", "period", "lead", "field"])
assert len(c) == 90
print("Max diff", abs(c.rmse_x - c.rmse_y).max(), abs(c.r_x - c.r_y).max())
assert abs(c.rmse_x - c.rmse_y).max() < 1e-4
z = pd.concat([a, p[p.model == "P"]])
save(z, "curves")
save(
    z.groupby(["model", "period", "field"])[["rmse", "r"]].mean().reset_index(),
    "comparison",
)
