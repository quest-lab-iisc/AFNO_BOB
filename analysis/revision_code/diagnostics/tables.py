import pandas as pd, numpy as np
from pathlib import Path

d = pd.read_csv("regional.csv")
order = ["SST", "SSS", "SSH", "U", "V"]
t = d.query("period=='all' and lead=='1-9'").pivot(
    index=["model", "region"], columns="field", values="rmse"
)[order]
with open("land_rows.tex", "w") as f:
    for reg, label in [
        ("basin", "Basin"),
        ("coast100", "Coastal"),
        ("offshore100", "Offshore"),
    ]:
        for code, name in [
            ("AFNO14", "Standard"),
            ("L1", "Ocean mean"),
            ("L2", "Initial land"),
        ]:
            print(
                " & ".join(
                    [label if code == "AFNO14" else "", name]
                    + ["%.5f" % x for x in t.loc[code, reg]]
                )
                + r" \\",
                file=f,
            )
        if reg != "offshore100":
            print(r"\midrule", file=f)
s = pd.read_csv("ssh.csv")
a = s.query("lead==1").set_index("model")
with open("ssh_rows.tex", "w") as f:
    for code, q in a.iterrows():
        label = code[:-2].replace("UNO", "U-NO") + (
            " RT" if code.endswith("4") else " 1T"
        )
        line = (
            [label]
            + ["%.2f" % x for x in [q.mean_rmse_cm, q.bias_cm, q.mean_centered_rmse_cm]]
            + ["%.1f" % x for x in [q.bias_pct, q.amplitude_pct, q.pattern_pct]]
        )
        print(" & ".join(line) + r" \\", file=f)
if len(a) == 8:
    c = pd.read_csv("curves.csv").query("period=='all' and field=='SSH' and model!='P'")
    z = c.merge(s, on=["model", "lead"])
    assert len(z) == 72
    print("max SSH mean RMSE difference (m)", abs(z.rmse - z.mean_rmse_cm / 100).max())
    assert abs(z.rmse - z.mean_rmse_cm / 100).max() < 1e-4
    assert abs(z.correlation - z.r).max() < 1e-4
