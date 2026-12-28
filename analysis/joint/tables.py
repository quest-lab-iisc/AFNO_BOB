"""Aggregate the submitted verification and initialization records for the four original 2020 starts."""

import csv
from pathlib import Path
from statistics import mean

root = Path(__file__).resolve().parent


def read(path):
    with (root / path).open() as f:
        return list(csv.DictReader(f))


def average(rows, col, lead=None):
    return mean(
        float(x[col]) for x in rows if lead is None or x["lead_day"] == str(lead)
    )


joint = read("forecast_check.csv")
ic = read("baseline_screen.csv")
balance = read("balance.csv")
audit = read("audit.csv")
assert len(audit) == 600 and all(x["valid"] == "True" for x in audit)
assert len(ic) == 600 and not any(int(x["paper_flag"]) for x in ic)
assert len(joint) == 72
print(
    "Pairs reduced",
    sum(x["grid"] == "raw" and float(x["scale"]) < 1 for x in audit) // 2,
)
for month in ("Jan", "Apr", "Jun", "Oct"):

    def rms(kind):
        return [
            float(x["rms_ageostrophic_m_s"])
            for x in balance
            if x["month"] == month and x["source"] == kind
        ]

    a, b = rms("joint"), rms("historical")
    assert len(a) == 50 and len(b) == 26 and min(a) >= min(b) and max(a) <= max(b)
    day9 = set(
        n
        for x in joint
        if x["month"] == month and x["lead"] == "9"
        for n in x["members"].split()
    )
    print(month, "distinct day-nine members", len(day9))
sc = read("../revision_code/member_screens.csv")
for v in ["thetao", "so"]:
    for mode in ["climatology", "full", "half", "joint"]:
        if mode == "joint":
            vals = [x for x in joint if x["variable"] == v]
            scores = [
                x
                for p in sorted(root.glob("*/verification/verification_metrics.csv"))
                for x in read(p)
                if x["variable"] == v
            ]
        else:
            vals = [
                x
                for x in read("../intervals.csv")
                if x["forecast"] == mode and x["variable"] == v
            ]
            scores = [
                x
                for x in read("../revision_code/ensemble_metrics.csv")
                if x["experiment"] == mode and x["variable"] == v
            ]
        assert len(vals) == 36
        text = f"{v} {mode} {average(vals, 'crps'):.3f} {average(vals, 'coverage'):.1%} {average(vals, 'width'):.3f}"
        if mode != "climatology":
            assert len(scores) == 36
            text += " " + " ".join(
                f"{average(scores, 'spread_skill', d):.2f}" for d in (1, 9)
            )
            counts = [sum(int(x["paper_flag"]) for x in ic if x["experiment"] == mode)]
            for day in [1, 2, 3, 6, 9]:
                if mode == "joint":
                    c = [int(x["flagged"]) for x in vals if x["lead"] == str(day)]
                else:
                    c = [
                        int(x["flagged_members"])
                        for x in sc
                        if x["experiment"] == mode
                        and x["field"] == v
                        and x["lead"] == str(day)
                    ]
                assert len(c) == 4
                counts.append(sum(c))
            text += "  |  " + " ".join(map(str, counts))
        print(text)
