from pathlib import Path
import csv, statistics as S


def read(path):
    with open(path) as f:
        return list(csv.DictReader(f))


audit = read("audit.csv")
bal = read("balance.csv")
baseline = read("baseline_screen.csv")
out = read("forecast_check.csv")
assert (
    len(audit) == 600
    and len(out) == 72
    and len(baseline) == 600
    and all(r["valid"] == "True" for r in audit)
)
print(
    "Across 3 grids",
    [
        (k, op(float(r[k]) for r in audit))
        for k, op in [
            ("thetao_min", min),
            ("thetao_max", max),
            ("so_min", min),
            ("so_max", max),
            ("max_speed", max),
        ]
    ],
)
print("Rescaled pairs", sum(float(r["scale"]) < 1 for r in audit) // 6)
months = ["Jan", "Apr", "Jun", "Oct"]
for m in months:
    h = [
        float(r["rms_ageostrophic_m_s"])
        for r in bal
        if r["month"] == m and r["source"] == "historical"
    ]
    j = [
        float(r["rms_ageostrophic_m_s"])
        for r in bal
        if r["month"] == m and r["source"] == "joint"
    ]
    assert len(j) == 50 and len(h) == 26 and min(h) <= min(j) and max(j) <= max(h)
    print(m, "ageostrophic rms max/historical max", round(max(j), 4), round(max(h), 4))
for v in ["thetao", "so"]:
    a = [r for r in out if r["variable"] == v]
    assert len(a) == 36
    print(
        v,
        "CRPS, coverage, width",
        *[
            round(S.mean(float(r[k]) for r in a), 5)
            for k in ["crps", "coverage", "width"]
        ],
    )
    print(
        "day 1-9 flags",
        [[int(r["flagged"]) for r in a if r["month"] == m] for m in months],
    )
for k in range(1, 10):
    print(
        "lead",
        k,
        "any flags by month",
        [
            len(
                set(
                    n
                    for r in out
                    if r["month"] == m and int(r["lead"]) == k
                    for n in r["members"].split()
                )
            )
            for m in months
        ],
    )
for mode in ["full", "half", "joint"]:
    a = [r for r in baseline if r["experiment"] == mode]
    print(
        mode,
        "initial paper flags, broader range flags",
        sum(int(r["paper_flag"]) for r in a),
        sum(int(r["joint_range_flag"]) for r in a),
    )
