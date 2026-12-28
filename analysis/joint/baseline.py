from screen import *

model = AFNONet(cfg)
model.load_state_dict(
    torch.load(
        "results/models/AFNO_BoB_Surf_E14.pth", map_location="cpu", weights_only=False
    )
)
model.eval()
with open(R / "baseline_screen.csv", "w") as out:
    w = csv.writer(out)
    w.writerow(
        [
            "month",
            "experiment",
            "member",
            "SST_min",
            "SST_max",
            "SSS_min",
            "SSS_max",
            "speed_max",
            "SSH_min",
            "SSH_max",
            "paper_flag",
            "joint_range_flag",
        ]
    )
    for name, m in months.items():
        label = f"14-{m:02d}-2020"
        index = date_to_day_index(label, cfg.evaluation.reference_date)
        ref = load_initial_ocean_state(cfg, index, tr, means)
        e = load_season_eofs(Path("data/eof_perturbations"), get_season(m))
        for mode, scale in [("full", 1.0), ("half", 0.5), ("joint", None)]:
            rng = np.random.default_rng(42)
            a = np.load(R / name / "initial.npy", mmap_mode="r")
            bad = 0
            other = 0
            for n in range(50):
                if mode == "joint":
                    z = a[n]
                else:
                    state = apply_perturbation_to_ocean_state(
                        ref, generate_ic_perturbation(e, rng, scale=scale)
                    )
                    z = torch.cat([state[v] for v in OCEAN_VARS]).numpy()
                    if n == 0:
                        d = Path("results/AFNO_BoB_Surf_E14") / (
                            f"ensemble_ic_{name}_14{m:02d}2020"
                            if mode == "full"
                            else "half_amplitude/" + name
                        )
                        atm = load_tigge_member(
                            Path("data/tigge_ensemble"), name, n + 1, 13
                        )
                        pred = run_forecast(
                            cfg,
                            model,
                            state,
                            atm,
                            index,
                            tr,
                            means,
                            var,
                            torch.device("cpu"),
                        )
                        archived = np.load(
                            d / "ensemble_predictions.npy", mmap_mode="r"
                        )[0]
                        print(
                            name,
                            mode,
                            "day1 max abs replay difference",
                            np.max(abs(pred[0] - archived[0])),
                        )
                st = stats(native(z)[:, mask])
                flag = st[0] < 15 or st[5] > 35 or st[1] < 0
                bad += int(flag)
                other += int(not ok(st))
                w.writerow(
                    [
                        name,
                        mode,
                        n + 1,
                        st[0],
                        st[5],
                        st[1],
                        st[6],
                        st[-1],
                        st[4],
                        st[9],
                        int(flag),
                        int(not ok(st)),
                    ]
                )
            print(name, mode, "paper", bad, "any", other)
