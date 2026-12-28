"""Replay the five designs to audit SST and SSS limits on the GLORYS grid."""

from ensemble_ready import *
import argparse


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--part",
        type=int,
        choices=(0, 1),
        help="Optional disjoint half of the 20 dates",
    )
    parser.add_argument("--out", type=Path, default=Path(__file__).parent / "ranges")
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    device = torch.device("cuda:0")
    model = AFNONet(cfg)
    model.load_state_dict(
        torch.load(
            "results/models/AFNO_BoB_Surf_E14.pth",
            map_location="cpu",
            weights_only=True,
        )
    )
    model.to(device).eval()
    for year in range(2020, 2025):
        for j, (name, m) in enumerate(months.items()):
            if args.part is not None and j % 2 != args.part:
                continue
            day = f"{year}{m:02d}14"
            source, index = locate(year, m)
            states = np.load(
                R / "states" / str(year) / name / "initial.npy", mmap_mode="r"
            )
            ref = from_ds(cfg, index, source, tr, means)
            eof = load_season_eofs(Path("data/eof_perturbations"), get_season(m))
            for mode in ("joint", "forcing_only", "full", "half", "ocean_only"):
                output = args.out / f"{day}_{mode}.csv"
                if output.exists():
                    continue
                if mode == "ocean_only":
                    total = np.zeros((9, 6, 224, 224), dtype="float64")
                    for n in range(1, 51):
                        total += forcing(day, name, n)
                    shared = (total / 50).astype("float32")
                rng = np.random.default_rng(42)
                with output.with_suffix(".tmp").open("w") as h:
                    w = csv.writer(h)
                    w.writerow(
                        [
                            "start",
                            "mode",
                            "member",
                            "lead",
                            "sst_min",
                            "sst_max",
                            "sss_min",
                            "sss_max",
                        ]
                    )
                    for i, z in enumerate(states):
                        if mode in ("joint", "ocean_only"):
                            state = {
                                v: torch.tensor(z[k : k + 1])
                                for k, v in enumerate(OCEAN_VARS)
                            }
                        elif mode == "forcing_only":
                            state = ref
                        else:
                            state = apply_perturbation_to_ocean_state(
                                ref,
                                generate_ic_perturbation(
                                    eof, rng, scale=1.0 if mode == "full" else 0.5
                                ),
                            )
                        init = torch.cat([state[v] for v in OCEAN_VARS]).numpy()
                        a = (
                            shared.copy()
                            if mode == "ocean_only"
                            else forcing(day, name, i + 1)
                        )
                        pred = run_forecast(
                            cfg, model, state, a, index, tr, means, var, device
                        )
                        for k, fields in enumerate([init, *pred]):
                            limits = []
                            for field, v in zip(fields[:2], OCEAN_VARS[:2]):
                                x = denormalize(interp_to_glorys(field), v, means)[mask]
                                assert np.isfinite(x).all()
                                limits.extend([float(x.min()), float(x.max())])
                            w.writerow([day, mode, i + 1, k, *limits])
                output.with_suffix(".tmp").replace(output)
                print(output, flush=True)


if __name__ == "__main__":
    main()
