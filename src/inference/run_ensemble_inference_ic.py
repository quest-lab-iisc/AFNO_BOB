import argparse
import json
import sys
from datetime import datetime
from pathlib import Path
import numpy as np
import torch

sys.path.append(str(Path(__file__).parent.parent))
from configmypy import ConfigPipeline, YamlConfig
from models.architectures.afno.afnonet import AFNONet
from data_pipeline.preprocessing.transformers.normalize_transform import (
    PreprocessTransform,
)
from inference.utils import date_to_day_index
from inference.run_inference import (
    load_normalization_stats,
    load_initial_ocean_state,
    load_atmospheric_forcing,
)

SEASONS = {
    "Winter": [12, 1, 2],
    "PreMonsoon": [3, 4, 5],
    "Monsoon": [6, 7, 8, 9],
    "PostMonsoon": [10, 11],
}
OCEAN_VARS = ["thetao", "so", "uo", "vo", "zos"]


def get_season(month: int) -> str:
    """Return the season name for a given calendar month number.

    Args:
        month (int): Calendar month (1–12).

    Returns:
        str: Season name, one of 'Winter', 'PreMonsoon', 'Monsoon', 'PostMonsoon'.

    Example:
        >>> get_season(1)
        'Winter'
        >>> get_season(10)
        'PostMonsoon'
    """
    for name, months in SEASONS.items():
        if month in months:
            return name
    raise ValueError(f"Month {month} not mapped to any season")


def load_season_eofs(eof_dir: Path, season: str) -> dict:
    """Load precomputed seasonal EOFs for all ocean variables.

    Args:
        eof_dir (Path): Directory produced by compute_ocean_eofs.py.
        season (str): Season name, e.g. 'Winter'.

    Returns:
        dict: Maps variable name → {'eofs': (k, H, W), 'pcstd': (k,),
            'mean': (H, W)}.

    Example:
        >>> eofs = load_season_eofs(Path('data/eof_perturbations'), 'Winter')
        >>> eofs['thetao']['eofs'].shape
        (23, 224, 224)
    """
    eofs = {}
    for var in OCEAN_VARS:
        tag = f"{season}_{var}"
        eofs[var] = {
            "eofs": np.load(eof_dir / f"{tag}_eofs.npy"),
            "pcstd": np.load(eof_dir / f"{tag}_pcstd.npy"),
            "mean": np.load(eof_dir / f"{tag}_mean.npy"),
        }
    return eofs


def generate_ic_perturbation(
    season_eofs: dict, rng: np.random.Generator, scale: float = 1.0
) -> dict:
    """Draw one set of IC perturbations from the seasonal EOF distribution.

    For each variable, samples random PC coefficients α ~ N(0, 1), scales them
    by the per-mode standard deviation, and projects back to the 224×224 grid.

    Args:
        season_eofs (dict): Output of load_season_eofs — maps var to EOF arrays.
        rng (np.random.Generator): Seeded random number generator.
        scale (float): Multiplicative scale on perturbation amplitude (default 1.0).

    Returns:
        dict: Maps variable name → perturbation array of shape (224, 224), float32.

    Example:
        >>> rng = np.random.default_rng(42)
        >>> pert = generate_ic_perturbation(eofs, rng)
        >>> pert['thetao'].shape
        (224, 224)
    """
    perturbations = {}
    for var, data in season_eofs.items():
        eofs = data["eofs"]
        pcstd = data["pcstd"]
        k = len(pcstd)
        alpha = rng.standard_normal(k).astype(np.float32)
        coeffs = alpha * pcstd * scale
        pert = (coeffs[:, None, None] * eofs).sum(axis=0)
        perturbations[var] = pert.astype(np.float32)
    return perturbations


def apply_perturbation_to_ocean_state(ocean_state: dict, perturbation: dict) -> dict:
    """Add an IC perturbation to the current ocean state dictionary.

    Args:
        ocean_state (dict): Maps variable → torch.Tensor of shape (1, 224, 224)
            (the normalised IC as returned by load_initial_ocean_state).
        perturbation (dict): Maps variable → np.ndarray of shape (224, 224).

    Returns:
        dict: New ocean state dict with perturbation added, same tensor shapes.

    Example:
        >>> perturbed = apply_perturbation_to_ocean_state(ocean_state, pert)
    """
    perturbed = {}
    for var, tensor in ocean_state.items():
        delta = torch.tensor(perturbation[var], dtype=torch.float32).unsqueeze(0)
        perturbed[var] = tensor + delta
    return perturbed


def run_forecast(
    config,
    model: torch.nn.Module,
    ocean_state: dict,
    atm_forcings: np.ndarray | None,
    init_day_index: int,
    transform,
    mean_dict: dict,
    variance_dict: dict,
    device: torch.device,
) -> np.ndarray:
    """Run a 9-step autoregressive forecast for one ensemble member.

    Args:
        config: Configuration object.
        model (torch.nn.Module): AFNO model in eval mode.
        ocean_state (dict): Normalised IC, maps var → tensor (1, 224, 224).
        atm_forcings (np.ndarray or None): Pre-loaded TIGGE atm array of shape
            (9, 6, 224, 224) in normalised model space, or None to use ERA5.
        init_day_index (int): Day index of the IC in the ERA5 dataset (used when
            atm_forcings is None).
        transform: PreprocessTransform instance.
        mean_dict (dict): Normalisation means.
        variance_dict (dict): Normalisation variances.
        device (torch.device): Target device.

    Returns:
        np.ndarray: Float32 array of shape (9, 5, 224, 224) — normalised
            predictions for lead days +1 through +9.

    Example:
        >>> preds = run_forecast(config, model, ocean_state, None, day_idx, ...)
        >>> preds.shape
        (9, 5, 224, 224)
    """
    model.eval()
    n_atm = len(config.data.atm_variable)
    predictions = []
    current_ocean = ocean_state
    with torch.no_grad():
        for step in range(9):
            if atm_forcings is not None:
                atm = torch.tensor(atm_forcings[step], dtype=torch.float32).to(device)
            else:
                atm = load_atmospheric_forcing(
                    config,
                    init_day_index + step + 1,
                    transform,
                    mean_dict,
                    variance_dict,
                ).to(device)
            ocean_tensor = torch.cat(
                [current_ocean[v].to(device) for v in OCEAN_VARS], dim=0
            )
            x = torch.cat([atm, ocean_tensor], dim=0).unsqueeze(0)
            pred = model(x).squeeze(0)
            predictions.append(pred.cpu().numpy())
            current_ocean = {
                var: pred[vi].unsqueeze(0).cpu() for vi, var in enumerate(OCEAN_VARS)
            }
    return np.stack(predictions, axis=0).astype(np.float32)


def load_tigge_member(
    tigge_dir: Path, month: str, member_idx: int, day_in_month: int
) -> np.ndarray:
    """Load TIGGE pre-processed forcing for one ensemble member.

    Args:
        tigge_dir (Path): Directory with Tigge_{month}_2020_ens_m{nn:02d}.npy.
        month (str): Month label, e.g. 'Jan'.
        member_idx (int): 1-based member index.
        day_in_month (int): 0-based day index within the file's first axis.

    Returns:
        np.ndarray: Float32 array of shape (9, 6, 224, 224) — normalised atm
            forcing for lead days +1 through +9.

    Example:
        >>> atm = load_tigge_member(Path('data/tigge_ensemble'), 'Jan', 1, 13)
        >>> atm.shape
        (9, 6, 224, 224)
    """
    path = tigge_dir / f"Tigge_{month}_2020_ens_m{member_idx:02d}.npy"
    arr = np.load(path)
    idx = min(day_in_month, arr.shape[0] - 1)
    return arr[idx].astype(np.float32)


def main():
    parser = argparse.ArgumentParser(
        description="Ocean ensemble forecast with EOF-based IC perturbations"
    )
    parser.add_argument("--config_file", default="afno_bob_surf_e14.yaml")
    parser.add_argument("--model_path", default=None)
    parser.add_argument(
        "--input_date", required=True, help="IC date in dd-mm-yyyy format"
    )
    parser.add_argument(
        "--eof_dir",
        default="data/eof_perturbations",
        help="Directory with seasonal EOF files",
    )
    parser.add_argument(
        "--n_members",
        type=int,
        default=50,
        help="Number of IC ensemble members (default: 50)",
    )
    parser.add_argument(
        "--ic_scale",
        type=float,
        default=1.0,
        help="Multiplicative scale on IC perturbation amplitude",
    )
    parser.add_argument(
        "--tigge_dir", default=None, help="Optional TIGGE ensemble directory"
    )
    parser.add_argument(
        "--month",
        default=None,
        help="Month label for TIGGE files, e.g. Jan (required if --tigge_dir given)",
    )
    parser.add_argument("--device", default=None)
    parser.add_argument("--output_dir", default=None)
    parser.add_argument(
        "--seed", type=int, default=42, help="Random seed for IC perturbation draws"
    )
    args = parser.parse_args()
    config_dir = Path("config")
    pipe = ConfigPipeline(
        [
            YamlConfig(
                args.config_file, config_name="default", config_folder=str(config_dir)
            ),
            YamlConfig(config_folder=str(config_dir)),
        ]
    )
    config = pipe.read_conf()
    device = torch.device(
        args.device or (config.device if torch.cuda.is_available() else "cpu")
    )
    model_path = Path(
        args.model_path or f"{config.results.model_dir}/{config.name}.pth"
    )
    print(f"Loading model from {model_path}", flush=True)
    model = AFNONet(config)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.to(device).eval()
    transform = PreprocessTransform(config)
    mean_dict, variance_dict = load_normalization_stats(config)
    from datetime import datetime as dt

    init_dt = dt.strptime(args.input_date, "%d-%m-%Y")
    reference_date = config.evaluation.reference_date
    day_index = date_to_day_index(args.input_date, reference_date)
    season = get_season(init_dt.month)
    date_str = args.input_date.replace("-", "")
    print(f"Init date : {args.input_date}  (day index {day_index})", flush=True)
    print(f"Season    : {season}", flush=True)
    ref_ocean_state = load_initial_ocean_state(config, day_index, transform, mean_dict)
    eof_dir = Path(args.eof_dir)
    print(f"Loading EOFs from {eof_dir} ...", flush=True)
    season_eofs = load_season_eofs(eof_dir, season)
    for var in OCEAN_VARS:
        k = season_eofs[var]["eofs"].shape[0]
        print(f"  {var}: {k} modes", flush=True)
    use_tigge = args.tigge_dir is not None
    if use_tigge:
        if args.month is None:
            parser.error("--month is required when --tigge_dir is given")
        tigge_dir = Path(args.tigge_dir)
        day_in_month = init_dt.day - 1
        n_tigge = args.n_members
    else:
        tigge_dir = None
        n_tigge = 0
    atm_tag = f"ic_{args.month}" if use_tigge else "ic_era5"
    if args.output_dir:
        out_dir = Path(args.output_dir)
    else:
        out_dir = (
            Path(config.results.save_dir)
            / config.name
            / f"ensemble_{atm_tag}_{date_str}"
        )
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"Output    : {out_dir}", flush=True)
    rng = np.random.default_rng(args.seed)
    all_preds = []
    for m in range(args.n_members):
        print(f"  Member {m + 1:02d}/{args.n_members} ... ", end="", flush=True)
        pert = generate_ic_perturbation(season_eofs, rng, scale=args.ic_scale)
        perturbed_ocean = apply_perturbation_to_ocean_state(ref_ocean_state, pert)
        if use_tigge:
            atm_forcings = load_tigge_member(tigge_dir, args.month, m + 1, day_in_month)
        else:
            atm_forcings = None
        preds = run_forecast(
            config,
            model,
            perturbed_ocean,
            atm_forcings,
            day_index,
            transform,
            mean_dict,
            variance_dict,
            device,
        )
        all_preds.append(preds)
        print(f"thetao std={preds[:, 0].std():.4f}", flush=True)
    all_preds = np.stack(all_preds, axis=0)
    ens_mean = all_preds.mean(axis=0)
    ens_std = all_preds.std(axis=0)
    np.save(out_dir / "ensemble_predictions.npy", all_preds)
    np.save(out_dir / "ensemble_mean.npy", ens_mean)
    np.save(out_dir / "ensemble_std.npy", ens_std)
    eof_modes = {var: int(season_eofs[var]["eofs"].shape[0]) for var in OCEAN_VARS}
    metadata = {
        "model": config.name,
        "input_date": args.input_date,
        "season": season,
        "n_members": args.n_members,
        "ic_scale": args.ic_scale,
        "seed": args.seed,
        "eof_dir": str(eof_dir),
        "eof_modes": eof_modes,
        "atm_forcing": f"TIGGE {args.month}" if use_tigge else "ERA5",
        "variables": OCEAN_VARS,
        "lead_days": list(range(1, 10)),
        "lead_times_h": list(range(24, 217, 24)),
    }
    (out_dir / "ensemble_metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )
    print(f"\nEnsemble spread summary (mean std across all steps):")
    for vi, var in enumerate(OCEAN_VARS):
        print(f"  {var:<10}: mean std = {ens_std[:, vi].mean():.4f}")
    print(f"\nSaved to {out_dir}/")
    for f in [
        "ensemble_predictions.npy",
        "ensemble_mean.npy",
        "ensemble_std.npy",
        "ensemble_metadata.json",
    ]:
        arr = np.load(out_dir / f) if f.endswith(".npy") else None
        shape_str = f"  shape={arr.shape}" if arr is not None else ""
        print(f"  {f}{shape_str}")


if __name__ == "__main__":
    main()
