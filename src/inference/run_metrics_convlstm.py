import argparse
import os
import sys
from pathlib import Path
import numpy as np
import torch
import xarray as xr
from tqdm import tqdm

sys.path.append(str(Path(__file__).parent.parent))
from configmypy import ConfigPipeline, YamlConfig
from data_pipeline.preprocessing.transformers.normalize_transform import (
    PreprocessTransform,
)
from inference.run_metrics import (
    load_normalization_stats,
    date_to_day_index,
    load_initial_ocean_state,
    load_atmospheric_forcing,
    postprocess_ocean_variable,
    load_ground_truth_batch,
    compute_forecast_metrics,
    average_raw_metrics,
    save_forecast_metrics,
)
from models.architectures.convlstm import ConvLSTMNet
from training.utils.experiment_logger import TeeLogger, cleanup_logging


def forecast_step(model, ocean, atmosphere):
    """One trained one-step map. Never mutate the previous prediction."""
    x = torch.cat((atmosphere, ocean), dim=1)
    pred, _ = model(x, hidden_state=None)
    return pred


def load_convlstm(model_path: str, config, device: torch.device) -> ConvLSTMNet:
    c = config.convlstm
    model = ConvLSTMNet(
        in_channels=c.in_channels,
        hidden_channels=c.hidden_channels,
        num_layers=c.num_layers,
        out_channels=c.out_channels,
        kernel_size=c.kernel_size,
    ).to(device)
    ckpt = torch.load(model_path, map_location=device)
    state = ckpt.get("model_state_dict", ckpt)
    model.load_state_dict(state, strict=True)
    model.eval()
    return model


def run_convlstm_forecast(
    config,
    model: ConvLSTMNet,
    start_day_index: int,
    forecast_days: int,
    device: torch.device,
    ocean_data,
    atm_data,
) -> tuple[dict, dict]:
    """Run a stateless one-step model autoregressively from one start.

    Args:
        config: Configuration namespace.
        model (ConvLSTMNet): Trained model in eval mode.
        start_day_index (int): Index of the IC day in the dataset.
        forecast_days (int): Number of lead days (typically 9).
        device (torch.device): Compute device.
        ocean_data: xarray.Dataset with ocean variables.
        atm_data: xarray.Dataset with atmospheric variables.

    Returns:
        tuple:
            forecast_dict (dict): lead → {var: (224, 224) normalised prediction}.
            mean_dict (dict): Normalisation means for postprocessing.

    Example:
        >>> fc, md = run_convlstm_forecast(cfg, model, 0, 9, dev, oc, at)
        >>> fc[1]['thetao'].shape
        (224, 224)
    """
    mean_dict, variance_dict = load_normalization_stats(config)
    transform = PreprocessTransform(config)
    ocean_state = load_initial_ocean_state(
        config, start_day_index, ocean_data, transform, mean_dict
    )
    variables = list(config.data.out_variable)
    if variables != list(config.data.variable):
        raise ValueError("Ocean channel order differs between inputs and outputs")
    ocean = (
        torch.cat([ocean_state[v] for v in variables], dim=0).unsqueeze(0).to(device)
    )
    forecast_dict = {}
    with torch.inference_mode():
        for lead in range(1, forecast_days + 1):
            atm = (
                load_atmospheric_forcing(
                    config,
                    start_day_index + lead,
                    atm_data,
                    transform,
                    mean_dict,
                    variance_dict,
                )
                .unsqueeze(0)
                .to(device)
            )
            ocean = forecast_step(model, ocean, atm)
            values = ocean[0].cpu().numpy()
            if not np.isfinite(values).all():
                raise FloatingPointError(
                    f"Nonfinite ConvLSTM output at start {start_day_index}, lead {lead}"
                )
            forecast_dict[lead] = dict(zip(variables, values))
    return (forecast_dict, mean_dict)


def postprocess_convlstm(forecast_dict: dict, mean_dict: dict, config) -> dict:
    """Reverse normalisation and interpolate ConvLSTM forecasts to GLORYS grid.

    Args:
        forecast_dict (dict): lead → {var: (224, 224) normalised array}.
        mean_dict (dict): Normalisation means.
        config: Configuration namespace.

    Returns:
        dict: lead → {var: (229, 265) physical-units array, NaN on land}.

    Example:
        >>> pp = postprocess_convlstm(forecast_dict, mean_dict, config)
        >>> pp[1]['thetao'].shape
        (229, 265)
    """
    out = {}
    for lead, step in forecast_dict.items():
        out[lead] = {}
        for var in config.data.out_variable:
            out[lead][var] = postprocess_ocean_variable(step[var], mean_dict[var], var)
    return out


def run_convlstm_evaluation(
    config,
    model,
    device,
    ocean_data,
    atm_data,
    start_date: str,
    num_days: int,
    reference_date: str,
    desc: str = "Evaluating",
) -> tuple[dict, dict, int, int]:
    max_lead = config.evaluation.max_forecast_days
    start_idx = date_to_day_index(start_date, reference_date)
    dataset_size = len(ocean_data.time)
    num_eval = min(num_days - max_lead + 1, dataset_size - start_idx - max_lead)
    raw = {
        lt: {var: [] for var in config.data.out_variable}
        for lt in range(1, max_lead + 1)
    }
    for eval_day in tqdm(
        range(num_eval), desc=desc, file=sys.stdout, dynamic_ncols=True
    ):
        idx = start_idx + eval_day
        fc, md = run_convlstm_forecast(
            config, model, idx, max_lead, device, ocean_data, atm_data
        )
        pp = postprocess_convlstm(fc, md, config)
        gt = load_ground_truth_batch(config, idx, max_lead, ocean_data)
        for lead in gt:
            for var in config.data.out_variable:
                wet = np.isfinite(gt[lead][var])
                if not np.isfinite(pp[lead][var][wet]).all():
                    raise FloatingPointError(
                        f"Missing ocean predictions at {idx}, {lead}, {var}"
                    )
        metrics = compute_forecast_metrics(pp, gt, config)
        for lt in range(1, max_lead + 1):
            for var in config.data.out_variable:
                raw[lt][var].append(metrics[lt][var])
    averaged = average_raw_metrics(raw, config.data.out_variable, max_lead)
    return (averaged, raw, start_idx, num_eval)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="ConvLSTM multi-day forecast evaluation"
    )
    parser.add_argument("--name", default="ConvLSTM_BoB_Surf_E02")
    parser.add_argument("--model_path", default=None)
    parser.add_argument("--config_file", default="convlstm_bob_e02.yaml")
    parser.add_argument("--extra_data_dir", default=None)
    parser.add_argument("--extra_start_date", default="01-01-2021")
    parser.add_argument("--extra_num_days", type=int, default=1711)
    parser.add_argument("--extra_ref_date", default="01-01-2021")
    parser.add_argument("--extra_ocean_file", default="ocean_2021_2025")
    parser.add_argument("--extra_atm_file", default="atm_2021_2025")
    parser.add_argument("--combined_output", action="store_true")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--output_dir", type=Path)
    args = parser.parse_args()
    pipe = ConfigPipeline(
        [
            YamlConfig(
                f"./{args.config_file}", config_name="default", config_folder="config/"
            ),
            YamlConfig(config_folder="config/"),
        ]
    )
    config = pipe.read_conf()
    if args.name:
        config.name = args.name
    Path("logs").mkdir(exist_ok=True)
    suffix = ""
    tee = TeeLogger(f"logs/convlstm_metrics_{config.name}{suffix}.log")
    sys.stdout = tee
    try:
        device = torch.device(args.device if torch.cuda.is_available() else "cpu")
        model_path = args.model_path or str(
            Path(config.results.model_dir) / f"{config.name}.pth"
        )
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Model not found: {model_path}")
        print(f"Loading {model_path} …")
        model = load_convlstm(model_path, config, device)
        data_dir = config.data.data_dir
        ocean_data = xr.open_dataset(Path(data_dir) / f"{config.data.file_prefix}.nc")
        atm_data = xr.open_dataset(Path(data_dir) / f"{config.data.file_prefix_atm}.nc")
        out_dir = args.output_dir or Path(config.results.save_dir) / (
            config.name + suffix
        )
        out_dir.mkdir(parents=True, exist_ok=True)
        print(f"\n=== Primary evaluation ({config.evaluation.start_date}) ===")
        avg, primary_raw, _, n1 = run_convlstm_evaluation(
            config,
            model,
            device,
            ocean_data,
            atm_data,
            config.evaluation.start_date,
            config.evaluation.num_days,
            config.evaluation.reference_date,
            desc="2020",
        )
        save_forecast_metrics(
            avg,
            str(out_dir / "forecast_metrics.txt"),
            config,
            config.evaluation.start_date,
            n1,
        )
        print(f"Saved: {out_dir}/forecast_metrics.txt")
        ocean_data.close()
        atm_data.close()
        ext_raw = None
        n2 = 0
        if args.extra_data_dir:
            extra_dir = Path(args.extra_data_dir)
            extra_ocean = xr.open_dataset(extra_dir / f"{args.extra_ocean_file}.nc")
            extra_atm = xr.open_dataset(extra_dir / f"{args.extra_atm_file}.nc")
            print(f"\n=== Extended evaluation ({args.extra_start_date}) ===")
            ext_avg, ext_raw, _, n2 = run_convlstm_evaluation(
                config,
                model,
                device,
                extra_ocean,
                extra_atm,
                args.extra_start_date,
                args.extra_num_days,
                args.extra_ref_date,
                desc="2021-2025",
            )
            save_forecast_metrics(
                ext_avg,
                str(out_dir / "forecast_metrics_extended.txt"),
                config,
                args.extra_start_date,
                n2,
            )
            print(f"Saved: {out_dir}/forecast_metrics_extended.txt")
            extra_ocean.close()
            extra_atm.close()
        if args.combined_output and ext_raw is not None:
            max_lead = config.evaluation.max_forecast_days
            comb_raw = {
                lt: {
                    var: primary_raw[lt][var] + ext_raw[lt][var]
                    for var in config.data.out_variable
                }
                for lt in range(1, max_lead + 1)
            }
            export = {
                metric: np.array(
                    [
                        [
                            [item[metric] for item in comb_raw[lt][field]]
                            for field in config.data.out_variable
                        ]
                        for lt in range(1, max_lead + 1)
                    ]
                ).transpose(2, 0, 1)
                for metric in ("rmse", "mae", "pearson")
            }
            export["fields"] = np.asarray(list(config.data.out_variable))
            export["segments"] = np.array([n1, n2])
            with open(out_dir / "per_start.tmp", "wb") as dest:
                np.savez_compressed(dest, **export)
            os.replace(out_dir / "per_start.tmp", out_dir / "per_start.npz")
            comb_avg = average_raw_metrics(comb_raw, config.data.out_variable, max_lead)
            label = f"{config.evaluation.start_date} to {args.extra_start_date}+{args.extra_num_days}d"
            save_forecast_metrics(
                comb_avg,
                str(out_dir / "forecast_metrics_combined.txt"),
                config,
                label,
                n1 + n2,
            )
            print(f"Saved: {out_dir}/forecast_metrics_combined.txt")
        print(f"\nAll outputs in {out_dir}/")
    except Exception as exc:
        import traceback

        print(f"\n[FATAL] {exc}")
        traceback.print_exc()
        raise
    finally:
        cleanup_logging(tee)


if __name__ == "__main__":
    main()
