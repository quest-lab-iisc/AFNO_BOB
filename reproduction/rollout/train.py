"""Train one of the five short AFNO runs used to compare rollout length."""
import argparse
import sys
from pathlib import Path  # used by sys.path.append only

import numpy as np
import torch
import torch.nn as nn

sys.path.append(str(Path(__file__).parent.parent.parent))

from configmypy import ArgparseConfig, ConfigPipeline, YamlConfig
from data_pipeline.loaders.data_loader import load_and_prepare_data
from models.architectures.afno.afnonet import AFNONet
from training.trainer import Trainer
from training.utils.experiment_logger import (
    cleanup_logging,
    log_experiment,
    setup_logging,
)


class ValidationTransform:
    """Spatial support used for the five 15-epoch rollout runs only."""

    def __init__(self, transform, variables, rows):
        self.transform, self.variables, self.rows = transform, variables, rows

    def __call__(self, raw, mean, variable=None, **kwargs):
        x = self.transform(raw, mean, variable=variable, **kwargs)
        if variable in self.variables:
            x[:, :, -self.rows :, :] = 0
        return x


def main() -> None:
    """Parse args, load data, train AFNO with given rollout_steps, save results.

    Example:
        python reproduction/rollout/train.py --rollout_steps 3
    """
    # --- pre-parse our custom args, then strip them from sys.argv so
    #     ArgparseConfig (which is strict) never sees them ---
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--rollout_steps", type=int, default=3)
    pre.add_argument("--name", type=str, default=None)
    pre.add_argument("--config_file", type=str, default="config.yaml")
    known, remaining = pre.parse_known_args()

    rollout_steps = known.rollout_steps
    config_file = known.config_file
    default_name = f"AFNO_Ablation_rs{rollout_steps}"

    # Replace sys.argv so ConfigPipeline only sees remaining args
    sys.argv = [sys.argv[0]] + remaining

    pipe = ConfigPipeline(
        [
            YamlConfig(
                f"./{config_file}",
                config_name="default",
                config_folder="reproduction/rollout/",
            ),
            YamlConfig(config_folder="reproduction/rollout/"),
            ArgparseConfig(infer_types=True, config_name=None, config_file=None),
        ]
    )
    config = pipe.read_conf()

    # Apply name override: CLI --name > default ablation name
    if known.name:
        config.name = known.name
    else:
        config.name = default_name

    tee_logger = setup_logging(config)
    try:
        print(
            f"=== Rollout ablation: rollout_steps={rollout_steps}  "
            f"name={config.name}  epochs={config.opt.epochs} ==="
        )

        np.random.seed(config.seed)
        torch.manual_seed(config.seed)
        torch.backends.cudnn.deterministic = True
        torch.cuda.manual_seed_all(config.seed)

        log_experiment(config)

        print(f"\n=== Loading Data (k_steps={rollout_steps}) ===")
        train_loader, val_loader, _, mask = load_and_prepare_data(
            config, k_steps=rollout_steps
        )
        for loader in (train_loader, val_loader):
            ds = loader.dataset
            ds.transform = ValidationTransform(
                ds.transform, config.data.variable, config.data.north_mask_rows
            )
        print(f"  Train batches: {len(train_loader)}  Val batches: {len(val_loader)}")

        print("\n=== Initialising Model ===")
        device = torch.device(config.device if torch.cuda.is_available() else "cpu")
        model = AFNONet(config).to(device)
        n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f"  Trainable parameters: {n_params:,}")

        optimizer = torch.optim.AdamW(
            model.parameters(), lr=config.opt.lr, weight_decay=config.opt.weight_decay
        )
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min")
        loss_fn = nn.L1Loss()

        trainer = Trainer(
            model=model,
            mask=mask,
            config=config,
            rollout_steps=rollout_steps,
        )

        print(
            f"\n=== Training (rollout_steps={rollout_steps}, "
            f"epochs={config.opt.epochs}) ===\n"
        )
        trainer.train(train_loader, val_loader, loss_fn, optimizer, scheduler)

    except Exception as exc:
        import traceback

        print(f"\n[FATAL] {exc}")
        traceback.print_exc()
        raise
    finally:
        cleanup_logging(tee_logger)


if __name__ == "__main__":
    main()
