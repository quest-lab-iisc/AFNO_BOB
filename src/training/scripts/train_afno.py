import torch
import torch.nn as nn
import numpy as np
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).parent.parent.parent))
from configmypy import ConfigPipeline, YamlConfig, ArgparseConfig
from models.architectures.afno.afnonet import AFNONet
from data_pipeline.loaders.data_loader import load_and_prepare_data
from training.trainer import Trainer
from training.utils.experiment_logger import (
    log_experiment,
    setup_logging,
    cleanup_logging,
)


def main():
    """Main training function"""
    print("=== Loading Configuration ===")
    config_name = "default"
    import argparse as _ap, sys as _sys

    _pre = _ap.ArgumentParser(add_help=False)
    _pre.add_argument("--config_file", default=None)
    _known, _ = _pre.parse_known_args(_sys.argv[1:])
    _exp_yaml = _known.config_file or "afno_bob_surf_e13.yaml"
    pipe = ConfigPipeline(
        [
            YamlConfig(
                f"./{_exp_yaml}", config_name="default", config_folder="config/"
            ),
            ArgparseConfig(infer_types=True, config_name="default", config_file=None),
        ]
    )
    config = pipe.read_conf()
    print("\n=== Setting Up Logging ===")
    tee_logger = setup_logging(config)
    print("\n=== Setting Random Seeds ===")
    np.random.seed(config.seed)
    torch.manual_seed(config.seed)
    torch.backends.cudnn.deterministic = True
    torch.cuda.manual_seed_all(config.seed)
    print("\n=== Logging Experiment Configuration ===")
    log_experiment(config)
    try:
        if config.wb:
            import wandb

            name = f"AFNO_BOB_train_{config.data.train_years[0]}-{config.data.train_years[1]}_val_{config.data.validate_year}_test_{config.data.test_years}_lr_{config.opt.lr}"
            wandb.init(project="AFNO for Bay of Bengal", name=name, config=config)
        print("\n=== Loading Data ===")
        train_data_loader, val_data_loader, test_dataloader, mask = (
            load_and_prepare_data(config)
        )
        print("\n=== Initializing Model ===")
        model = AFNONet(config)
        model = model.to(config.device)
        total_params = sum(
            (param.numel() for param in model.parameters() if param.requires_grad)
        )
        print(f"Total trainable parameters: {total_params:,}")
        try:
            from fvcore.nn import FlopCountAnalysis
            import time

            input_tensor = torch.randn(1, config.data.in_chs, 224, 224).to(
                config.device
            )
            model.eval()
            flops = FlopCountAnalysis(model, input_tensor)
            total_flops = flops.total() / 1000000000.0
            print(f"Total GFLOPs: {total_flops:.2f}")
            _, _, H, W = input_tensor.shape
            num_grid_points = H * W
            flops_per_grid_point = total_flops / num_grid_points
            print(f"GFLOPs per grid point: {flops_per_grid_point:.6f}")
            for _ in range(10):
                _ = model(input_tensor)
            num_runs = 100
            if torch.cuda.is_available() and "cuda" in str(config.device):
                starter, ender = (
                    torch.cuda.Event(enable_timing=True),
                    torch.cuda.Event(enable_timing=True),
                )
                torch.cuda.synchronize()
                times = []
                for _ in range(num_runs):
                    starter.record()
                    _ = model(input_tensor)
                    ender.record()
                    torch.cuda.synchronize()
                    times.append(starter.elapsed_time(ender))
                avg_inference_time = sum(times) / len(times)
            else:
                times = []
                for _ in range(num_runs):
                    start = time.time()
                    _ = model(input_tensor)
                    end = time.time()
                    times.append((end - start) * 1000)
                avg_inference_time = sum(times) / len(times)
            print(f"Average inference time: {avg_inference_time:.3f} ms")
            print(
                f"Inference time per grid point: {avg_inference_time / num_grid_points:.6f} ms"
            )
        except ImportError:
            print("FLOPs computation skipped (fvcore not installed)")
        start_epoch = 0
        best_val_loss = float("inf")
        checkpoint_data = None
        if config.results.resume_checkpoint:
            checkpoint_path = config.results.resume_checkpoint
            if Path(checkpoint_path).exists():
                print(f"\n=== Loading Checkpoint: {checkpoint_path} ===")
                checkpoint_data = torch.load(
                    checkpoint_path, map_location=config.device, weights_only=False
                )
                start_epoch = checkpoint_data["epoch"] + 1
                best_val_loss = checkpoint_data.get("best_val_loss", float("inf"))
                print(f"Checkpoint loaded from epoch {checkpoint_data['epoch']}")
                print(f"Previous best validation loss: {best_val_loss:.6f}")
                additional_epochs = config.opt.epochs
                config.opt.epochs = start_epoch + additional_epochs
                print(
                    f"Will train for {additional_epochs} additional epochs (epochs {start_epoch} to {config.opt.epochs - 1})"
                )
            else:
                print(f"\n⚠ Warning: Checkpoint file not found at {checkpoint_path}")
                print("Starting training from scratch")
        print("\n=== Setting up Optimizer and Scheduler ===")
        optimizer = torch.optim.AdamW(
            model.parameters(), lr=config.opt.lr, weight_decay=config.opt.weight_decay
        )
        if config.opt.scheduler == "OneCycleLR":
            scheduler = torch.optim.lr_scheduler.OneCycleLR(
                optimizer,
                max_lr=config.opt.lr,
                steps_per_epoch=len(train_data_loader),
                epochs=config.opt.epochs,
            )
        elif config.opt.scheduler == "ReduceLROnPlateau":
            scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
                optimizer, mode="min"
            )
        elif config.opt.scheduler == "CosineAnnealingLR":
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer, T_max=config.opt.scheduler_T_max
            )
        elif config.opt.scheduler == "StepLR":
            scheduler = torch.optim.lr_scheduler.StepLR(
                optimizer, step_size=config.opt.step_size, gamma=config.opt.gamma
            )
        else:
            raise ValueError(f"Unknown scheduler: {config.opt.scheduler}")
        if checkpoint_data is not None:
            print(f"\n=== Restoring Model and Optimizer States ===")
            model.load_state_dict(checkpoint_data["model_state_dict"])
            optimizer.load_state_dict(checkpoint_data["optimizer_state_dict"])
            scheduler.load_state_dict(checkpoint_data["scheduler_state_dict"])
            print(f"Resuming training from epoch {start_epoch}")
        loss_fn = nn.L1Loss()
        trainer = Trainer(
            model=model,
            mask=mask,
            config=config,
            start_epoch=start_epoch,
            best_val_loss=best_val_loss,
        )
        if config.verbose:
            print("\n### MODEL ###\n", model)
            print("\n### OPTIMIZER ###\n", optimizer)
            print("\n### SCHEDULER ###\n", scheduler)
            print("\n### Beginning Training ###\n")
        trainer.train(
            train_data_loader=train_data_loader,
            val_data_loader=val_data_loader,
            loss_fn=loss_fn,
            optimizer=optimizer,
            scheduler=scheduler,
        )
        if config.wb:
            wandb.finish()
        print("\n=== Training Complete ===")
    finally:
        cleanup_logging(tee_logger)


if __name__ == "__main__":
    main()
