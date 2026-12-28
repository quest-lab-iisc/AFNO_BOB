import argparse
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).parent.parent.parent))
from configmypy import ConfigPipeline, YamlConfig, ArgparseConfig
from neuralop.models import UNO
from data_pipeline.loaders.data_loader import load_and_prepare_data
from training.trainer import Trainer
from training.utils.experiment_logger import (
    log_experiment,
    setup_logging,
    cleanup_logging,
)


class UNOWrapper(nn.Module):
    """
    Wrapper around neuralop UNO to match the interface expected by the training pipeline.

    UNO (U-shaped Neural Operator) uses a U-Net architecture with Fourier layers,
    providing multi-scale processing with horizontal skip connections.

    The wrapper handles input/output channel mapping and ensures compatibility with
    the existing data pipeline and trainer.
    """

    def __init__(self, config):
        super().__init__()
        hidden_channels = config.uno.hidden_channels
        lifting_channels = config.uno.lifting_channels
        projection_channels = config.uno.projection_channels
        n_layers = config.uno.n_layers
        uno_out_channels = config.uno.uno_out_channels
        uno_n_modes = [tuple(modes) for modes in config.uno.uno_n_modes]
        uno_scalings = [list(scales) for scales in config.uno.uno_scalings]
        horizontal_skips_map = (
            dict(config.uno.horizontal_skips_map)
            if config.uno.horizontal_skips_map
            else None
        )
        if config.uno.non_linearity == "gelu":
            non_linearity = F.gelu
        elif config.uno.non_linearity == "relu":
            non_linearity = F.relu
        elif config.uno.non_linearity == "tanh":
            non_linearity = torch.tanh
        else:
            non_linearity = F.gelu
        self.uno = UNO(
            in_channels=config.data.in_chs,
            out_channels=config.data.out_chs,
            hidden_channels=hidden_channels,
            lifting_channels=lifting_channels,
            projection_channels=projection_channels,
            positional_embedding=config.uno.positional_embedding,
            n_layers=n_layers,
            uno_out_channels=uno_out_channels,
            uno_n_modes=uno_n_modes,
            uno_scalings=uno_scalings,
            horizontal_skips_map=horizontal_skips_map,
            channel_mlp_dropout=config.uno.channel_mlp_dropout,
            channel_mlp_expansion=config.uno.channel_mlp_expansion,
            non_linearity=non_linearity,
            norm=config.uno.norm,
            preactivation=config.uno.preactivation,
            fno_skip=config.uno.fno_skip,
            horizontal_skip=config.uno.horizontal_skip,
            channel_mlp_skip=config.uno.channel_mlp_skip,
            separable=config.uno.separable,
            factorization=config.uno.factorization,
            rank=config.uno.rank,
            domain_padding=config.uno.domain_padding,
        )
        self.in_channels = config.data.in_chs
        self.out_channels = config.data.out_chs
        self.n_layers = n_layers
        self.uno_out_channels = uno_out_channels

    def forward(self, x):
        """
        Forward pass through UNO.

        Args:
            x: Input tensor of shape (batch, in_channels, height, width)

        Returns:
            Output tensor of shape (batch, out_channels, height, width)
        """
        return self.uno(x)


def main():
    """Main training function"""
    print("=== Loading Configuration ===")
    _pre = argparse.ArgumentParser(add_help=False)
    _pre.add_argument("--config_file", default=None)
    _known, _ = _pre.parse_known_args()
    _exp_yaml = _known.config_file or "uno_bob_surf_e03.yaml"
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
    log_experiment(config, csv_filename="runtable_UNO.csv")
    try:
        if config.wb:
            import wandb

            name = f"UNO_BOB_train_{config.data.train_years[0]}-{config.data.train_years[1]}_val_{config.data.validate_year}_test_{config.data.test_years}_lr_{config.opt.lr}"
            wandb.init(project="UNO for Bay of Bengal", name=name, config=config)
        print("\n=== Loading Data ===")
        train_data_loader, val_data_loader, test_dataloader, mask = (
            load_and_prepare_data(config)
        )
        print("\n=== Initializing UNO Model ===")
        model = UNOWrapper(config)
        model = model.to(config.device)
        total_params = sum(
            (param.numel() for param in model.parameters() if param.requires_grad)
        )
        print(f"Total trainable parameters: {total_params:,}")
        print(f"Number of layers: {config.uno.n_layers}")
        print(f"Layer output channels: {config.uno.uno_out_channels}")
        print(f"Layer Fourier modes: {config.uno.uno_n_modes}")
        print(f"Layer scalings: {config.uno.uno_scalings}")
        try:
            import time

            print("\n=== Model Complexity Analysis ===")
            H, W = (config.data.img_size[0], config.data.img_size[1])
            num_grid_points = H * W
            hidden_channels = config.uno.hidden_channels
            lifting_channels = config.uno.lifting_channels
            projection_channels = config.uno.projection_channels
            n_layers = config.uno.n_layers
            in_channels = config.data.in_chs
            out_channels = config.data.out_chs
            uno_out_channels = config.uno.uno_out_channels
            uno_n_modes = config.uno.uno_n_modes
            uno_scalings = config.uno.uno_scalings
            lifting_flops = H * W * in_channels * lifting_channels * 2
            uno_layer_flops = 0
            current_h, current_w = (H, W)
            for i in range(n_layers):
                scale_h, scale_w = uno_scalings[i]
                current_h = int(current_h * scale_h)
                current_w = int(current_w * scale_w)
                current_grid_points = current_h * current_w
                n_modes_h, n_modes_w = uno_n_modes[i]
                out_ch = uno_out_channels[i]
                layer_flops = (
                    10 * current_grid_points * np.log2(current_grid_points) * out_ch
                    + n_modes_h * n_modes_w * out_ch * out_ch * 2
                    + current_grid_points * out_ch * out_ch * 2
                    + current_grid_points * out_ch
                )
                uno_layer_flops += layer_flops
            projection_flops = H * W * projection_channels * out_channels * 2
            total_flops = lifting_flops + uno_layer_flops + projection_flops
            gflops = total_flops / 1000000000.0
            print(f"\n--- Theoretical FLOPs Breakdown (UNO multi-scale) ---")
            print(f"Lifting layer:     {lifting_flops / 1000000000.0:>8.2f} GFLOPs")
            print(
                f"UNO layers (x{n_layers}):   {uno_layer_flops / 1000000000.0:>8.2f} GFLOPs"
            )
            print(f"Projection layer:  {projection_flops / 1000000000.0:>8.2f} GFLOPs")
            print(f"{'=' * 40}")
            print(f"Total:             {gflops:>8.2f} GFLOPs")
            print(f"Per grid point:    {total_flops / num_grid_points:>8.2f} FLOPs")
            print(
                f"\nNote: UNO uses multi-scale processing with U-Net skip connections"
            )
            print(f"\n--- Inference Time Measurement ---")
            model.eval()
            input_tensor = torch.randn(1, in_channels, H, W).to(config.device)
            print("Warming up (10 runs)...")
            with torch.no_grad():
                for _ in range(10):
                    _ = model(input_tensor)
            num_runs = 100
            print(f"Measuring inference time ({num_runs} runs)...")
            if torch.cuda.is_available() and "cuda" in str(config.device):
                torch.cuda.synchronize()
                start_events = [
                    torch.cuda.Event(enable_timing=True) for _ in range(num_runs)
                ]
                end_events = [
                    torch.cuda.Event(enable_timing=True) for _ in range(num_runs)
                ]
                with torch.no_grad():
                    for i in range(num_runs):
                        start_events[i].record()
                        _ = model(input_tensor)
                        end_events[i].record()
                torch.cuda.synchronize()
                times = [s.elapsed_time(e) for s, e in zip(start_events, end_events)]
            else:
                times = []
                with torch.no_grad():
                    for _ in range(num_runs):
                        start = time.perf_counter()
                        _ = model(input_tensor)
                        end = time.perf_counter()
                        times.append((end - start) * 1000)
            avg_time = np.mean(times)
            std_time = np.std(times)
            min_time = np.min(times)
            max_time = np.max(times)
            print(f"\nInference time:        {avg_time:>8.3f} ± {std_time:.3f} ms")
            print(f"Min/Max time:          {min_time:>8.3f} / {max_time:.3f} ms")
            print(
                f"Time per grid point:   {avg_time / num_grid_points * 1000:>8.3f} μs"
            )
            print(f"Throughput:            {1000 / avg_time:>8.2f} FPS")
            if avg_time > 0:
                achieved_gflops = gflops / (avg_time / 1000)
                print(f"Achieved performance:  {achieved_gflops:>8.2f} GFLOP/s")
            print(f"{'=' * 40}\n")
            model.train()
        except Exception as e:
            print(f"⚠ Performance analysis failed: {e}")
            import traceback

            traceback.print_exc()
            model.train()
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
