import argparse
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).parent.parent.parent))
from configmypy import ConfigPipeline, YamlConfig, ArgparseConfig
from neuralop.models import TFNO
from data_pipeline.loaders.data_loader import load_and_prepare_data
from training.trainer import Trainer, restore_operator_weights
from training.utils.experiment_logger import (
    log_experiment,
    setup_logging,
    cleanup_logging,
)


class TFNOWrapper(nn.Module):
    """
    Wrapper around neuralop TFNO to match the interface expected by the training pipeline.

    TFNO (Tensorized FNO) uses Tucker factorization to reduce the number of parameters
    while maintaining performance. It's essentially an FNO with factorization='Tucker'
    and a specified rank (default 0.1 = 10% of dense FNO parameters).

    The wrapper handles input/output channel mapping and ensures compatibility with
    the existing data pipeline and trainer.
    """

    def __init__(self, config):
        super().__init__()
        n_modes = tuple(config.tfno.n_modes)
        hidden_channels = config.tfno.hidden_channels
        lifting_channel_ratio = config.tfno.lifting_channel_ratio
        projection_channel_ratio = config.tfno.projection_channel_ratio
        n_layers = config.tfno.n_layers
        factorization = config.tfno.factorization
        rank = config.tfno.rank
        if config.tfno.non_linearity == "gelu":
            non_linearity = F.gelu
        elif config.tfno.non_linearity == "relu":
            non_linearity = F.relu
        elif config.tfno.non_linearity == "tanh":
            non_linearity = torch.tanh
        else:
            non_linearity = F.gelu
        self.tfno = TFNO(
            n_modes=n_modes,
            in_channels=config.data.in_chs,
            out_channels=config.data.out_chs,
            hidden_channels=hidden_channels,
            lifting_channel_ratio=lifting_channel_ratio,
            projection_channel_ratio=projection_channel_ratio,
            n_layers=n_layers,
            factorization=factorization,
            rank=rank,
            non_linearity=non_linearity,
            use_channel_mlp=config.tfno.use_channel_mlp,
            channel_mlp_expansion=config.tfno.channel_mlp_expansion,
            channel_mlp_dropout=config.tfno.channel_mlp_dropout,
            channel_mlp_skip=config.tfno.channel_mlp_skip,
            fno_skip=config.tfno.fno_skip,
            positional_embedding=config.tfno.positional_embedding,
            norm=config.tfno.norm,
        )
        self.in_channels = config.data.in_chs
        self.out_channels = config.data.out_chs
        self.rank = rank
        self.factorization = factorization

    def forward(self, x):
        """
        Forward pass through TFNO.

        Args:
            x: Input tensor of shape (batch, in_channels, height, width)

        Returns:
            Output tensor of shape (batch, out_channels, height, width)
        """
        return self.tfno(x)


def main():
    """Main training function"""
    print("=== Loading Configuration ===")
    _pre = argparse.ArgumentParser(add_help=False)
    _pre.add_argument("--config_file", default=None)
    _known, _ = _pre.parse_known_args()
    _exp_yaml = _known.config_file or "tfno_bob_surf_e03.yaml"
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
    log_experiment(config, csv_filename="runtable_TFNO.csv")
    try:
        if config.wb:
            import wandb

            name = f"TFNO_BOB_train_{config.data.train_years[0]}-{config.data.train_years[1]}_val_{config.data.validate_year}_test_{config.data.test_years}_lr_{config.opt.lr}_rank_{config.tfno.rank}"
            wandb.init(project="TFNO for Bay of Bengal", name=name, config=config)
        print("\n=== Loading Data ===")
        train_data_loader, val_data_loader, test_dataloader, mask = (
            load_and_prepare_data(config)
        )
        print("\n=== Initializing TFNO Model ===")
        model = TFNOWrapper(config)
        model = model.to(config.device)
        total_params = sum(
            (param.numel() for param in model.parameters() if param.requires_grad)
        )
        print(f"Total trainable parameters: {total_params:,}")
        print(f"Factorization method: {config.tfno.factorization}")
        print(
            f"Factorization rank: {config.tfno.rank} (approx. {config.tfno.rank * 100:.0f}% of dense FNO)"
        )
        try:
            import time

            print("\n=== Model Complexity Analysis ===")
            H, W = (config.data.img_size[0], config.data.img_size[1])
            num_grid_points = H * W
            n_modes = config.tfno.n_modes[0]
            hidden_channels = config.tfno.hidden_channels
            n_layers = config.tfno.n_layers
            in_channels = config.data.in_chs
            out_channels = config.data.out_chs
            rank = config.tfno.rank
            lifting_flops = H * W * in_channels * hidden_channels * 2
            factorization_efficiency = rank
            fno_layer_flops = n_layers * (
                10 * H * W * np.log2(H * W) * hidden_channels
                + n_modes
                * n_modes
                * hidden_channels
                * hidden_channels
                * 2
                * factorization_efficiency
                + H * W * hidden_channels * hidden_channels * 2
                + H * W * hidden_channels
            )
            projection_flops = H * W * hidden_channels * out_channels * 2
            total_flops = lifting_flops + fno_layer_flops + projection_flops
            gflops = total_flops / 1000000000.0
            print(f"\n--- Theoretical FLOPs Breakdown (with Tucker factorization) ---")
            print(f"Lifting layer:     {lifting_flops / 1000000000.0:>8.2f} GFLOPs")
            print(
                f"TFNO layers (x{n_layers}):  {fno_layer_flops / 1000000000.0:>8.2f} GFLOPs (rank={rank})"
            )
            print(f"Projection layer:  {projection_flops / 1000000000.0:>8.2f} GFLOPs")
            print(f"{'=' * 40}")
            print(f"Total:             {gflops:>8.2f} GFLOPs")
            print(f"Per grid point:    {total_flops / num_grid_points:>8.2f} FLOPs")
            print(
                f"\nNote: Tucker factorization reduces computational cost by ~{(1 - rank) * 100:.0f}%"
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
            restore_operator_weights(model, checkpoint_data["model_state_dict"])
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
