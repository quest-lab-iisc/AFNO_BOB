import torch
import pickle
import torch.nn as nn
import numpy as np
from configmypy import ConfigPipeline, YamlConfig, ArgparseConfig
from model.afno.afnonet import afnonet
from dataset.preprocessing_afno import load_and_prepare_data
from train.train_afno import Trainer
import wandb

config_name = "default"
pipe = ConfigPipeline(
    [
        YamlConfig("./temp_afno.yaml", config_name="default", config_folder="cfg/"),
        ArgparseConfig(infer_types=True, config_name=None, config_file=None),
        YamlConfig(config_folder="cfg/"),
    ]
)
config = pipe.read_conf()
np.random.seed(config.seed)
torch.manual_seed(config.seed)
torch.backends.cudnn.deterministic = True
torch.cuda.manual_seed_all(config.seed)
train_data_loader, val_data_loader, test_dataloader, mask = load_and_prepare_data(
    config
)
model = afnonet(config)
model = model.to(config.device)
total_params = sum(
    (param.numel() for param in model.parameters() if param.requires_grad)
)
print("Total Number of trainable parameters : ", total_params)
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
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min")
elif config.opt.scheduler == "CosineAnnealingLR":
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=config.opt.scheduler_T_max
    )
elif config.opt.scheduler == "StepLR":
    scheduler = torch.optim.lr_scheduler.StepLR(
        optimizer, step_size=config.opt.step_size, gamma=config.opt.gamma
    )
else:
    raise ValueError(f"Got scheduler={config.opt.scheduler}")
mse = nn.L1Loss()
trainer = Trainer(model=model, mask=mask, config=config)
if config.verbose:
    print("\n### MODEL ###\n", print(model))
    print("\n### OPTIMIZER ###\n", optimizer)
    print("\n### SCHEDULAR ###\n", scheduler)
    print("\n### LOSSES ###\n")
    print("\n### Beginning Training ...\n")
trainer.train(
    train_data_loader=train_data_loader,
    val_data_loader=val_data_loader,
    mse=mse,
    optimizer=optimizer,
    scheduler=scheduler,
)
if config.wb:
    wandb.finish()
