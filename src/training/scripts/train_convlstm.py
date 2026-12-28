import os
import sys
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.optim.lr_scheduler import ReduceLROnPlateau
from tqdm import tqdm

sys.path.append(str(Path(__file__).parent.parent.parent))
from configmypy import ArgparseConfig, ConfigPipeline, YamlConfig
from data_pipeline.loaders.data_loader import load_and_prepare_data
from models.architectures.convlstm import ConvLSTMNet
from training.utils.experiment_logger import (
    TeeLogger,
    cleanup_logging,
    get_model_filename,
    log_experiment,
    setup_logging,
)


def build_model(config) -> ConvLSTMNet:
    """Instantiate ConvLSTMNet from config.

    Args:
        config: Configuration namespace with a ``convlstm`` sub-namespace.

    Returns:
        ConvLSTMNet: Model ready for training.

    Example:
        >>> model = build_model(config)
        >>> sum(p.numel() for p in model.parameters())
        8300165
    """
    c = config.convlstm
    return ConvLSTMNet(
        in_channels=c.in_channels,
        hidden_channels=c.hidden_channels,
        num_layers=c.num_layers,
        out_channels=c.out_channels,
        kernel_size=c.kernel_size,
    )


import sys, random, csv, math
from pathlib import Path

c = ConfigPipeline(
    [
        YamlConfig(
            "./convlstm_bob_e02.yaml", config_name="default", config_folder="config/"
        ),
        YamlConfig(config_folder="config/"),
    ]
).read_conf()
assert (
    c.name == "ConvLSTM_BoB_Surf_E02"
    and c.data.validate_year == 2019
    and (c.opt.epochs == 200)
)
assert c.train.loss == "MAE"
random.seed(c.seed)
np.random.seed(c.seed)
torch.manual_seed(c.seed)
check = "--check" in sys.argv
device = torch.device("cpu" if check else "cuda:0")
train, val, _, mask = load_and_prepare_data(c)
for loader, end in [(train, "2018-12-31"), (val, "2019-12-31")]:
    d = loader.dataset
    ocean = d.data_ocean.time.values.astype("datetime64[D]")
    atm = d.data_atm.time.values.astype("datetime64[D]")
    i = np.array(d.indices_ocean)
    j = np.array(d.indices_atm)
    assert (
        np.array_equal(ocean[i], atm[j])
        and np.array_equal(ocean[i] + 1, atm[j + 1])
        and np.array_equal(ocean[i] + 1, ocean[i + 1])
    )
    print("Before filtering, final target", ocean[i[-1] + 1])
    keep = ocean[i + 1] <= np.datetime64(end)
    d.indices_ocean = i[keep].tolist()
    d.indices_atm = j[keep].tolist()
    print("Retained targets", ocean[i[keep][0] + 1], ocean[i[keep][-1] + 1], len(d))
    assert str(ocean[i[keep][-1] + 1]) == end
mask = mask.to(device)
model = build_model(c).to(device)
opt = torch.optim.AdamW(
    model.parameters(), lr=float(c.opt.lr), weight_decay=float(c.opt.weight_decay)
)
sched = torch.optim.lr_scheduler.ReduceLROnPlateau(
    opt, patience=int(c.opt.patience), factor=float(c.opt.gamma)
)
out = Path(c.results.model_dir)
out.mkdir(exist_ok=True, parents=True)
last = out / "latest_mae.pt"
best = out / (c.name + ".pth")


def save(x, path):
    tmp = path.with_suffix(".tmp")
    torch.save(x, tmp)
    tmp.replace(path)


def objective(pred, y):
    return torch.nn.functional.l1_loss(pred, y)


if check:
    for loader in (train, val):
        x, y = next(iter(loader))
        print(len(loader.dataset), x.shape, y.shape, mask.shape)
        for a in [x[:, 6:], y, mask]:
            assert torch.isfinite(a).all() and a.abs().sum() > 0
        with torch.no_grad():
            pred, _ = model(x[:1, :, :16, :16], hidden_state=None)
            assert pred.shape == y[:1, :, :16, :16].shape and torch.isfinite(pred).all()
    from training.trainer import Trainer
    from types import SimpleNamespace

    afno = ConfigPipeline(
        [
            YamlConfig(
                "afno_bob_surf_e14.yaml", config_name="default", config_folder="config"
            ),
            YamlConfig(config_folder="config"),
        ]
    ).read_conf()
    obj = SimpleNamespace(n_atm=afno.data.atm_chs, var_weight=None)
    a = torch.randn_like(y[:1], requires_grad=True)
    reference = torch.nn.L1Loss()(*Trainer._apply_mask_and_weights(obj, a, y[:1], mask))
    actual = objective(a, y[:1])
    assert torch.equal(reference, actual) and torch.equal(
        torch.autograd.grad(actual, a)[0], torch.autograd.grad(reference, a)[0]
    )
    print("Full-grid MAE and gradient equal to neural operator trainer", actual.item())
    print("E02 data and forward check passed")
    sys.exit()
history = []
lowest = math.inf
if last.exists():
    state = torch.load(last, map_location="cpu", weights_only=True)
    model.load_state_dict(state["model"])
    opt.load_state_dict(state["opt"])
    sched.load_state_dict(state["sched"])
    history = state["history"]
    lowest = min((item[2] for item in history))
    torch.set_rng_state(state["rng"])
    print("Resuming after epoch", len(history))


def epoch(loader, training):
    model.train(training)
    total = 0.0
    count = 0
    with torch.set_grad_enabled(training):
        for x, y in loader:
            x = x.to(device)
            y = y.to(device)
            if training:
                opt.zero_grad()
            pred, _ = model(x, hidden_state=None)
            loss = objective(pred, y)
            if training:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(), 1.0, error_if_nonfinite=True
                )
                opt.step()
            total += loss.item() * len(x)
            count += len(x)
    assert math.isfinite(total)
    return total / count


for n in range(len(history) + 1, c.opt.epochs + 1):
    tl = epoch(train, True)
    vl = epoch(val, False)
    history.append((n, tl, vl, float(opt.param_groups[0]["lr"])))
    print(history[-1])
    sched.step(vl)
    if vl < lowest:
        lowest = vl
        save(dict(model_state_dict=model.state_dict(), epoch=n, val_loss=vl), best)
    save(
        dict(
            model=model.state_dict(),
            opt=opt.state_dict(),
            sched=sched.state_dict(),
            history=history,
            rng=torch.get_rng_state(),
        ),
        last,
    )
    with open(out / "losses.tmp", "w") as h:
        w = csv.writer(h)
        w.writerow(["epoch", "train_mae", "validation_mae", "lr"])
        w.writerows(history)
    (out / "losses.tmp").replace(out / "losses.csv")
print("Best epoch and validation MAE", min(history, key=lambda x: x[2]))
