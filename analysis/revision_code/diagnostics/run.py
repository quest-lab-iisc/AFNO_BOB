from base import *
import importlib, sys, time
from torch.nn.functional import interpolate

W = Path(os.environ["W"])
C = W / "cache"
dev = "cuda:0"
tic = time.time()


def resize(x, n):
    return interpolate(x, size=n, mode="bilinear", align_corners=False)


def info(*x):
    print(round(time.time() - tic, 1), *x, flush=True)


geo = np.load(W / "coordinates.npz")
d = torch.tensor(geo["dist"], device=dev)
wet = torch.tensor(geo["mask"], device=dev)
M = (
    torch.stack(
        [wet]
        + [
            wet & (d <= a if coast else d > a)
            for a in (50, 100, 150)
            for coast in [True, False]
        ]
    )
    .double()
    .flatten(1)
    .T.contiguous()
)
land = resize(wet[None, None].float(), (224, 224)) < 0.5
offset = torch.tensor(
    np.stack(
        [
            means[v].squeeze() if v in ["thetao", "so"] else np.zeros((229, 265))
            for v in OCEAN_VARS
        ]
    ),
    dtype=torch.float64,
    device=dev,
)


def getmodel(code):
    if code == "P":
        return
    if code in ("L1", "L2"):
        code = "AFNO14"
    arch, ex = code[:-2], code[-2:]
    f = f"results/models/{arch}_BoB_Surf_E{ex}.pth"
    cfg1 = ConfigPipeline(
        [
            YamlConfig(
                f"{arch.lower()}_bob_surf_e{ex}.yaml",
                config_name="default",
                config_folder="config",
            ),
            YamlConfig(config_folder="config"),
        ]
    ).read_conf()
    assert list(cfg1.data.out_variable) == OCEAN_VARS
    if arch == "AFNO":
        model = AFNONet(cfg1)
        model.load_state_dict(torch.load(f, map_location="cpu", weights_only=True))
        return model.to(dev).eval()
    return importlib.import_module("inference.run_metrics_" + arch.lower()).load_model(
        cfg1, f, torch.device(dev)
    )


def metrics(p, y, broad):
    valid = torch.isfinite(p) & torch.isfinite(y)
    x = p.masked_fill(~valid, 0)
    t = y.masked_fill(~valid, 0)
    reg = M if broad else M[:, :1]

    def total(z):
        return z.flatten(2) @ reg

    n = total(valid.double())

    def avg(z):
        return total(z) / n

    e = x - t
    mx = avg(x)
    my = avg(t)
    sx = (avg(x * x) - mx * mx).clamp(min=0).sqrt()
    sy = (avg(t * t) - my * my).clamp(min=0).sqrt()
    cor = (avg(x * t) - mx * my) / (sx * sy)
    out = torch.stack([avg(e * e).sqrt(), avg(abs(e)), avg(e), cor, sx, sy, n], -1)
    return out, e, valid


def cache(y, v):
    return torch.tensor(np.load(C / f"{y}_{v}.npy", mmap_mode="r"), device=dev)


@torch.inference_mode()
def evaluate(model, code, y, n, bs):
    path = W / f"{code}_{y}.npz"
    if path.exists():
        return
    broad = code in ("P", "AFNO14", "L1", "L2")
    truth = torch.stack([cache(y, v) for v in OCEAN_VARS], 1)
    if code != "P":
        O = cache(y, "O")
        A = cache(y, "A")
    if broad:
        sums = torch.zeros((9, 5, 229, 265), dtype=torch.float64, device=dev)
        counts = torch.zeros_like(sums)
    vals = []
    for i in range(0, n, bs):
        b = min(bs, n - i)
        if code != "P":
            x = init = O[i : i + b]
        steps = []
        for k in range(9):
            if code == "P":
                p = truth[i : i + b]
            else:
                if k and code in ("L1", "L2"):
                    z = (
                        init
                        if code == "L2"
                        else x.masked_fill(land, 0).sum((2, 3), keepdim=True)
                        / (~land).sum()
                    )
                    x = torch.where(land, z, x)
                x = model(torch.cat((A[i + k + 1 : i + k + 1 + b], x), 1))
                p = resize(x, (229, 265)).double() + offset
            target = truth[i + k + 1 : i + k + 1 + b]
            if not broad:
                p = p[:, 4:]
                target = target[:, 4:]
            s, e, m = metrics(p, target, broad)
            steps.append(s)
            if broad:
                sums[k] += (e * e).sum(0)
                counts[k] += m.sum(0)
        vals.append(torch.stack(steps, 1).cpu().numpy())
        assert np.isfinite(vals[-1]).all()
        if not i or (i // bs) % 25 == 0:
            info(code, y, i + b, "of", n)
    a = np.concatenate(vals)
    if code not in ("P", "L1", "L2"):
        f = (
            Path("results")
            / (code[:-2] + "_BoB_Surf_E" + code[-2:])
            / "rmse_histograms.npz"
        )
        with np.load(f) as q:
            j = 0 if y == 2020 else 357
            ref = np.stack([q[f"rmse_zos_{k}"][j : j + n] for k in [1, 3, 5, 7, 9]], 1)
            err = abs(a[:, ::2, -1, 0, 0] - ref)
            info("SSH archive vs replay", code, err.mean(), err.max())
            assert np.isfinite(err).all() and err.mean() < 1e-4
    if code in ("L1", "L2"):
        baseline = np.load(W / f"AFNO14_{y}.npz")["a"]
        np.testing.assert_allclose(a[:, 0], baseline[:, 0], rtol=1e-5, atol=1e-6)
    data = dict(a=a)
    if broad:
        data.update(
            sums=sums.cpu().numpy(), counts=counts.cpu().numpy().astype("int16")
        )
    with open(path.with_suffix(".tmp"), "wb") as f:
        np.savez(f, **data)
    path.with_suffix(".tmp").replace(path)
    info("saved", path, a.shape)


if __name__ == "__main__":
    for code in sys.argv[1:]:
        model = getmodel(code)
        for y, n in [(2020, 357), (2021, 1703)]:
            evaluate(model, code, y, n, int(os.getenv("BS", 12)))
        del model
        torch.cuda.empty_cache()
