from inference.run_ensemble_inference_ic import *
import time

cfg = ConfigPipeline(
    [
        YamlConfig(
            "afno_bob_surf_e14.yaml", config_name="default", config_folder="config"
        ),
        YamlConfig(config_folder="config"),
    ]
).read_conf()
dev = torch.device("cuda:0")
torch.cuda.set_device(dev)
model = AFNONet(cfg)
model.load_state_dict(
    torch.load("results/models/AFNO_BoB_Surf_E14.pth", map_location="cpu")
)
model.to(dev).eval()
torch.manual_seed(42)
x = torch.randn(1, 11, 224, 224, device=dev, dtype=torch.float32)
print(
    torch.cuda.get_device_name(dev),
    torch.__version__,
    torch.backends.cuda.matmul.allow_tf32,
    torch.backends.cudnn.allow_tf32,
)
with torch.no_grad():
    for i in range(30):
        model(x)
    times = []
    for i in range(200):
        torch.cuda.synchronize(dev)
        t = time.perf_counter()
        y = model(x)
        torch.cuda.synchronize(dev)
        times.append(1000 * (time.perf_counter() - t))
print(np.percentile(times, [25, 50, 75]))
np.savetxt(Path(__file__).with_name("timing_ms.txt"), times)
