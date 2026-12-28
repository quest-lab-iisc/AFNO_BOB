import argparse
import sys
from datetime import datetime, timedelta
from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import numpy as np
import torch
import xarray as xr
from scipy import signal
from scipy.stats import pearsonr
from scipy.interpolate import griddata
from scipy.ndimage import gaussian_filter

sys.path.append(str(Path(__file__).parent.parent))
from configmypy import ConfigPipeline, YamlConfig
from inference.run_metrics import (
    load_model,
    date_to_day_index,
    run_autoregressive_forecast,
    postprocess_forecasts,
    load_ground_truth_batch,
)
from inference.utils import postprocess_ocean_variable

G = 9.81
OMEGA = 7.2921e-05


def make_grid(n_lat, n_lon, lat_min=4.0, lat_max=23.0, lon_min=77.0, lon_max=99.0):
    lat1d = np.linspace(lat_min, lat_max, n_lat)
    lon1d = np.linspace(lon_min, lon_max, n_lon)
    lon2d, lat2d = np.meshgrid(lon1d, lat1d)
    dlat = (lat_max - lat_min) / (n_lat - 1)
    dlon = (lon_max - lon_min) / (n_lon - 1)
    dy_m = dlat * 111000.0 * np.ones_like(lat2d)
    dx_m = dlon * 111000.0 * np.cos(np.deg2rad(lat2d))
    return (lat2d, lon2d, dy_m, dx_m)


def coriolis(lat2d):
    """Compute the Coriolis parameter f = 2Ω sin(φ).

    Args:
        lat2d (np.ndarray): 2-D latitude array in degrees.

    Returns:
        np.ndarray: Coriolis parameter in rad s⁻¹, same shape as lat2d.

    Example:
        >>> f = coriolis(lat2d)
    """
    return 2.0 * OMEGA * np.sin(np.deg2rad(lat2d))


def geostrophic_currents(ssh, dy_m, dx_m, f):
    """Compute geostrophic surface currents from SSH via centred finite differences.

    u_g = -(g/f) ∂η/∂y
    v_g =  (g/f) ∂η/∂x

    Interior points only; boundary rows/columns are set to NaN.

    Args:
        ssh (np.ndarray): SSH field (m), shape (H, W).
        dy_m (np.ndarray): Grid spacing in y (m), shape (H, W).
        dx_m (np.ndarray): Grid spacing in x (m), shape (H, W).
        f (np.ndarray): Coriolis parameter (rad s⁻¹), shape (H, W).

    Returns:
        tuple: (ug, vg) each shape (H, W), in m s⁻¹.  Boundary = NaN.

    Example:
        >>> ug, vg = geostrophic_currents(ssh, dy_m, dx_m, f)
    """
    H, W = ssh.shape
    ug = np.full_like(ssh, np.nan)
    vg = np.full_like(ssh, np.nan)
    deta_dy = (ssh[2:, 1:-1] - ssh[:-2, 1:-1]) / (2.0 * dy_m[1:-1, 1:-1])
    deta_dx = (ssh[1:-1, 2:] - ssh[1:-1, :-2]) / (2.0 * dx_m[1:-1, 1:-1])
    f_int = f[1:-1, 1:-1]
    safe = np.abs(f_int) > 1e-10
    ug[1:-1, 1:-1] = np.where(safe, -(G / f_int) * deta_dy, np.nan)
    vg[1:-1, 1:-1] = np.where(safe, G / f_int * deta_dx, np.nan)
    return (ug, vg)


def gradient_magnitude(field):
    """Compute the horizontal gradient magnitude of a 2-D scalar field.

    Args:
        field (np.ndarray): 2-D scalar field, shape (H, W).

    Returns:
        np.ndarray: |∇field|, shape (H, W).

    Example:
        >>> mag = gradient_magnitude(np.where(land_mask, np.nan, sst))
    """
    gy, gx = np.gradient(field)
    _, _, dy, dx = make_grid(*field.shape)
    gy, gx = (gy * 1000 / dy, gx * 1000 / dx)
    return np.sqrt(gx**2 + gy**2)


def power_spectrum_1d(field, dx=1.0):
    """Compute the azimuthally-averaged 2-D power spectral density of a 2-D field.

    Applies a 2-D Hann window before FFT to reduce spectral leakage.

    Args:
        field (np.ndarray): 2-D real-valued field, shape (H, W).
        dx (float): Isotropic grid spacing in km (default 1.0).

    Returns:
        tuple: (k_km, psd) — wavenumber array (cycles per km) and
               radially-averaged PSD (units²·km), both 1-D.

    Example:
        >>> k, psd = power_spectrum_1d(sst_field, dx=10.0)
    """
    H, W = field.shape
    win = np.outer(np.hanning(H), np.hanning(W))
    f2d = np.fft.fftshift(np.fft.fft2(field * win))
    psd2d = np.abs(f2d) ** 2 / (H * W)
    kx = np.fft.fftshift(np.fft.fftfreq(W, d=dx))
    ky = np.fft.fftshift(np.fft.fftfreq(H, d=dx))
    KX, KY = np.meshgrid(kx, ky)
    K = np.sqrt(KX**2 + KY**2)
    k_bins = np.linspace(0, K.max(), min(H, W) // 2)
    psd_1d = np.zeros(len(k_bins) - 1)
    for i in range(len(k_bins) - 1):
        mask = (K >= k_bins[i]) & (K < k_bins[i + 1])
        if mask.any():
            psd_1d[i] = psd2d[mask].mean()
    k_centres = 0.5 * (k_bins[:-1] + k_bins[1:])
    return (k_centres, psd_1d)


def load_config_and_model(config_file, model_path, name, device_str):
    pipe = ConfigPipeline(
        [
            YamlConfig(
                f"./{config_file}", config_name="default", config_folder="config/"
            ),
            YamlConfig(config_folder="config/"),
        ]
    )
    config = pipe.read_conf()
    config.name = name
    config.device = device_str
    device = torch.device(device_str if torch.cuda.is_available() else "cpu")
    model = load_model(config, model_path, device)
    model.eval()
    return (config, model, device)


def forecast_at_lead(
    config, model, device, ocean_data, atm_data, date_str, lead_day, return_raw=False
):
    import torch.nn.functional as _F

    ref_date = config.evaluation.reference_date
    idx = date_to_day_index(date_str, ref_date)
    fc, md = run_autoregressive_forecast(
        config, model, idx, lead_day, device, ocean_data, atm_data
    )
    if return_raw:
        pp_raw = {}
        for v in config.data.out_variable:
            raw = fc[lead_day][v]
            if md[v] is not None:
                mean_t = torch.tensor(md[v]).unsqueeze(0).float()
                if mean_t.dim() == 3:
                    mean_t = mean_t.unsqueeze(0)
                mean_224 = (
                    _F.interpolate(
                        mean_t, size=(224, 224), mode="bilinear", align_corners=False
                    )
                    .squeeze()
                    .numpy()
                )
                pp_raw[v] = raw + mean_224
            else:
                pp_raw[v] = raw
        gt_raw = load_ground_truth_batch(config, idx, lead_day, ocean_data)
        return (pp_raw, {v: gt_raw[lead_day][v] for v in config.data.out_variable})
    pp = postprocess_forecasts(fc, md, config)
    gt_raw = load_ground_truth_batch(config, idx, lead_day, ocean_data)
    pred_dict = {v: pp[lead_day][v] for v in config.data.out_variable}
    gt_dict = {v: gt_raw[lead_day][v] for v in config.data.out_variable}
    return (pred_dict, gt_dict)


def compute_geostrophic_scatter(
    config,
    model,
    device,
    ocean_data,
    atm_data,
    eval_dates,
    lead_day,
    lat2d,
    dx_m,
    dy_m,
    f,
):
    """Compare geostrophic speeds derived from GLORYS SSH vs AFNO-predicted SSH.

    For each IC date, derives geostrophic current speed from both the ground-truth
    SSH (GLORYS) and the model-predicted SSH using the same geostrophic operator,
    then pools the point-wise pairs across all dates for scatter plotting.

    Args:
        config: Model config.
        model: AFNO model.
        device (torch.device): Compute device.
        ocean_data (xr.Dataset): Ocean NetCDF.
        atm_data (xr.Dataset): Atmospheric NetCDF.
        eval_dates (list[str]): IC dates as 'dd-mm-yyyy'.
        lead_day (int): Forecast lead day.
        lat2d (np.ndarray): 2-D latitude grid.
        dx_m (np.ndarray): Zonal grid spacing in metres.
        dy_m (np.ndarray): Meridional grid spacing in metres.
        f (np.ndarray): Coriolis parameter.

    Returns:
        tuple: (geo_glorys, geo_afno, r) — 1-D pooled arrays and Pearson r.

    Example:
        >>> gs, ga, r = compute_geostrophic_scatter(config, model, device,
        ...     od, ad, dates, 3, lat2d, dx_m, dy_m, f)
    """
    geo_glorys_all = []
    geo_afno_all = []
    for date_str in eval_dates:
        try:
            pred, gt = forecast_at_lead(
                config, model, device, ocean_data, atm_data, date_str, lead_day
            )
        except Exception as e:
            print(f"  Skipping {date_str}: {e}")
            continue
        ssh_afno = pred.get("zos", pred.get("ZOS"))
        ssh_glorys = gt.get("zos", gt.get("ZOS"))
        if ssh_afno is None or ssh_glorys is None:
            continue
        ug_afno, vg_afno = geostrophic_currents(ssh_afno, dy_m, dx_m, f)
        ug_glorys, vg_glorys = geostrophic_currents(ssh_glorys, dy_m, dx_m, f)
        spd_afno = np.sqrt(ug_afno**2 + vg_afno**2)
        spd_glorys = np.sqrt(ug_glorys**2 + vg_glorys**2)
        mask = np.isfinite(spd_afno) & np.isfinite(spd_glorys)
        geo_glorys_all.append(spd_glorys[mask][::4])
        geo_afno_all.append(spd_afno[mask][::4])
    geo_glorys = np.concatenate(geo_glorys_all)
    geo_afno = np.concatenate(geo_afno_all)
    r, _ = pearsonr(geo_glorys, geo_afno)
    return (geo_glorys, geo_afno, r)


def compute_frontal_colocation(pred_dict, land_mask):
    sst = pred_dict.get("thetao", pred_dict.get("THETAO")).copy()
    uo = pred_dict.get("uo", pred_dict.get("UO")).copy()
    vo = pred_dict.get("vo", pred_dict.get("VO")).copy()
    front_mag = gradient_magnitude(np.where(land_mask, np.nan, sst))
    dv_dx = np.gradient(vo, axis=1)
    du_dy = np.gradient(uo, axis=0)
    vorticity = dv_dx - du_dy
    front_mag[land_mask] = np.nan
    vorticity[land_mask] = np.nan
    return (front_mag, vorticity)


def _fill_nan_with_mean(field):
    """Replace NaN pixels with the field mean to avoid zero-padding artifacts in FFT.

    Args:
        field (np.ndarray): 2-D array possibly containing NaN (land / masked rows).

    Returns:
        np.ndarray: Field with NaN replaced by nanmean(field).

    Example:
        >>> filled = _fill_nan_with_mean(sst)
    """
    out = field.copy()
    m = np.nanmean(out)
    out[~np.isfinite(out)] = m if np.isfinite(m) else 0.0
    return out


def compute_spectra_pair(pred_dict, gt_dict, var, dx_km):
    field_pred = _fill_nan_with_mean(pred_dict.get(var, pred_dict.get(var.upper())))
    field_gt = _fill_nan_with_mean(gt_dict.get(var, gt_dict.get(var.upper())))
    k, psd_pred = power_spectrum_1d(field_pred, dx=dx_km)
    k_g, psd_gt = power_spectrum_1d(field_gt, dx=dx_km)
    return (k, psd_pred, psd_gt)


def make_figure(
    geo_data,
    frontal_data,
    spectra_data,
    lead_labels,
    lat2d,
    lon2d,
    width,
    land_mask,
    lat2d_front=None,
    lon2d_front=None,
    land_mask_front=None,
):
    """Assemble the 3-row × 2-column conservation laws figure.

    Args:
        geo_data (list): Two (geo_speed, pred_speed, r) tuples (one per lead column).
        frontal_data (list): Two (front_mag, vorticity, uo, vo) tuples per lead column.
        spectra_data (list): Two lists of (k, psd_pred, psd_gt, var_label) per lead.
        lead_labels (list[str]): Column labels, e.g. ['Lead day 3', 'Lead day 7'].
        lat2d (np.ndarray): 2-D latitude for geostrophic/spectra panels.
        lon2d (np.ndarray): 2-D longitude for geostrophic/spectra panels.
        width (float): Figure width in inches.
        land_mask (np.ndarray): Boolean land mask for geostrophic panels.
        lat2d_front (np.ndarray): 2-D latitude for frontal panels (224×224).
        lon2d_front (np.ndarray): 2-D longitude for frontal panels (224×224).
        land_mask_front (np.ndarray): Boolean land mask for frontal panels (224×224).

    Returns:
        plt.Figure: Completed figure.

    Example:
        >>> fig = make_figure(geo_data, frontal_data, spectra_data,
        ...                   ['Lead day 3', 'Lead day 7'], lat2d, lon2d, 8.0, land_mask)
    """
    if lat2d_front is None:
        lat2d_front, lon2d_front, land_mask_front = (lat2d, lon2d, land_mask)
    fig, axes = plt.subplots(3, 2, figsize=(width, width * 1.3))
    fig.subplots_adjust(
        left=0.1, right=0.97, top=0.94, bottom=0.08, hspace=0.4, wspace=0.61
    )
    col_titles = lead_labels
    row_labels = [
        "(a) Geostrophic speed: GLORYS vs AFNO",
        "(b) Frontal co-location",
        "(c) Spatial power spectra",
    ]
    for col, title in enumerate(col_titles):
        axes[0, col].set_title(title, fontsize=10, fontweight="bold", pad=6)
    for col, (gs, ps, r) in enumerate(geo_data):
        ax = axes[0, col]
        ax.scatter(gs, ps, s=0.5, alpha=0.15, color="#1f77b4", rasterized=True)
        lim = max(gs.max(), ps.max()) * 1.05
        ax.plot([0, lim], [0, lim], "k--", lw=0.8, label="1:1")
        ax.set_xlim(0, lim)
        ax.set_ylim(0, lim)
        ax.set_xlabel("GLORYS geostrophic speed (m s$^{-1}$)", fontsize=10)
        ax.set_ylabel("AFNO geostrophic speed (m s$^{-1}$)", fontsize=10)
        ax.text(
            0.05,
            0.92,
            f"$r = {r:.3f}$",
            transform=ax.transAxes,
            fontsize=9,
            fontweight="bold",
        )
        ax.tick_params(labelsize=8)
        ax.set_aspect("equal")
        for sp in ax.spines.values():
            sp.set_visible(True)
    for col, (fmag, vort, uo, vo) in enumerate(frontal_data):
        ax = axes[1, col]
        fmag_s = gaussian_filter(
            np.where(land_mask_front, np.nan, fmag), sigma=0.1, mode="nearest"
        )
        vmax_f = np.nanpercentile(fmag_s, 95)
        levels = np.linspace(0, vmax_f, 8)
        fmag_m = np.ma.masked_where(land_mask_front, fmag_s)
        im = ax.contourf(
            lon2d_front, lat2d_front, fmag_m, levels=levels, cmap="YlOrRd", extend="max"
        )
        from matplotlib.colors import ListedColormap as _LCM

        ax.pcolormesh(
            lon2d_front,
            lat2d_front,
            np.where(land_mask_front, 1.0, np.nan),
            cmap=_LCM(["lightgray"]),
            shading="auto",
            rasterized=True,
            zorder=2,
        )
        step = 6
        uo_m = np.ma.masked_where(land_mask_front, uo)
        vo_m = np.ma.masked_where(land_mask_front, vo)
        arrow_scale = 1.5
        qs = ax.quiver(
            lon2d_front[::step, ::step],
            lat2d_front[::step, ::step],
            uo_m[::step, ::step] * arrow_scale,
            vo_m[::step, ::step] * arrow_scale,
            color="black",
            alpha=0.85,
            scale=None,
            width=0.0022,
            headwidth=3.0,
            headlength=3.5,
            headaxislength=3.0,
            zorder=3,
        )
        ax.quiverkey(
            qs,
            X=0.08,
            Y=0.92,
            U=0.3 * arrow_scale,
            label="0.3 m s$^{-1}$",
            labelpos="E",
            fontproperties={"size": 6},
            color="black",
            labelcolor="black",
        )
        cb = plt.colorbar(im, ax=ax, label="", pad=0.02, fraction=0.046)
        cb.ax.tick_params(labelsize=9)
        cb.ax.set_title("°C/km", fontsize=9, pad=6)
        cb.ax.yaxis.set_major_formatter(plt.FormatStrFormatter("%.3f"))
        ax.set_xlabel("Longitude (°E)", fontsize=10)
        ax.set_ylabel("Latitude (°N)", fontsize=10)
        ax.tick_params(labelsize=8)
        for sp in ax.spines.values():
            sp.set_visible(True)
    colors = {"thetao": "#e6194b", "zos": "#4363d8"}
    for col, spec_list in enumerate(spectra_data):
        ax = axes[2, col]
        glorys_colors = {"SST": "#b0b0b0", "SSS": "#a8d5a2", "SSH": "#78b4d0"}
        for k, psd_pred, psd_gt, var_label, color in spec_list:
            valid = (k > 0) & (psd_pred > 0) & (psd_gt > 0)
            g_color = glorys_colors.get(var_label, "#999999")
            kv, gv = (k[valid], psd_gt[valid])
            step_m = max(1, len(kv) // 10)
            ax.loglog(
                kv,
                gv,
                "--",
                color=g_color,
                lw=1.4,
                marker="o",
                markevery=step_m,
                markersize=4,
                markerfacecolor="none",
                markeredgewidth=1.2,
                label=f"GLORYS {var_label}",
            )
            ax.loglog(
                k[valid],
                psd_pred[valid],
                "-",
                color=color,
                lw=1.6,
                label=f"AFNO RT {var_label}",
            )
        ax.set_xlabel("Wavenumber (cycles km$^{-1}$)", fontsize=10)
        ax.set_ylabel("PSD (units² km)", fontsize=10)
        ax.legend(fontsize=9, frameon=False)
        ax.tick_params(labelsize=8)
        ax.grid(True, which="both", lw=0.3, color="#e0e0e0")
        for sp in ax.spines.values():
            sp.set_visible(True)
    for row, label in enumerate(row_labels):
        axes[row, 0].annotate(
            label,
            xy=(-0.34, 0.5),
            xycoords="axes fraction",
            fontsize=10,
            fontweight="bold",
            ha="center",
            va="center",
            rotation=90,
        )
    return fig


def main():
    parser = argparse.ArgumentParser(description="Conservation law diagnostics figure")
    parser.add_argument("--config_file", default="afno_bob_surf_e14.yaml")
    parser.add_argument("--model_path", default="results/models/AFNO_BoB_Surf_E14.pth")
    parser.add_argument("--name", default="AFNO_BoB_Surf_E14")
    parser.add_argument(
        "--eval_dates",
        nargs="+",
        default=[
            f"{d:02d}-{m:02d}-2020"
            for m, d in [
                (1, 15),
                (2, 15),
                (3, 15),
                (4, 15),
                (5, 15),
                (6, 15),
                (7, 15),
                (8, 15),
                (9, 15),
                (10, 15),
                (11, 15),
                (12, 15),
            ]
        ],
    )
    parser.add_argument("--monsoon_date", default="01-07-2020")
    parser.add_argument("--output", default="results/figures/conservation_laws")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--dpi", type=int, default=300)
    parser.add_argument("--width", type=float, default=8.0)
    args = parser.parse_args()
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.size": 8,
            "axes.linewidth": 0.6,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )
    print("=== Loading config and model ===")
    config, model, device = load_config_and_model(
        args.config_file, args.model_path, args.name, args.device
    )
    print("=== Loading data ===")
    from pathlib import Path as _Path

    ocean_data = xr.open_dataset(
        _Path(config.data.data_dir) / f"{config.data.file_prefix}.nc"
    )
    atm_data = xr.open_dataset(
        _Path(config.data.data_dir) / f"{config.data.file_prefix_atm}.nc"
    )
    probe_pred, _ = forecast_at_lead(
        config, model, device, ocean_data, atm_data, args.eval_dates[0], 1
    )
    probe_ssh = probe_pred.get("zos", probe_pred.get("ZOS"))
    n_lat, n_lon = probe_ssh.shape
    print(f"  Postprocessed field shape: {n_lat}×{n_lon}")
    lat2d, lon2d, dy_m, dx_m = make_grid(n_lat, n_lon)
    f = coriolis(lat2d)
    dx_km = (99.0 - 77.0) / (n_lon - 1) * 111.0 * np.cos(np.deg2rad(np.mean(lat2d)))
    ref_gt = load_ground_truth_batch(config, 9862, 1, ocean_data)
    sst_ref = ref_gt[1].get("thetao", ref_gt[1].get("THETAO"))
    land_mask = ~np.isfinite(sst_ref)
    import torch.nn.functional as _F

    lat2d_224, lon2d_224, _, _ = make_grid(224, 224)
    lm_t = torch.tensor(land_mask.astype(np.float32)).unsqueeze(0).unsqueeze(0)
    land_mask_224 = (
        _F.interpolate(lm_t, size=(224, 224), mode="nearest")
        .squeeze()
        .numpy()
        .astype(bool)
    )
    lead_days = [3, 7]
    lead_labels = ["Lead day 3", "Lead day 7"]
    geo_data = []
    frontal_data = []
    spectra_data = []
    for lead in lead_days:
        print(f"\n=== Lead day {lead} ===")
        print("  Computing geostrophic balance scatter...")
        gs, ps, r = compute_geostrophic_scatter(
            config,
            model,
            device,
            ocean_data,
            atm_data,
            args.eval_dates,
            lead,
            lat2d,
            dx_m,
            dy_m,
            f,
        )
        geo_data.append((gs, ps, r))
        print(f"  Pearson r (geo vs pred speed) = {r:.3f}")
        print(f"  Computing frontal co-location for {args.monsoon_date}...")
        pred_m, _ = forecast_at_lead(
            config,
            model,
            device,
            ocean_data,
            atm_data,
            args.monsoon_date,
            lead,
            return_raw=True,
        )
        fmag, vort = compute_frontal_colocation(pred_m, land_mask_224)
        uo_m = pred_m.get("uo", pred_m.get("UO")).copy()
        vo_m = pred_m.get("vo", pred_m.get("VO")).copy()
        uo_m[land_mask_224] = np.nan
        vo_m[land_mask_224] = np.nan
        frontal_data.append((fmag, vort, uo_m, vo_m))
        print("  Computing power spectra (averaging over all eval dates)...")
        spec_accum = {
            var: {"psd_pred": [], "psd_gt": [], "k": None} for var in ["thetao", "zos"]
        }
        for date_str in args.eval_dates:
            try:
                pred_s, gt_s = forecast_at_lead(
                    config, model, device, ocean_data, atm_data, date_str, lead
                )
            except Exception as e:
                print(f"  Skipping spectra for {date_str}: {e}")
                continue
            for var in ["thetao", "zos"]:
                k, psd_pred, psd_gt = compute_spectra_pair(pred_s, gt_s, var, dx_km)
                spec_accum[var]["k"] = k
                spec_accum[var]["psd_pred"].append(psd_pred)
                spec_accum[var]["psd_gt"].append(psd_gt)
        spec_list = []
        for var, vlabel, color in [
            ("thetao", "SST", "#e6194b"),
            ("zos", "SSH", "#4363d8"),
        ]:
            k = spec_accum[var]["k"]
            psd_pred = np.mean(spec_accum[var]["psd_pred"], axis=0)
            psd_gt = np.mean(spec_accum[var]["psd_gt"], axis=0)
            spec_list.append((k, psd_pred, psd_gt, vlabel, color))
        spectra_data.append(spec_list)
    print("\n=== Building figure ===")
    fig = make_figure(
        geo_data,
        frontal_data,
        spectra_data,
        lead_labels,
        lat2d,
        lon2d,
        args.width,
        land_mask,
        lat2d_front=lat2d_224,
        lon2d_front=lon2d_224,
        land_mask_front=land_mask_224,
    )
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out.with_suffix(".pdf"), dpi=args.dpi, bbox_inches="tight")
    fig.savefig(out.with_suffix(".png"), dpi=args.dpi, bbox_inches="tight")
    print(f"Saved: {out}.pdf / .png")
    plt.close(fig)


if __name__ == "__main__":
    main()
