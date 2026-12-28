import os
import torch
import xarray as xr
import numpy as np
import torch.nn.functional as F
import cmocean
import matplotlib.pyplot as plt
import cartopy.crs as ccrs
import cartopy.mpl.ticker as cticker
from cartopy.util import add_cyclic_point
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import FormatStrFormatter

plt.rcParams["font.family"] = "serif"
plt.rcParams["xtick.labelsize"] = 9
plt.rcParams["axes.titlesize"] = 11
plt.rcParams["axes.labelsize"] = 11
plt.rcParams["legend.fontsize"] = 10
plt.rcParams["ytick.labelsize"] = 10


def diffuse_within_mask(data, mask, num_rows=20):
    """
    Diffuse only the masked region (e.g., Bay of Bengal) in the last `num_rows` rows.

    `mask`: binary mask with 1s in regions to diffuse, 0 elsewhere
    """
    B, C, H, W = data.shape
    known = data[:, :, H - num_rows - 1 : H - num_rows, :]
    step = data[:, :, H - num_rows : H - num_rows + 1, :] - known
    for i in range(num_rows):
        value = known + step * (i + 1)
        update_region = H - num_rows + i
        data[:, :, update_region : update_region + 1, :] = (
            mask[:, :, update_region : update_region + 1, :] * value
            + (1 - mask[:, :, update_region : update_region + 1, :])
            * data[:, :, update_region : update_region + 1, :]
        )
    return data


def data_preprocess(data, mean=None, var=None, variable=None, type=None):
    """
    Preprocess the input data based on the variable type and other parameters.

    Parameters:
    data (numpy array or torch tensor): Input data to preprocess.
    mean (numpy array or torch tensor, optional): Mean values for normalization.
    std (numpy array or torch tensor, optional): Standard deviation values for normalization.
    variable (str, optional): Type of variable (e.g., 'ssr', 'tp', 'msl', 'thetao', 'so').
    type (str, optional): Type of data (e.g., 'atm').

    Returns:
    torch tensor: Preprocessed data.
    """
    if type == "atm":
        if variable in ["ssr", "tp", "msl"]:
            mean = mean
            std = np.sqrt(var)
            data = data - mean
            data = data / std
        sample = torch.tensor(data.copy()).unsqueeze(0)
        sample = F.interpolate(
            sample, size=(224, 224), mode="bilinear", align_corners=False
        )
        return sample.reshape(1, 1, 224, 224)
    if variable in ["thetao", "so"]:
        data = data - mean
    data = (
        torch.tensor(data, dtype=torch.float32)
        if not torch.is_tensor(data)
        else data.clone().detach().float()
    )
    sample_mean = torch.nanmean(data)
    data = torch.where(torch.isnan(data), sample_mean, data)
    data = F.interpolate(data, size=(224, 224), mode="bilinear", align_corners=False)
    data[:, :, -20:, :] = 0.0
    return data


from scipy.sparse import spdiags
from scipy.sparse.linalg import spsolve


def smooth_under_diststen(f, msk):
    """
    Smoothly extrapolates the given field under its mask using
    inverse distance weighted diffusion.

    Parameters:
    f : numpy.ndarray
        Input field to be smoothed
    msk : numpy.ndarray
        Mask array (1 for good points, 0 for bad points)

    Returns:
    fnew : numpy.ndarray
        Smoothed field, or empty array if no good points exist
    """
    if not np.any(msk == 0):
        return f.copy()
    if not np.any(msk == 1):
        return np.array([])
    ny, nx = f.shape
    rhs = f.reshape(nx * ny, order="F")
    diag0 = np.ones(nx * ny)
    diagp1 = np.zeros(nx * ny)
    diagpnym1 = np.zeros(nx * ny)
    diagpny = np.zeros(nx * ny)
    diagpnyp1 = np.zeros(nx * ny)
    diagm1 = np.zeros(nx * ny)
    diagmnyp1 = np.zeros(nx * ny)
    diagmny = np.zeros(nx * ny)
    diagmnym1 = np.zeros(nx * ny)
    jbad, ibad = np.where(msk == 0)
    indbad = jbad + ibad * ny
    rhs = rhs.copy()
    rhs[indbad] = 0
    dist = np.zeros((ny, nx))
    n = np.concatenate([[1], np.arange(ny - 1)])
    s = np.concatenate([np.arange(1, ny), [ny - 1]])
    e = np.concatenate([np.arange(1, nx), [nx - 1]])
    w = np.concatenate([[0], np.arange(nx - 1)])
    mskp1 = (
        msk[n, :][:, w]
        * msk[n, :]
        * msk[n, :][:, e]
        * msk[:, w]
        * msk
        * msk[:, e]
        * msk[s, :][:, w]
        * msk[s, :]
        * msk[s, :][:, e]
    )
    bmsk = msk - mskp1
    jgood, igood = np.where(bmsk == 1)
    for n in range(len(jbad)):
        dist[jbad[n], ibad[n]] = np.sqrt(
            np.min((igood - ibad[n]) ** 2 + (jgood - jbad[n]) ** 2)
        )
    wt = (1.0 / (1 + dist)).reshape(nx * ny, order="F")
    stencildiagonalwt = 1.0 / np.sqrt(2)
    jbad_list = list(jbad)
    ibad_list = list(ibad)
    ind = [i for i, (j, k) in enumerate(zip(jbad_list, ibad_list)) if j == 0 and k == 0]
    if ind:
        for idx in sorted(ind, reverse=True):
            j, i = (jbad_list[idx], ibad_list[idx])
            indwk = j + i * ny
            diagp1[indwk + 1] = wt[indwk + 1]
            diagpny[indwk + ny] = wt[indwk + ny]
            diagpnyp1[indwk + ny + 1] = wt[indwk + ny + 1] * stencildiagonalwt
            diag0[indwk] = -(
                diagp1[indwk + 1] + diagpny[indwk + ny] + diagpnyp1[indwk + ny + 1]
            )
            del jbad_list[idx]
            del ibad_list[idx]
    ind = [
        i
        for i, (j, k) in enumerate(zip(jbad_list, ibad_list))
        if j == 0 and k == nx - 1
    ]
    if ind:
        for idx in sorted(ind, reverse=True):
            j, i = (jbad_list[idx], ibad_list[idx])
            indwk = j + i * ny
            diagp1[indwk + 1] = wt[indwk + 1]
            diagmny[indwk - ny] = wt[indwk - ny]
            diagmnyp1[indwk - ny + 1] = wt[indwk - ny + 1] * stencildiagonalwt
            diag0[indwk] = -(
                diagp1[indwk + 1] + diagmny[indwk - ny] + diagmnyp1[indwk - ny + 1]
            )
            del jbad_list[idx]
            del ibad_list[idx]
    ind = [
        i
        for i, (j, k) in enumerate(zip(jbad_list, ibad_list))
        if j == ny - 1 and k == 0
    ]
    if ind:
        for idx in sorted(ind, reverse=True):
            j, i = (jbad_list[idx], ibad_list[idx])
            indwk = j + i * ny
            diagm1[indwk - 1] = wt[indwk - 1]
            diagpny[indwk + ny] = wt[indwk + ny]
            diagpnym1[indwk + ny - 1] = wt[indwk + ny - 1] * stencildiagonalwt
            diag0[indwk] = -(
                diagm1[indwk - 1] + diagpny[indwk + ny] + diagpnym1[indwk + ny - 1]
            )
            del jbad_list[idx]
            del ibad_list[idx]
    ind = [
        i
        for i, (j, k) in enumerate(zip(jbad_list, ibad_list))
        if j == ny - 1 and k == nx - 1
    ]
    if ind:
        for idx in sorted(ind, reverse=True):
            j, i = (jbad_list[idx], ibad_list[idx])
            indwk = j + i * ny
            diagm1[indwk - 1] = wt[indwk - 1]
            diagmny[indwk - ny] = wt[indwk - ny]
            diagmnym1[indwk - ny - 1] = wt[indwk - ny - 1] * stencildiagonalwt
            diag0[indwk] = -(
                diagm1[indwk - 1] + diagmny[indwk - ny] + diagmnym1[indwk - ny - 1]
            )
            del jbad_list[idx]
            del ibad_list[idx]
    ind = [i for i, (j, k) in enumerate(zip(jbad_list, ibad_list)) if k == 0]
    if ind:
        for idx in sorted(ind, reverse=True):
            j, i = (jbad_list[idx], ibad_list[idx])
            indwk = j + i * ny
            diagm1[indwk - 1] = wt[indwk - 1]
            diagp1[indwk + 1] = wt[indwk + 1]
            diagpny[indwk + ny] = wt[indwk + ny]
            diagpnym1[indwk + ny - 1] = wt[indwk + ny - 1] * stencildiagonalwt
            diagpnyp1[indwk + ny + 1] = wt[indwk + ny + 1] * stencildiagonalwt
            diag0[indwk] = -(
                diagm1[indwk - 1]
                + diagpnym1[indwk + ny - 1]
                + diagp1[indwk + 1]
                + diagpnyp1[indwk + ny + 1]
                + diagpny[indwk + ny]
            )
            del jbad_list[idx]
            del ibad_list[idx]
    ind = [i for i, (j, k) in enumerate(zip(jbad_list, ibad_list)) if k == nx - 1]
    if ind:
        for idx in sorted(ind, reverse=True):
            j, i = (jbad_list[idx], ibad_list[idx])
            indwk = j + i * ny
            diagm1[indwk - 1] = wt[indwk - 1]
            diagp1[indwk + 1] = wt[indwk + 1]
            diagmny[indwk - ny] = wt[indwk - ny]
            diagmnym1[indwk - ny - 1] = wt[indwk - ny - 1] * stencildiagonalwt
            diagmnyp1[indwk - ny + 1] = wt[indwk - ny + 1] * stencildiagonalwt
            diag0[indwk] = -(
                diagm1[indwk - 1]
                + diagmnym1[indwk - ny - 1]
                + diagp1[indwk + 1]
                + diagmnyp1[indwk - ny + 1]
                + diagmny[indwk - ny]
            )
            del jbad_list[idx]
            del ibad_list[idx]
    ind = [i for i, (j, k) in enumerate(zip(jbad_list, ibad_list)) if j == 0]
    if ind:
        for idx in sorted(ind, reverse=True):
            j, i = (jbad_list[idx], ibad_list[idx])
            indwk = j + i * ny
            diagp1[indwk + 1] = wt[indwk + 1]
            diagmny[indwk - ny] = wt[indwk - ny]
            diagpny[indwk + ny] = wt[indwk + ny]
            diagmnyp1[indwk - ny + 1] = wt[indwk - ny + 1] * stencildiagonalwt
            diagpnyp1[indwk + ny + 1] = wt[indwk + ny + 1] * stencildiagonalwt
            diag0[indwk] = -(
                diagmny[indwk - ny]
                + diagmnyp1[indwk - ny + 1]
                + diagpny[indwk + ny]
                + diagpnyp1[indwk + ny + 1]
                + diagp1[indwk + 1]
            )
            del jbad_list[idx]
            del ibad_list[idx]
    ind = [i for i, (j, k) in enumerate(zip(jbad_list, ibad_list)) if j == ny - 1]
    if ind:
        for idx in sorted(ind, reverse=True):
            j, i = (jbad_list[idx], ibad_list[idx])
            indwk = j + i * ny
            diagm1[indwk - 1] = wt[indwk - 1]
            diagmny[indwk - ny] = wt[indwk - ny]
            diagpny[indwk + ny] = wt[indwk + ny]
            diagmnym1[indwk - ny - 1] = wt[indwk - ny - 1] * stencildiagonalwt
            diagpnym1[indwk + ny - 1] = wt[indwk + ny - 1] * stencildiagonalwt
            diag0[indwk] = -(
                diagmny[indwk - ny]
                + diagmnym1[indwk - ny - 1]
                + diagpny[indwk + ny]
                + diagpnym1[indwk + ny - 1]
                + diagm1[indwk - 1]
            )
            del jbad_list[idx]
            del ibad_list[idx]
    if jbad_list:
        jbad_arr = np.array(jbad_list)
        ibad_arr = np.array(ibad_list)
        indwk = jbad_arr + ibad_arr * ny
        diagm1[indwk - 1] = wt[indwk - 1]
        diagp1[indwk + 1] = wt[indwk + 1]
        diagmny[indwk - ny] = wt[indwk - ny]
        diagpny[indwk + ny] = wt[indwk + ny]
        diagmnym1[indwk - ny - 1] = wt[indwk - ny - 1] * stencildiagonalwt
        diagpnym1[indwk + ny - 1] = wt[indwk + ny - 1] * stencildiagonalwt
        diagmnyp1[indwk - ny + 1] = wt[indwk - ny + 1] * stencildiagonalwt
        diagpnyp1[indwk + ny + 1] = wt[indwk + ny + 1] * stencildiagonalwt
        diag0[indwk] = -(
            diagm1[indwk - 1]
            + diagmnym1[indwk - ny - 1]
            + diagp1[indwk + 1]
            + diagpnym1[indwk + ny - 1]
            + diagmny[indwk - ny]
            + diagmnyp1[indwk - ny + 1]
            + diagpny[indwk + ny]
            + diagpnyp1[indwk + ny + 1]
        )
    diagonals = np.column_stack(
        [
            diagmnym1,
            diagmny,
            diagmnyp1,
            diagm1,
            diag0,
            diagp1,
            diagpnym1,
            diagpny,
            diagpnyp1,
        ]
    ).T
    offsets = np.array([-ny - 1, -ny, -ny + 1, -1, 0, 1, ny - 1, ny, ny + 1])
    ExtMat = spdiags(diagonals, offsets, nx * ny, nx * ny, format="csr")
    soln = spsolve(ExtMat, rhs)
    fnew = soln.reshape((ny, nx), order="F")
    return fnew


def test_smooth_under_diststen():
    """Test function with a simple example"""
    f = np.array([[1.0, 2.0, 3.0], [4.0, 0.0, 6.0], [7.0, 8.0, 9.0]])
    msk = np.array([[1, 1, 1], [1, 0, 1], [1, 1, 1]])
    result = smooth_under_diststen(f, msk)
    print("Original field:")
    print(f)
    print("\nMask (1=good, 0=bad):")
    print(msk)
    print("\nSmoothed field:")
    print(result)
    return result


def data_postprocess(data, mask, mean=None, variable=None):
    """
    Postprocess the output data based on the variable type and other parameters.

    Parameters:
    data (torch tensor): Input data to postprocess.
    data_mean (torch tensor, optional): Mean values for denormalization.
    mask (torch tensor, optional): Mask to apply on the data.
    original_size (tuple, optional): Original size to resize the data.
    variable (str, optional): Type of variable (e.g., 'thetao', 'so', 'zos').

    Returns:
    torch tensor: Postprocessed data.
    """
    data = F.interpolate(data, size=(229, 265), mode="bilinear", align_corners=False)
    if variable in ["thetao", "so"]:
        data = data + mean
    mask_nan = torch.where(mask == 0.0, float("nan"), mask)
    data = data * mask_nan
    data[:, :, -20:, :] = float("nan")
    return data


def create_mask(data):
    """
    Create a mask for the input data based on NaN values.

    Parameters:
    data (numpy array or torch tensor): Input data to create the mask from.

    Returns:
    tuple: Length of the dataset and the created mask.
    """
    dataset_length, _, _, _ = data.shape
    first_timestep = data[0]
    mask = ~np.isnan(first_timestep)
    mask = mask.astype(np.float32)
    if mask.ndim == 3:
        mask = mask[np.newaxis, :, :, :]
    return (dataset_length, mask)


def align_datasets_by_date(data_file_temp, data_file_atm, input_day):
    """
    Aligns two datasets by date and returns the matching date and index.
    Parameters:
    data_file_temp (xarray.Dataset): The temperature dataset containing a 'time' coordinate.
    data_file_atm (xarray.Dataset): The atmospheric dataset containing a 'time' coordinate.
    input_day (int): The index of the day in the temperature dataset to align with the atmospheric dataset.
    Returns:
    tuple: A tuple containing:
        - temp_date (numpy.datetime64): The date from the temperature dataset at the specified index.
        - matching_atm_date (numpy.datetime64): The matching date from the atmospheric dataset.
        - matching_atm_index (xarray.DataArray): The index of the matching date in the atmospheric dataset.
    Raises:
    ValueError: If no matching date is found in the atmospheric dataset for the specified temperature date.
    """
    temp_time = data_file_temp.time
    atm_time = data_file_atm.time
    temp_date = temp_time.isel(time=input_day).values
    matching_atm_index = atm_time.where(atm_time == temp_date, drop=True)
    if len(matching_atm_index) == 0:
        raise ValueError(
            f"No matching date found in atmospheric dataset for temperature date: {temp_date}"
        )
    return (temp_date, matching_atm_index.time.values[0], matching_atm_index)


def generate_data(model, current_value):
    """
    Generate output data using the model.

    Parameters:
    model (torch.nn.Module): The trained model.
    current_value (torch tensor): The input data for the model.

    Returns:
    torch tensor: The output data generated by the model.
    """
    with torch.no_grad():
        output_value = model(current_value)
    return output_value


def load_ocean_data(data_file, input_day, test=False):
    """
    Load ocean data for a specific day and return all variables.

    Parameters:
    data_file (xarray.Dataset): The dataset containing ocean data.
    input_day (int): The index of the day to load data for.
    test (bool, optional): If True, convert all variables to torch tensors.

    Returns:
    tuple: A tuple containing:
        - temp (numpy array or torch tensor): Temperature data.
        - salt (numpy array or torch tensor): Salinity data.
        - u (numpy array or torch tensor): U-component of ocean current.
        - v (numpy array or torch tensor): V-component of ocean current.
        - height (numpy array or torch tensor): Sea surface height data.
    """
    temp = data_file["thetao"][input_day : input_day + 1].values
    salt = data_file["so"][input_day : input_day + 1].values
    u = data_file["uo"][input_day : input_day + 1].values
    v = data_file["vo"][input_day : input_day + 1].values
    height = data_file["zos"][input_day : input_day + 1].values
    height = np.expand_dims(height, axis=1)
    if test:
        temp = torch.tensor(temp)
        salt = torch.tensor(salt)
        u = torch.tensor(u)
        v = torch.tensor(v)
        height = torch.tensor(height)
        temp[:, :, -20:, :] = float("nan")
        salt[:, :, -20:, :] = float("nan")
        u[:, :, -20:, :] = float("nan")
        v[:, :, -20:, :] = float("nan")
        height[:, :, -20:, :] = float("nan")
    return (temp, salt, u, v, height)


def load_atmospheric_data(data_file_atm, matching_atm_date):
    """
    Load atmospheric data for a specific date and return all variables.

    Parameters:
    data_file_atm (xarray.Dataset): The dataset containing atmospheric data.
    matching_atm_date (numpy.datetime64): The date to load data for.

    Returns:
    tuple: A tuple containing:
        - ssr (numpy array): Surface solar radiation data.
        - mslp (numpy array): Mean sea level pressure data.
        - tp (numpy array): Total precipitation data.
        - u10 (numpy array): U-component of 10m wind.
        - v10 (numpy array): V-component of 10m wind.
    """
    ssr = data_file_atm["ssr"].sel(time=matching_atm_date).values
    mslp = data_file_atm["msl"].sel(time=matching_atm_date).values
    tp = data_file_atm["tp"].sel(time=matching_atm_date).values
    u10 = data_file_atm["u10"].sel(time=matching_atm_date).values
    v10 = data_file_atm["v10"].sel(time=matching_atm_date).values
    tcc = data_file_atm["tcc"].sel(time=matching_atm_date).values
    return (ssr, mslp, tp, u10, v10, tcc)


def load_atmospheric_data_tigge(data_file_atm, matching_atm_date):
    """
    Load atmospheric data for a specific date and return all variables.

    Parameters:
    data_file_atm (xarray.Dataset): The dataset containing atmospheric data.
    matching_atm_date (numpy.datetime64): The date to load data for.

    Returns:
    tuple: A tuple containing:
        - ssr (numpy array): Surface solar radiation data.
        - mslp (numpy array): Mean sea level pressure data.
        - tp (numpy array): Total precipitation data.
        - u10 (numpy array): U-component of 10m wind.
        - v10 (numpy array): V-component of 10m wind.
    """
    ds = xr.open_dataset(
        "data/_mars-bol-webmars-public-svc-blue-001-cc6e94d7ef7081c98337ea0fbc3ce669-P0voin.grib.crdownload",
        engine="cfgrib",
    )
    ssr = ds["ssr"][0:1, 0:4].mean(dim="step").values * 0.1
    mslp = ds["msl"][0:1, 0:4].mean(dim="step").values
    tp = ds["tp"][0:1, 0:4].mean(dim="step").values * 0.0001
    u10 = ds["u10"][0:1, 0:4].mean(dim="step").values
    v10 = ds["v10"][0:1, 0:4].mean(dim="step").values
    tcc = ds["tcc"][0:1, 0:4].mean(dim="step").values * 0.01
    ssr = np.flipud(ssr)
    mslp = np.flipud(mslp)
    tp = np.flipud(tp)
    u10 = np.flipud(u10)
    v10 = np.flipud(v10)
    tcc = np.flipud(tcc)
    from skimage.transform import resize

    tp = np.stack(
        [resize(tp[0], (77, 89), order=1, mode="reflect", anti_aliasing=True)]
    )
    mslp = np.stack(
        [resize(mslp[0], (77, 89), order=1, mode="reflect", anti_aliasing=True)]
    )
    ssr = np.stack(
        [resize(ssr[0], (77, 89), order=1, mode="reflect", anti_aliasing=True)]
    )
    return (ssr, mslp, tp, u10, v10, tcc)


def load_atmospheric_data_tigge_auto(data_file_atm, matching_atm_date, index):
    """
    Load atmospheric data for a specific date and return all variables.
    Parameters:
    data_file_atm (xarray.Dataset): The dataset containing atmospheric data.
    matching_atm_date (numpy.datetime64): The date to load data for.
    index (int): Index to determine data slice position.
    Returns:
    tuple: A tuple containing:
        - ssr (numpy array): Surface solar radiation data.
        - mslp (numpy array): Mean sea level pressure data.
        - tp (numpy array): Total precipitation data.
        - u10 (numpy array): U-component of 10m wind.
        - v10 (numpy array): V-component of 10m wind.
        - tcc (numpy array): Total cloud cover data.
    """
    ds = xr.open_dataset("data/Tigge_Oct.grib", engine="cfgrib")
    start_dim1 = 20
    end_dim1 = 21
    start_dim2 = 4 * index + 0
    end_dim2 = 4 * index + 4
    ssr = (
        ds["ssr"][start_dim1:end_dim1, start_dim2:end_dim2].mean(dim="step").values
        * 0.01
    )
    mslp = ds["msl"][start_dim1:end_dim1, start_dim2:end_dim2].mean(dim="step").values
    tp = (
        ds["tp"][start_dim1:end_dim1, start_dim2:end_dim2].mean(dim="step").values
        * 1e-05
    )
    u10 = ds["u10"][start_dim1:end_dim1, start_dim2:end_dim2].mean(dim="step").values
    v10 = ds["v10"][start_dim1:end_dim1, start_dim2:end_dim2].mean(dim="step").values
    tcc = (
        ds["tcc"][start_dim1:end_dim1, start_dim2:end_dim2].mean(dim="step").values
        * 0.001
    )
    ssr = np.flipud(ssr)
    mslp = np.flipud(mslp)
    tp = np.flipud(tp)
    u10 = np.flipud(u10)
    v10 = np.flipud(v10)
    tcc = np.flipud(tcc)
    from skimage.transform import resize

    tp = np.stack(
        [resize(tp[0], (77, 89), order=1, mode="reflect", anti_aliasing=True)]
    )
    mslp = np.stack(
        [resize(mslp[0], (77, 89), order=1, mode="reflect", anti_aliasing=True)]
    )
    ssr = np.stack(
        [resize(ssr[0], (77, 89), order=1, mode="reflect", anti_aliasing=True)]
    )
    return (ssr, mslp, tp, u10, v10, tcc)


def load_atmospheric_data_tigge_uq(data_file_atm, matching_atm_date, index, ensemble):
    """
    Load atmospheric data for a specific date and return all variables.
    Parameters:
    data_file_atm (xarray.Dataset): The dataset containing atmospheric data.
    matching_atm_date (numpy.datetime64): The date to load data for.
    index (int): Index to determine data slice position.
    Returns:
    tuple: A tuple containing:
        - ssr (numpy array): Surface solar radiation data.
        - mslp (numpy array): Mean sea level pressure data.
        - tp (numpy array): Total precipitation data.
        - u10 (numpy array): U-component of 10m wind.
        - v10 (numpy array): V-component of 10m wind.
        - tcc (numpy array): Total cloud cover data.
    """
    ssr = data_file_atm["ssr"].sel(time=matching_atm_date).values
    ds = xr.open_dataset("data_new/Tigge_Oct_Pertub.grib")
    ensemble1 = ensemble
    start_dim1 = 9
    end_dim1 = 10
    start_dim2 = 4 * index + 0
    end_dim2 = 4 * index + 4
    mslp = (
        ds["msl"][ensemble, start_dim1:end_dim1, start_dim2:end_dim2]
        .mean(dim="step")
        .values
    )
    tp = (
        ds["tp"][ensemble, start_dim1:end_dim1, start_dim2:end_dim2]
        .mean(dim="step")
        .values
        * 1e-05
    )
    u10 = (
        ds["u10"][ensemble, start_dim1:end_dim1, start_dim2:end_dim2]
        .mean(dim="step")
        .values
    )
    v10 = (
        ds["v10"][ensemble, start_dim1:end_dim1, start_dim2:end_dim2]
        .mean(dim="step")
        .values
    )
    tcc = (
        ds["tcc"][ensemble, start_dim1:end_dim1, start_dim2:end_dim2]
        .mean(dim="step")
        .values
        * 0.001
    )
    mslp = np.flipud(mslp)
    tp = np.flipud(tp)
    u10 = np.flipud(u10)
    v10 = np.flipud(v10)
    tcc = np.flipud(tcc)
    from skimage.transform import resize

    tp = np.stack(
        [resize(tp[0], (77, 89), order=1, mode="reflect", anti_aliasing=True)]
    )
    mslp = np.stack(
        [resize(mslp[0], (77, 89), order=1, mode="reflect", anti_aliasing=True)]
    )
    return (ssr, mslp, tp, u10, v10, tcc)


def plot_variable(
    true_data, pred_data, error_data, lon, lat, var_name, cmap, time, variable=None
):
    """
    Plots the true data, predicted data, and relative error on a map using Cartopy.
    Parameters:
    true_data (numpy.ndarray): The true data array with dimensions [time, level, lat, lon].
    pred_data (numpy.ndarray): The predicted data array with dimensions [time, level, lat, lon].
    error_data (numpy.ndarray): The relative error data array with dimensions [time, level, lat, lon].
    lon (numpy.ndarray): The longitude values.
    lat (numpy.ndarray): The latitude values.
    var_name (str): The name of the variable being plotted.
    cmap (matplotlib.colors.Colormap): The colormap to use for the true and predicted data.
    time (str): The time string to use in the filename of the saved plot.
    Returns:
    None
    """
    fig, axes = plt.subplots(
        1, 3, subplot_kw={"projection": ccrs.PlateCarree()}, figsize=(10, 2.5)
    )
    if variable == "so":
        vmin = 30
        data = true_data[0, 0]
        valid_data = data[~torch.isnan(data)]
        vmax = valid_data.max().item()
        levels = np.linspace(vmin, vmax, 9)
        true = axes[0].contourf(
            lon,
            lat,
            true_data[0, 0],
            cmap=cmap,
            transform=ccrs.PlateCarree(),
            levels=levels,
            extend="min",
        )
    elif variable == "zos":
        levels = np.linspace(0.2, 0.9, 9)
        true = axes[0].contourf(
            lon,
            lat,
            true_data[0, 0],
            cmap=cmap,
            transform=ccrs.PlateCarree(),
            levels=levels,
        )
    else:
        true = axes[0].contourf(
            lon, lat, true_data[0, 0], cmap=cmap, transform=ccrs.PlateCarree()
        )
    axes[0].coastlines()
    axes[0].set_xticks(np.arange(77.0, 99.0, 5), crs=ccrs.PlateCarree())
    axes[0].xaxis.set_major_formatter(cticker.LongitudeFormatter())
    axes[0].set_yticks(np.arange(4.0, 23.0, 5), crs=ccrs.PlateCarree())
    axes[0].yaxis.set_major_formatter(cticker.LatitudeFormatter())
    fig.colorbar(true, ax=axes[0], format=FormatStrFormatter("%.1f"))
    axes[0].set_title("GLORYS")
    if variable == "so":
        pred = axes[1].contourf(
            lon,
            lat,
            pred_data[0, 0],
            cmap=cmap,
            transform=ccrs.PlateCarree(),
            levels=levels,
            extend="min",
        )
    elif variable == "zos":
        levels = np.linspace(0.2, 0.9, 9)
        pred = axes[1].contourf(
            lon,
            lat,
            pred_data[0, 0],
            cmap=cmap,
            transform=ccrs.PlateCarree(),
            levels=levels,
        )
    else:
        pred = axes[1].contourf(
            lon, lat, pred_data[0, 0], cmap=cmap, transform=ccrs.PlateCarree()
        )
    axes[1].coastlines()
    axes[1].set_xticks(np.arange(77.0, 99.0, 5), crs=ccrs.PlateCarree())
    axes[1].xaxis.set_major_formatter(cticker.LongitudeFormatter())
    fig.colorbar(true, ax=axes[1], format=FormatStrFormatter("%.1f"))
    axes[1].set_title("AFNO")
    cmap_rel = LinearSegmentedColormap.from_list("white_red", [(1, 1, 1), (1, 0, 0)])
    error_85th_percentile = np.nanpercentile(error_data[0, 0], 85)
    error_vmin = 0
    error_vmax = error_85th_percentile
    error_levels = np.round(np.linspace(error_vmin, error_vmax, 20), 10)
    rel_error = axes[2].contourf(
        lon,
        lat,
        error_data[0, 0],
        cmap=cmap_rel,
        transform=ccrs.PlateCarree(),
        levels=error_levels,
    )
    axes[2].coastlines()
    axes[2].set_xticks(np.arange(77.0, 99.0, 5), crs=ccrs.PlateCarree())
    axes[2].xaxis.set_major_formatter(cticker.LongitudeFormatter())
    cbar = fig.colorbar(rel_error, ax=axes[2])
    cbar.ax.yaxis.set_major_formatter(plt.FormatStrFormatter("%.3f"))
    axes[2].set_title("Relative Error")
    output_dir = f"plots/new_diff_{time}"
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
    filename_plot = os.path.join(output_dir, f"{var_name.lower()}.pdf")
    plt.savefig(filename_plot, dpi=300, bbox_inches="tight")
    plt.close()


def plot_velocity(true_u, true_v, pred_u, pred_v, lon, lat, time):
    """
    Plot the true and predicted velocity magnitudes and their error.

    Parameters:
    true_u (numpy array): True U-component of velocity.
    true_v (numpy array): True V-component of velocity.
    pred_u (numpy array): Predicted U-component of velocity.
    pred_v (numpy array): Predicted V-component of velocity.
    lon (numpy array): Longitudes.
    lat (numpy array): Latitudes.
    time (str): Time for the plot title and filename.

    Returns:
    None
    """
    u_true, v_true = (true_u[0, 0], true_v[0, 0])
    u_pred, v_pred = (pred_u[0, 0], pred_v[0, 0])
    true_velocity_magnitude = np.sqrt(u_true**2 + v_true**2)
    pred_velocity_magnitude = np.sqrt(u_pred**2 + v_pred**2)
    error_velocity_magnitude = np.abs(
        true_velocity_magnitude - pred_velocity_magnitude
    ) / np.abs(true_velocity_magnitude)
    fig, axes = plt.subplots(
        1, 3, subplot_kw={"projection": ccrs.PlateCarree()}, figsize=(10, 2.5)
    )
    true_mag = axes[0].contourf(
        lon,
        lat,
        true_velocity_magnitude,
        cmap="cmo.speed",
        transform=ccrs.PlateCarree(),
    )
    skip = slice(None, None, 10)
    axes[0].quiver(
        lon[skip],
        lat[skip],
        u_true[skip, skip],
        v_true[skip, skip],
        transform=ccrs.PlateCarree(),
        scale=9,
        width=0.003,
        headwidth=4.5,
        color="black",
    )
    axes[0].coastlines()
    axes[0].set_xticks(np.arange(77.0, 99.0, 5), crs=ccrs.PlateCarree())
    axes[0].xaxis.set_major_formatter(cticker.LongitudeFormatter())
    axes[0].set_yticks(np.arange(4.0, 23.0, 5), crs=ccrs.PlateCarree())
    axes[0].yaxis.set_major_formatter(cticker.LatitudeFormatter())
    fig.colorbar(true_mag, ax=axes[0], format=FormatStrFormatter("%.1f"))
    axes[0].set_title("GLORYS")
    pred_mag = axes[1].contourf(
        lon,
        lat,
        pred_velocity_magnitude,
        cmap="cmo.speed",
        transform=ccrs.PlateCarree(),
    )
    skip = slice(None, None, 10)
    axes[1].quiver(
        lon[skip],
        lat[skip],
        u_pred[skip, skip],
        v_pred[skip, skip],
        transform=ccrs.PlateCarree(),
        scale=9,
        width=0.003,
        headwidth=4.5,
        color="black",
    )
    axes[1].coastlines()
    axes[1].set_xticks(np.arange(77.0, 99.0, 5), crs=ccrs.PlateCarree())
    axes[1].xaxis.set_major_formatter(cticker.LongitudeFormatter())
    fig.colorbar(true_mag, ax=axes[1], format=FormatStrFormatter("%.1f"))
    axes[1].set_title("AFNO")
    cmap_rel = LinearSegmentedColormap.from_list("white_red", [(1, 1, 1), (1, 0, 0)])
    error_85th_percentile = np.nanpercentile(error_velocity_magnitude[0, 0], 85)
    error_vmin = 0
    error_vmax = error_85th_percentile
    error_levels = np.round(np.linspace(error_vmin, error_vmax, 20), 10)
    error_mag = axes[2].contourf(
        lon,
        lat,
        error_velocity_magnitude,
        cmap=cmap_rel,
        transform=ccrs.PlateCarree(),
        levels=error_levels,
    )
    axes[2].coastlines()
    axes[2].set_xticks(np.arange(77.0, 99.0, 5), crs=ccrs.PlateCarree())
    axes[2].xaxis.set_major_formatter(cticker.LongitudeFormatter())
    cbar = fig.colorbar(error_mag, ax=axes[2])
    cbar.ax.yaxis.set_major_formatter(plt.FormatStrFormatter("%.3f"))
    axes[2].set_title("Relative Error")
    output_dir = f"plots/new_diff_{time}"
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
    filename_plot = os.path.join(output_dir, f"velocity.pdf")
    plt.savefig(filename_plot, dpi=300, bbox_inches="tight")
    plt.close()


def plot_variable_auto(
    true_data, pred_data, lon, lat, var_name, cmap, time, num_days, time_list
):
    true_vmin = np.nanmin([np.nanmin(d) for d in true_data])
    true_vmax = np.nanmax([np.nanmax(d) for d in true_data])
    fig, axes = plt.subplots(
        2,
        num_days + 1,
        subplot_kw={"projection": ccrs.PlateCarree()},
        figsize=(num_days + 4, 2.5),
        sharex=True,
        sharey=True,
    )
    fig.subplots_adjust(wspace=0.05, hspace=0.05)
    bay_of_bengal_extent = [77, 99, 4, 23]
    true = axes[0, 0].contourf(
        lon,
        lat,
        true_data[0][0, 0],
        cmap=cmap,
        transform=ccrs.PlateCarree(),
        levels=np.linspace(true_vmin, true_vmax, 10),
    )
    axes[0, 0].coastlines()
    axes[0, 0].set_extent(bay_of_bengal_extent, crs=ccrs.PlateCarree())
    axes[0, 0].set_title(f"Input({time_list[0]})")
    axes[1, 0].set_visible(False)
    for day in range(num_days):
        true = axes[0, day + 1].contourf(
            lon,
            lat,
            true_data[day + 1][0, 0],
            cmap=cmap,
            transform=ccrs.PlateCarree(),
            levels=np.linspace(true_vmin, true_vmax, 10),
        )
        axes[0, day + 1].coastlines()
        axes[0, day + 1].set_title(time_list[day + 1])
        pred = axes[1, day + 1].contourf(
            lon,
            lat,
            pred_data[day][0, 0],
            cmap=cmap,
            transform=ccrs.PlateCarree(),
            levels=np.linspace(true_vmin, true_vmax, 10),
        )
        axes[1, day + 1].coastlines()
    axes[0, 0].set_ylabel("CMEMS")
    fig.text(0.18, 0.28, "AFNO", va="center", rotation="vertical")
    for a in axes[1, :]:
        a.set_xticks(np.arange(77.0, 99.0, 8), crs=ccrs.PlateCarree())
        lon_formatter = cticker.LongitudeFormatter()
        a.xaxis.set_major_formatter(lon_formatter)
    for a in axes[:, 0]:
        a.set_yticks(np.arange(4.0, 23.0052281103605, 5), crs=ccrs.PlateCarree())
        lat_formatter = cticker.LatitudeFormatter()
        a.yaxis.set_major_formatter(lat_formatter)
    cbar_ax1 = fig.add_axes([0.905, 0.11, 0.01, 0.78])
    cbar = fig.colorbar(true, cax=cbar_ax1, orientation="vertical")
    cbar.ax.yaxis.set_major_formatter(plt.FormatStrFormatter("%.1f"))
    output_dir = f"plots/autoregressive/new_{time}"
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
    filename_plot = os.path.join(output_dir, f"{var_name.lower()}_auto_9days.pdf")
    plt.savefig(filename_plot, dpi=300, bbox_inches="tight")
    plt.close()


def plot_variable_auto_alternate(
    true_data, pred_data, lon, lat, var_name, cmap, time, num_days, time_list
):
    if var_name == "Temperature":
        true_vmin = 26.4
        true_vmax = 32.8
    elif var_name == "Salinity":
        true_vmin = 30.0
        true_vmax = 35.1
    else:
        true_vmin = 0.2
        true_vmax = 1.0
    all_rel_errors = []
    selected_indices = [0] + list(range(1, num_days + 1, 2))
    num_plots = len(selected_indices) - 1
    for idx in selected_indices[1:]:
        true_val = true_data[idx][0, 0]
        pred_val = pred_data[idx - 1][0, 0]
        rel_error = np.abs(pred_val - true_val) / (np.abs(true_val) + 1e-06)
        all_rel_errors.append(rel_error)
    all_rel_errors_stacked = np.stack(all_rel_errors)
    global_error_min = np.nanmin(all_rel_errors_stacked)
    global_error_85th = np.nanpercentile(all_rel_errors_stacked, 85)
    error_vmin = global_error_min
    error_vmax = global_error_85th
    print("error_min", error_vmin)
    print("error_max", error_vmax)
    fig, axes = plt.subplots(
        3,
        num_plots + 1,
        subplot_kw={"projection": ccrs.PlateCarree()},
        figsize=(num_plots + 3, 3.5),
        sharex=True,
        sharey=True,
    )
    fig.subplots_adjust(wspace=0.05, hspace=0.05)
    bay_of_bengal_extent = [77, 99, 4, 23]
    input_idx = selected_indices[0]
    true = axes[0, 0].contourf(
        lon,
        lat,
        true_data[input_idx][0, 0],
        cmap=cmap,
        transform=ccrs.PlateCarree(),
        levels=np.linspace(true_vmin, true_vmax, 9),
        extend="both",
    )
    axes[0, 0].coastlines()
    axes[0, 0].set_extent(bay_of_bengal_extent, crs=ccrs.PlateCarree())
    axes[0, 0].set_title(f"Input({time_list[input_idx]})")
    axes[1, 0].set_visible(False)
    axes[2, 0].set_visible(False)
    rel_error_vmax = 1.0
    cmap_rel = LinearSegmentedColormap.from_list("white_red", [(1, 1, 1), (1, 0, 0)])
    for i, idx in enumerate(selected_indices[1:]):
        true_val = true_data[idx][0, 0]
        pred_val = pred_data[idx - 1][0, 0]
        rel_error = np.abs(pred_val - true_val) / np.abs(true_val)
        axes[0, i + 1].contourf(
            lon,
            lat,
            true_val,
            cmap=cmap,
            transform=ccrs.PlateCarree(),
            levels=np.linspace(true_vmin, true_vmax, 9),
            extend="both",
        )
        axes[0, i + 1].coastlines()
        axes[0, i + 1].set_title(time_list[idx])
        axes[1, i + 1].contourf(
            lon,
            lat,
            pred_val,
            cmap=cmap,
            transform=ccrs.PlateCarree(),
            levels=np.linspace(true_vmin, true_vmax, 9),
            extend="both",
        )
        axes[1, i + 1].coastlines()
        error_levels = np.round(np.linspace(error_vmin, error_vmax, 5), 5)
        err = axes[2, i + 1].contourf(
            lon,
            lat,
            rel_error,
            cmap=cmap_rel,
            transform=ccrs.PlateCarree(),
            levels=error_levels,
            extend="both",
        )
        axes[2, i + 1].coastlines()
    axes[0, 0].set_ylabel("GLORYS")
    fig.text(0.23, 0.51, "AFNO", va="center", rotation="vertical")
    fig.text(0.23, 0.24, "Rel. Error", va="center", rotation="vertical")
    if var_name == "Temperature":
        fig.text(0.09, 0.24, "(a) SST", va="center", rotation="horizontal")
    elif var_name == "Salinity":
        fig.text(0.09, 0.24, "(b) SSS", va="center", rotation="horizontal")
    else:
        fig.text(0.09, 0.24, "(c) SSH", va="center", rotation="horizontal")
    for a in axes[2, :]:
        a.set_xticks(np.arange(77.0, 99.0, 8), crs=ccrs.PlateCarree())
        a.xaxis.set_major_formatter(cticker.LongitudeFormatter())
    for a in axes[:, 0]:
        a.set_yticks(np.arange(4.0, 23.0052281103605, 5), crs=ccrs.PlateCarree())
        a.yaxis.set_major_formatter(cticker.LatitudeFormatter())
    cbar_ax1 = fig.add_axes([0.91, 0.38, 0.01, 0.48])
    cbar = fig.colorbar(true, cax=cbar_ax1, orientation="vertical")
    cbar.ax.yaxis.set_major_formatter(plt.FormatStrFormatter("%.1f"))
    cbar_ax2 = fig.add_axes([0.91, 0.11, 0.01, 0.23])
    cbar2 = fig.colorbar(err, cax=cbar_ax2, orientation="vertical")
    cbar2.ax.yaxis.set_major_formatter(plt.FormatStrFormatter("%.3f"))
    output_dir = f"plots/autoregressive/new_{time}"
    os.makedirs(output_dir, exist_ok=True)
    filename_plot = os.path.join(
        output_dir, f"{var_name.lower()}_auto_alt_days_with_error.pdf"
    )
    plt.savefig(filename_plot, dpi=300, bbox_inches="tight")
    plt.close()


def plot_variable_auto_alternate_as(
    true_data, pred_data, lon, lat, var_name, cmap, time, num_days, time_list
):
    if var_name == "Temperature":
        true_vmin = 26.4
        true_vmax = 32.0
    elif var_name == "Salinity":
        true_vmin = 30.0
        true_vmax = 35.6
    else:
        true_vmin = 0.2
        true_vmax = 0.7
    all_rel_errors = []
    selected_indices = [0] + list(range(1, num_days + 1, 2))
    num_plots = len(selected_indices) - 1
    for idx in selected_indices[1:]:
        true_val = true_data[idx][0, 0]
        pred_val = pred_data[idx - 1][0, 0]
        rel_error = np.abs(pred_val - true_val) / (np.abs(true_val) + 1e-06)
        all_rel_errors.append(rel_error)
    all_rel_errors_stacked = np.stack(all_rel_errors)
    global_error_min = np.nanmin(all_rel_errors_stacked)
    global_error_85th = np.nanpercentile(all_rel_errors_stacked, 85)
    error_vmin = global_error_min
    error_vmax = global_error_85th
    print("error_min", error_vmin)
    print("error_max", error_vmax)
    fig, axes = plt.subplots(
        3,
        num_plots,
        subplot_kw={"projection": ccrs.PlateCarree()},
        figsize=(num_plots + 1, 3.25),
        sharex=True,
        sharey=True,
    )
    fig.subplots_adjust(wspace=0.05, hspace=0.05)
    bay_of_bengal_extent = [77, 99, 4, 23]
    input_idx = selected_indices[0]
    rel_error_vmax = 1.0
    cmap_rel = LinearSegmentedColormap.from_list("white_red", [(1, 1, 1), (1, 0, 0)])
    for i, idx in enumerate(selected_indices[1:]):
        true_val = true_data[idx][0, 0]
        pred_val = pred_data[idx - 1][0, 0]
        rel_error = np.abs(pred_val - true_val) / np.abs(true_val)
        true = axes[0, i].contourf(
            lon,
            lat,
            true_val,
            cmap=cmap,
            transform=ccrs.PlateCarree(),
            levels=np.linspace(true_vmin, true_vmax, 9),
            extend="both",
        )
        axes[0, i].coastlines()
        axes[0, i].set_title(time_list[idx])
        axes[1, i].contourf(
            lon,
            lat,
            pred_val,
            cmap=cmap,
            transform=ccrs.PlateCarree(),
            levels=np.linspace(true_vmin, true_vmax, 9),
            extend="both",
        )
        axes[1, i].coastlines()
        error_levels = np.round(np.linspace(error_vmin, error_vmax, 5), 5)
        err = axes[2, i].contourf(
            lon,
            lat,
            rel_error,
            cmap=cmap_rel,
            transform=ccrs.PlateCarree(),
            levels=error_levels,
            extend="both",
        )
        axes[2, i].coastlines()
    fig.text(0.1, 0.75, "GLORYS", va="center", rotation="vertical")
    fig.text(0.1, 0.5, "AFNO", va="center", rotation="vertical")
    fig.text(0.1, 0.23, "Rel. Error", va="center", rotation="vertical")
    cbar_ax1 = fig.add_axes([0.91, 0.38, 0.01, 0.48])
    cbar = fig.colorbar(true, cax=cbar_ax1, orientation="vertical")
    cbar.ax.yaxis.set_major_formatter(plt.FormatStrFormatter("%.1f"))
    cbar_ax2 = fig.add_axes([0.91, 0.11, 0.01, 0.23])
    cbar2 = fig.colorbar(err, cax=cbar_ax2, orientation="vertical")
    cbar2.ax.yaxis.set_major_formatter(plt.FormatStrFormatter("%.3f"))
    output_dir = f"plots/autoregressive/new_{time}"
    os.makedirs(output_dir, exist_ok=True)
    filename_plot = os.path.join(
        output_dir, f"{var_name.lower()}_auto_alt_days_with_error_as.pdf"
    )
    plt.savefig(filename_plot, dpi=300, bbox_inches="tight")
    plt.close()


def plot_variable_auto_alternate_new(
    true_data, pred_data, lon, lat, var_name, cmap, time, num_days, time_list
):
    if var_name == "Temperature":
        true_vmin = 19.5
        true_vmax = 31.5
    elif var_name == "Salinity":
        true_vmin = 25.6
        true_vmax = 32.0
    else:
        true_vmin = 0.2
        true_vmax = 1.1
    all_rel_errors = []
    selected_indices = [0] + list(range(1, num_days, 2))
    num_plots = len(selected_indices) - 1
    for idx in selected_indices[1:]:
        true_val = true_data[idx][0, 0]
        pred_val = pred_data[idx - 1][0, 0]
        rel_error = np.abs(pred_val - true_val) / (np.abs(true_val) + 1e-06)
        all_rel_errors.append(rel_error)
    all_rel_errors_stacked = np.stack(all_rel_errors)
    global_error_min = np.nanmin(all_rel_errors_stacked)
    global_error_85th = np.nanpercentile(all_rel_errors_stacked, 85)
    error_vmin = global_error_min
    error_vmax = global_error_85th
    print("error_min", error_vmin)
    print("error_max", error_vmax)
    fig, axes = plt.subplots(
        3,
        num_plots,
        subplot_kw={"projection": ccrs.PlateCarree()},
        figsize=(num_plots + 1, 3.5),
        sharex=True,
        sharey=True,
    )
    fig.subplots_adjust(wspace=0.05, hspace=0.05)
    bay_of_bengal_extent = [77, 99, 4, 23]
    input_idx = selected_indices[0]
    rel_error_vmax = 1.0
    cmap_rel = LinearSegmentedColormap.from_list("white_red", [(1, 1, 1), (1, 0, 0)])
    for i, idx in enumerate(selected_indices[1:]):
        true_val = true_data[idx + 1][0, 0]
        pred_val = pred_data[idx + 1][0, 0]
        rel_error = np.abs(pred_val - true_val) / np.abs(true_val)
        true = axes[0, i].contourf(
            lon,
            lat,
            true_val,
            cmap=cmap,
            transform=ccrs.PlateCarree(),
            levels=np.linspace(true_vmin, true_vmax, 9),
            extend="both",
        )
        axes[0, i].coastlines()
        axes[0, i].set_title(time_list[idx + 2])
        axes[1, i].contourf(
            lon,
            lat,
            pred_val,
            cmap=cmap,
            transform=ccrs.PlateCarree(),
            levels=np.linspace(true_vmin, true_vmax, 9),
            extend="both",
        )
        axes[1, i].coastlines()
        error_levels = np.round(np.linspace(error_vmin, error_vmax, 5), 5)
        err = axes[2, i].contourf(
            lon,
            lat,
            rel_error,
            cmap=cmap_rel,
            transform=ccrs.PlateCarree(),
            levels=error_levels,
            extend="both",
        )
        axes[2, i].coastlines()
    fig.text(0.1, 0.75, "GLORYS", va="center", rotation="vertical")
    fig.text(0.1, 0.5, "AFNO", va="center", rotation="vertical")
    fig.text(0.1, 0.23, "Rel. Error", va="center", rotation="vertical")
    for a in axes[2, :]:
        a.set_xticks(np.arange(77.0, 99.0, 8), crs=ccrs.PlateCarree())
        a.xaxis.set_major_formatter(cticker.LongitudeFormatter())
    cbar_ax1 = fig.add_axes([0.91, 0.38, 0.01, 0.48])
    cbar = fig.colorbar(true, cax=cbar_ax1, orientation="vertical")
    cbar.ax.yaxis.set_major_formatter(plt.FormatStrFormatter("%.1f"))
    cbar_ax2 = fig.add_axes([0.91, 0.11, 0.01, 0.23])
    cbar2 = fig.colorbar(err, cax=cbar_ax2, orientation="vertical")
    cbar2.ax.yaxis.set_major_formatter(plt.FormatStrFormatter("%.3f"))
    output_dir = f"plots/autoregressive/new_{time}"
    os.makedirs(output_dir, exist_ok=True)
    filename_plot = os.path.join(
        output_dir, f"{var_name.lower()}_auto_alt_days_with_error_new_3,5,7,9.pdf"
    )
    plt.savefig(filename_plot, dpi=300, bbox_inches="tight")
    plt.close()


def plot_velocity_auto(
    true_velocity_data, pred_velocity_data, lon, lat, time, num_days, time_list
):
    true_vmin = np.nanmin(
        [np.nanmin(np.sqrt(u**2 + v**2)) for u, v in true_velocity_data]
    )
    true_vmax = np.nanmax(
        [np.nanmax(np.sqrt(u**2 + v**2)) for u, v in true_velocity_data]
    )
    fig, axes = plt.subplots(
        2,
        num_days + 1,
        subplot_kw={"projection": ccrs.PlateCarree()},
        figsize=(num_days + 4, 2.5),
        sharex=True,
        sharey=True,
    )
    fig.subplots_adjust(wspace=0.05, hspace=0.05)
    bay_of_bengal_extent = [77, 99, 4, 23]
    u_true, v_true = true_velocity_data[0]
    true_velocity_magnitude = np.sqrt(u_true[0, 0] ** 2 + v_true[0, 0] ** 2)
    true_mag = axes[0, 0].contourf(
        lon,
        lat,
        true_velocity_magnitude,
        cmap="cmo.speed",
        transform=ccrs.PlateCarree(),
        levels=np.linspace(true_vmin, true_vmax, 10),
    )
    skip = slice(None, None, 15)
    axes[0, 0].quiver(
        lon[skip],
        lat[skip],
        u_true[0, 0][skip, skip],
        v_true[0, 0][skip, skip],
        transform=ccrs.PlateCarree(),
        scale=10,
        width=0.007,
        color="black",
    )
    axes[0, 0].coastlines()
    axes[0, 0].set_extent(bay_of_bengal_extent, crs=ccrs.PlateCarree())
    axes[0, 0].set_title(f"Input({time_list[0]})")
    axes[1, 0].set_visible(False)
    for day in range(num_days):
        u_true, v_true = true_velocity_data[day + 1]
        true_velocity_magnitude = np.sqrt(u_true[0, 0] ** 2 + v_true[0, 0] ** 2)
        true_mag = axes[0, day + 1].contourf(
            lon,
            lat,
            true_velocity_magnitude,
            cmap="cmo.speed",
            transform=ccrs.PlateCarree(),
            levels=np.linspace(true_vmin, true_vmax, 10),
        )
        axes[0, day + 1].quiver(
            lon[skip],
            lat[skip],
            u_true[0, 0][skip, skip],
            v_true[0, 0][skip, skip],
            transform=ccrs.PlateCarree(),
            scale=10,
            width=0.007,
            color="black",
        )
        axes[0, day + 1].coastlines()
        axes[0, day + 1].set_title(time_list[day + 1])
        u_pred, v_pred = pred_velocity_data[day]
        pred_velocity_magnitude = np.sqrt(u_pred[0, 0] ** 2 + v_pred[0, 0] ** 2)
        pred_mag = axes[1, day + 1].contourf(
            lon,
            lat,
            pred_velocity_magnitude,
            cmap="cmo.speed",
            transform=ccrs.PlateCarree(),
            levels=np.linspace(true_vmin, true_vmax, 10),
        )
        axes[1, day + 1].quiver(
            lon[skip],
            lat[skip],
            u_pred[0, 0][skip, skip],
            v_pred[0, 0][skip, skip],
            transform=ccrs.PlateCarree(),
            scale=10,
            width=0.007,
            color="black",
        )
        axes[1, day + 1].coastlines()
    axes[0, 0].set_ylabel("CMEMS")
    fig.text(0.18, 0.28, "AFNO", va="center", rotation="vertical")
    for a in axes[1, :]:
        a.set_xticks(np.arange(77.0, 99.0, 8), crs=ccrs.PlateCarree())
        lon_formatter = cticker.LongitudeFormatter()
        a.xaxis.set_major_formatter(lon_formatter)
    for a in axes[:, 0]:
        a.set_yticks(np.arange(4.0, 23.0, 5), crs=ccrs.PlateCarree())
        lat_formatter = cticker.LatitudeFormatter()
        a.yaxis.set_major_formatter(lat_formatter)
    cbar_ax1 = fig.add_axes([0.905, 0.11, 0.01, 0.78])
    cbar = fig.colorbar(true_mag, cax=cbar_ax1, orientation="vertical")
    cbar.ax.yaxis.set_major_formatter(plt.FormatStrFormatter("%.1f"))
    output_dir = f"plots/autoregressive/new_{time}"
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
    filename_plot = os.path.join(output_dir, f"velocity_auto_9days.pdf")
    plt.savefig(filename_plot, dpi=300, bbox_inches="tight")
    plt.close()


def plot_velocity_auto_alternative(
    true_velocity_data, pred_velocity_data, lon, lat, time, num_days, time_list
):
    skip = slice(None, None, 15)
    epsilon = 1e-06
    indices = range(0, num_days, 2)
    ncols = len(indices) + 1
    fig, axes = plt.subplots(
        3,
        ncols,
        subplot_kw={"projection": ccrs.PlateCarree()},
        figsize=(ncols + 2, 3.5),
        sharex=True,
        sharey=True,
    )
    fig.subplots_adjust(wspace=0.05, hspace=0.05)
    all_true_mags = [np.sqrt(u**2 + v**2) for u, v in true_velocity_data]
    true_vmin = 0.0
    true_vmax = 1.6
    extent = [77, 99, 4, 23]
    u0, v0 = true_velocity_data[0]
    mag0 = np.sqrt(u0[0, 0] ** 2 + v0[0, 0] ** 2)
    true = axes[0, 0].contourf(
        lon,
        lat,
        mag0,
        cmap="cmo.speed",
        transform=ccrs.PlateCarree(),
        levels=np.linspace(true_vmin, true_vmax, 9),
        extend="both",
    )
    axes[0, 0].quiver(
        lon[skip],
        lat[skip],
        u0[0, 0][skip, skip],
        v0[0, 0][skip, skip],
        transform=ccrs.PlateCarree(),
        scale=10,
        width=0.007,
        color="black",
    )
    axes[0, 0].coastlines()
    axes[0, 0].set_extent(extent)
    axes[0, 0].set_title(f"Input ({time_list[0]})")
    axes[1, 0].set_visible(False)
    axes[2, 0].set_visible(False)
    rel_error_vmax = 1.0
    cmap_rel = LinearSegmentedColormap.from_list("white_red", [(1, 1, 1), (1, 0, 0)])
    all_rel_errors = []
    for idx in indices:
        u_true, v_true = true_velocity_data[idx + 1]
        u_pred, v_pred = pred_velocity_data[idx]
        mag_true = np.sqrt(u_true[0, 0] ** 2 + v_true[0, 0] ** 2)
        mag_pred = np.sqrt(u_pred[0, 0] ** 2 + v_pred[0, 0] ** 2)
        rel_error = np.abs(mag_pred - mag_true) / mag_true
        all_rel_errors.append(rel_error)
    all_rel_errors_stacked = np.stack(all_rel_errors)
    global_error_min = np.nanmin(all_rel_errors_stacked)
    global_error_85th = np.nanpercentile(all_rel_errors_stacked, 85)
    error_vmin = global_error_min
    error_vmax = global_error_85th
    for idx, day in enumerate(indices):
        u_true, v_true = true_velocity_data[day + 1]
        u_pred, v_pred = pred_velocity_data[day]
        mag_true = np.sqrt(u_true[0, 0] ** 2 + v_true[0, 0] ** 2)
        mag_pred = np.sqrt(u_pred[0, 0] ** 2 + v_pred[0, 0] ** 2)
        rel_error = np.abs(mag_pred - mag_true) / (mag_true + epsilon)
        axes[0, idx + 1].contourf(
            lon,
            lat,
            mag_true,
            cmap="cmo.speed",
            transform=ccrs.PlateCarree(),
            levels=np.linspace(true_vmin, true_vmax, 9),
            extend="both",
        )
        axes[0, idx + 1].quiver(
            lon[skip],
            lat[skip],
            u_true[0, 0][skip, skip],
            v_true[0, 0][skip, skip],
            transform=ccrs.PlateCarree(),
            scale=10,
            width=0.007,
            color="black",
        )
        axes[0, idx + 1].coastlines()
        axes[0, idx + 1].set_title(time_list[day + 1])
        axes[1, idx + 1].contourf(
            lon,
            lat,
            mag_pred,
            cmap="cmo.speed",
            transform=ccrs.PlateCarree(),
            levels=np.linspace(true_vmin, true_vmax, 9),
            extend="both",
        )
        axes[1, idx + 1].quiver(
            lon[skip],
            lat[skip],
            u_pred[0, 0][skip, skip],
            v_pred[0, 0][skip, skip],
            transform=ccrs.PlateCarree(),
            scale=10,
            width=0.007,
            color="black",
        )
        axes[1, idx + 1].coastlines()
        error_levels = np.round(np.linspace(error_vmin, error_vmax, 5), 5)
        err_plot = axes[2, idx + 1].contourf(
            lon,
            lat,
            rel_error,
            cmap=cmap_rel,
            transform=ccrs.PlateCarree(),
            levels=error_levels,
            extend="both",
        )
        axes[2, idx + 1].coastlines()
    axes[0, 0].set_ylabel("GLORYS")
    fig.text(0.23, 0.51, "AFNO", va="center", rotation="vertical")
    fig.text(0.23, 0.24, "Rel. Error", va="center", rotation="vertical")
    fig.text(0.09, 0.24, "(d) SSC", va="center", rotation="horizontal")
    for a in axes[2, :]:
        a.set_xticks(np.arange(77.0, 99.0, 8), crs=ccrs.PlateCarree())
        a.xaxis.set_major_formatter(cticker.LongitudeFormatter())
    for a in axes[:, 0]:
        a.set_yticks(np.arange(4.0, 23.0, 5), crs=ccrs.PlateCarree())
        a.yaxis.set_major_formatter(cticker.LatitudeFormatter())
    cbar_ax1 = fig.add_axes([0.91, 0.38, 0.01, 0.48])
    cbar = fig.colorbar(true, cax=cbar_ax1, orientation="vertical")
    cbar.ax.yaxis.set_major_formatter(plt.FormatStrFormatter("%.1f"))
    cbar_ax = fig.add_axes([0.91, 0.11, 0.01, 0.23])
    cbar2 = fig.colorbar(err_plot, cax=cbar_ax, orientation="vertical")
    cbar2.ax.yaxis.set_major_formatter(plt.FormatStrFormatter("%.3f"))
    output_dir = f"plots/autoregressive/new_{time}"
    os.makedirs(output_dir, exist_ok=True)
    plt.savefig(
        os.path.join(output_dir, "velocity_auto_alt_days_with_error.pdf"),
        dpi=300,
        bbox_inches="tight",
    )
    plt.close()


def plot_velocity_auto_alternative_as(
    true_velocity_data, pred_velocity_data, lon, lat, time, num_days, time_list
):
    skip = slice(None, None, 10)
    epsilon = 1e-06
    indices = range(0, num_days, 2)
    ncols = len(indices)
    fig, axes = plt.subplots(
        3,
        ncols,
        subplot_kw={"projection": ccrs.PlateCarree()},
        figsize=(ncols + 1, 3.25),
        sharex=True,
        sharey=True,
    )
    fig.subplots_adjust(wspace=0.05, hspace=0.05)
    all_true_mags = [np.sqrt(u**2 + v**2) for u, v in true_velocity_data]
    true_vmin = 0.0
    true_vmax = 1.6
    extent = [77, 99, 4, 23]
    u0, v0 = true_velocity_data[0]
    mag0 = np.sqrt(u0[0, 0] ** 2 + v0[0, 0] ** 2)
    rel_error_vmax = 1.0
    cmap_rel = LinearSegmentedColormap.from_list("white_red", [(1, 1, 1), (1, 0, 0)])
    all_rel_errors = []
    for idx in indices:
        u_true, v_true = true_velocity_data[idx + 1]
        u_pred, v_pred = pred_velocity_data[idx]
        mag_true = np.sqrt(u_true[0, 0] ** 2 + v_true[0, 0] ** 2)
        mag_pred = np.sqrt(u_pred[0, 0] ** 2 + v_pred[0, 0] ** 2)
        rel_error = np.abs(mag_pred - mag_true) / mag_true
        all_rel_errors.append(rel_error)
    all_rel_errors_stacked = np.stack(all_rel_errors)
    global_error_min = np.nanmin(all_rel_errors_stacked)
    global_error_85th = np.nanpercentile(all_rel_errors_stacked, 85)
    error_vmin = global_error_min
    error_vmax = global_error_85th
    for idx, day in enumerate(indices):
        u_true, v_true = true_velocity_data[day + 1]
        u_pred, v_pred = pred_velocity_data[day]
        mag_true = np.sqrt(u_true[0, 0] ** 2 + v_true[0, 0] ** 2)
        mag_pred = np.sqrt(u_pred[0, 0] ** 2 + v_pred[0, 0] ** 2)
        rel_error = np.abs(mag_pred - mag_true) / (mag_true + epsilon)
        true = axes[0, idx].contourf(
            lon,
            lat,
            mag_true,
            cmap="cmo.speed",
            transform=ccrs.PlateCarree(),
            levels=np.linspace(true_vmin, true_vmax, 9),
            extend="both",
        )
        axes[0, idx].quiver(
            lon[skip],
            lat[skip],
            u_true[0, 0][skip, skip],
            v_true[0, 0][skip, skip],
            transform=ccrs.PlateCarree(),
            scale=9,
            width=0.003,
            headwidth=4.5,
            color="black",
        )
        axes[0, idx].coastlines()
        axes[0, idx].set_title(time_list[day + 1])
        axes[1, idx].contourf(
            lon,
            lat,
            mag_pred,
            cmap="cmo.speed",
            transform=ccrs.PlateCarree(),
            levels=np.linspace(true_vmin, true_vmax, 9),
            extend="both",
        )
        axes[1, idx].quiver(
            lon[skip],
            lat[skip],
            u_pred[0, 0][skip, skip],
            v_pred[0, 0][skip, skip],
            transform=ccrs.PlateCarree(),
            scale=9,
            width=0.003,
            headwidth=4.5,
            color="black",
        )
        axes[1, idx].coastlines()
        error_levels = np.round(np.linspace(error_vmin, error_vmax, 5), 5)
        err_plot = axes[2, idx].contourf(
            lon,
            lat,
            rel_error,
            cmap=cmap_rel,
            transform=ccrs.PlateCarree(),
            levels=error_levels,
            extend="both",
        )
        axes[2, idx].coastlines()
    fig.text(0.1, 0.75, "GLORYS", va="center", rotation="vertical")
    fig.text(0.1, 0.5, "AFNO", va="center", rotation="vertical")
    fig.text(0.1, 0.23, "Rel. Error", va="center", rotation="vertical")
    cbar_ax1 = fig.add_axes([0.91, 0.38, 0.01, 0.48])
    cbar = fig.colorbar(true, cax=cbar_ax1, orientation="vertical")
    cbar.ax.yaxis.set_major_formatter(plt.FormatStrFormatter("%.1f"))
    cbar_ax = fig.add_axes([0.91, 0.11, 0.01, 0.23])
    cbar2 = fig.colorbar(err_plot, cax=cbar_ax, orientation="vertical")
    cbar2.ax.yaxis.set_major_formatter(plt.FormatStrFormatter("%.3f"))
    output_dir = f"plots/autoregressive/new_{time}"
    os.makedirs(output_dir, exist_ok=True)
    plt.savefig(
        os.path.join(output_dir, "velocity_auto_alt_days_with_error_as.pdf"),
        dpi=300,
        bbox_inches="tight",
    )
    plt.close()


def plot_velocity_auto_alternative_new(
    true_velocity_data, pred_velocity_data, lon, lat, time, num_days, time_list
):
    skip = slice(None, None, 10)
    epsilon = 1e-06
    indices = range(0, num_days - 1, 2)
    ncols = len(indices)
    fig, axes = plt.subplots(
        3,
        ncols,
        subplot_kw={"projection": ccrs.PlateCarree()},
        figsize=(ncols + 1, 3.5),
        sharex=True,
        sharey=True,
    )
    fig.subplots_adjust(wspace=0.05, hspace=0.05)
    all_true_mags = [np.sqrt(u**2 + v**2) for u, v in true_velocity_data]
    true_vmin = 0.0
    true_vmax = 1.6
    extent = [77, 99, 4, 23]
    u0, v0 = true_velocity_data[0]
    mag0 = np.sqrt(u0[0, 0] ** 2 + v0[0, 0] ** 2)
    rel_error_vmax = 1.0
    cmap_rel = LinearSegmentedColormap.from_list("white_red", [(1, 1, 1), (1, 0, 0)])
    all_rel_errors = []
    for idx in indices:
        u_true, v_true = true_velocity_data[idx + 1]
        u_pred, v_pred = pred_velocity_data[idx]
        mag_true = np.sqrt(u_true[0, 0] ** 2 + v_true[0, 0] ** 2)
        mag_pred = np.sqrt(u_pred[0, 0] ** 2 + v_pred[0, 0] ** 2)
        rel_error = np.abs(mag_pred - mag_true) / mag_true
        all_rel_errors.append(rel_error)
    all_rel_errors_stacked = np.stack(all_rel_errors)
    global_error_min = np.nanmin(all_rel_errors_stacked)
    global_error_85th = np.nanpercentile(all_rel_errors_stacked, 85)
    error_vmin = global_error_min
    error_vmax = global_error_85th
    for idx, day in enumerate(indices):
        u_true, v_true = true_velocity_data[day]
        u_pred, v_pred = pred_velocity_data[day]
        mag_true = np.sqrt(u_true[0, 0] ** 2 + v_true[0, 0] ** 2)
        mag_pred = np.sqrt(u_pred[0, 0] ** 2 + v_pred[0, 0] ** 2)
        rel_error = np.abs(mag_pred - mag_true) / (mag_true + epsilon)
        true = axes[0, idx].contourf(
            lon,
            lat,
            mag_true,
            cmap="cmo.speed",
            transform=ccrs.PlateCarree(),
            levels=np.linspace(true_vmin, true_vmax, 9),
            extend="both",
        )
        axes[0, idx].quiver(
            lon[skip],
            lat[skip],
            u_true[0, 0][skip, skip],
            v_true[0, 0][skip, skip],
            transform=ccrs.PlateCarree(),
            scale=10,
            width=0.007,
            headwidth=4.5,
            color="black",
        )
        axes[0, idx].coastlines()
        axes[0, idx].set_title(time_list[day + 3])
        axes[1, idx].contourf(
            lon,
            lat,
            mag_pred,
            cmap="cmo.speed",
            transform=ccrs.PlateCarree(),
            levels=np.linspace(true_vmin, true_vmax, 9),
            extend="both",
        )
        axes[1, idx].quiver(
            lon[skip],
            lat[skip],
            u_pred[0, 0][skip, skip],
            v_pred[0, 0][skip, skip],
            transform=ccrs.PlateCarree(),
            scale=10,
            width=0.007,
            color="black",
        )
        axes[1, idx].coastlines()
        error_levels = np.round(np.linspace(error_vmin, error_vmax, 5), 5)
        err_plot = axes[2, idx].contourf(
            lon,
            lat,
            rel_error,
            cmap=cmap_rel,
            transform=ccrs.PlateCarree(),
            levels=error_levels,
            extend="both",
        )
        axes[2, idx].coastlines()
    fig.text(0.1, 0.75, "GLORYS", va="center", rotation="vertical")
    fig.text(0.1, 0.5, "AFNO", va="center", rotation="vertical")
    fig.text(0.1, 0.23, "Rel. Error", va="center", rotation="vertical")
    cbar_ax1 = fig.add_axes([0.91, 0.38, 0.01, 0.48])
    cbar = fig.colorbar(true, cax=cbar_ax1, orientation="vertical")
    cbar.ax.yaxis.set_major_formatter(plt.FormatStrFormatter("%.1f"))
    cbar_ax = fig.add_axes([0.91, 0.11, 0.01, 0.23])
    cbar2 = fig.colorbar(err_plot, cax=cbar_ax, orientation="vertical")
    cbar2.ax.yaxis.set_major_formatter(plt.FormatStrFormatter("%.3f"))
    output_dir = f"plots/autoregressive/new_{time}"
    os.makedirs(output_dir, exist_ok=True)
    plt.savefig(
        os.path.join(output_dir, "velocity_auto_alt_days_with_error_3,5,7,9.pdf"),
        dpi=300,
        bbox_inches="tight",
    )
    plt.close()


def plot_variable_auto_alternate_std(
    true_data,
    pred_data,
    lon,
    lat,
    var_name,
    cmap,
    time,
    num_days,
    time_list,
    pred_data_std,
):
    if var_name == "Temperature":
        true_vmin = 19.5
        true_vmax = 31.5
    elif var_name == "Salinity":
        true_vmin = 30.0
        true_vmax = 34.5
    else:
        true_vmin = 0.2
        true_vmax = 0.7
    all_rel_errors = []
    selected_indices = [0] + list(range(1, num_days + 1, 2))
    num_plots = len(selected_indices) - 1
    for idx in selected_indices[1:]:
        true_val = true_data[idx][0, 0]
        pred_val = pred_data[idx - 1][0, 0]
        rel_error = np.abs(pred_val - true_val) / (np.abs(true_val) + 1e-06)
        all_rel_errors.append(rel_error)
    all_rel_errors_stacked = np.stack(all_rel_errors)
    global_error_min = np.nanmin(all_rel_errors_stacked)
    global_error_85th = np.nanpercentile(all_rel_errors_stacked, 85)
    error_vmin = global_error_min
    error_vmax = global_error_85th
    print("error_min", error_vmin)
    print("error_max", error_vmax)
    all_std_stack = np.stack(pred_data_std)
    global_std_min = np.nanmin(all_std_stack)
    global_std_85th = np.nanpercentile(all_std_stack, 85)
    fig, axes = plt.subplots(
        4,
        num_plots + 1,
        subplot_kw={"projection": ccrs.PlateCarree()},
        figsize=(num_plots + 3, 4.5),
        sharex=True,
        sharey=True,
    )
    fig.subplots_adjust(wspace=0.05, hspace=0.05)
    bay_of_bengal_extent = [77, 99, 4, 23]
    input_idx = selected_indices[0]
    true = axes[0, 0].contourf(
        lon,
        lat,
        true_data[input_idx][0, 0],
        cmap=cmap,
        transform=ccrs.PlateCarree(),
        levels=np.linspace(true_vmin, true_vmax, 9),
        extend="both",
    )
    axes[0, 0].coastlines()
    axes[0, 0].set_extent(bay_of_bengal_extent, crs=ccrs.PlateCarree())
    axes[0, 0].set_title(f"Input({time_list[input_idx]})")
    axes[1, 0].set_visible(False)
    axes[2, 0].set_visible(False)
    axes[3, 0].set_visible(False)
    rel_error_vmax = 1.0
    cmap_rel = LinearSegmentedColormap.from_list("white_red", [(1, 1, 1), (1, 0, 0)])
    for i, idx in enumerate(selected_indices[1:]):
        true_val = true_data[idx][0, 0]
        pred_val = pred_data[idx - 1][0, 0]
        pred_val_std = pred_data_std[idx - 1][0, 0]
        rel_error = np.abs(pred_val - true_val) / np.abs(true_val)
        axes[0, i + 1].contourf(
            lon,
            lat,
            true_val,
            cmap=cmap,
            transform=ccrs.PlateCarree(),
            levels=np.linspace(true_vmin, true_vmax, 9),
            extend="both",
        )
        axes[0, i + 1].coastlines()
        axes[0, i + 1].set_title(time_list[idx])
        axes[1, i + 1].contourf(
            lon,
            lat,
            pred_val,
            cmap=cmap,
            transform=ccrs.PlateCarree(),
            levels=np.linspace(true_vmin, true_vmax, 9),
            extend="both",
        )
        axes[1, i + 1].coastlines()
        error_levels_std = np.round(np.linspace(global_std_min, global_std_85th, 5), 5)
        std = axes[2, i + 1].contourf(
            lon,
            lat,
            pred_val_std,
            cmap=cmap,
            transform=ccrs.PlateCarree(),
            levels=error_levels_std,
            extend="both",
        )
        axes[2, i + 1].coastlines()
        error_levels = np.round(np.linspace(error_vmin, error_vmax, 5), 5)
        err = axes[3, i + 1].contourf(
            lon,
            lat,
            rel_error,
            cmap=cmap_rel,
            transform=ccrs.PlateCarree(),
            levels=error_levels,
            extend="both",
        )
        axes[3, i + 1].coastlines()
    axes[0, 0].set_ylabel("GLORYS")
    fig.text(0.23, 0.6, "AFNO", va="center", rotation="vertical")
    fig.text(0.23, 0.2, "Rel. Error", va="center", rotation="vertical")
    fig.text(0.23, 0.4, "STD", va="center", rotation="vertical")
    if var_name == "Temperature":
        fig.text(0.09, 0.24, "(a) SST", va="center", rotation="horizontal")
    elif var_name == "Salinity":
        fig.text(0.09, 0.24, "(b) SSS", va="center", rotation="horizontal")
    else:
        fig.text(0.09, 0.24, "(c) SSH", va="center", rotation="horizontal")
    for a in axes[3, :]:
        a.set_xticks(np.arange(77.0, 99.0, 8), crs=ccrs.PlateCarree())
        a.xaxis.set_major_formatter(cticker.LongitudeFormatter())
    for a in axes[:, 0]:
        a.set_yticks(np.arange(4.0, 23.0052281103605, 5), crs=ccrs.PlateCarree())
        a.yaxis.set_major_formatter(cticker.LatitudeFormatter())
    cbar_ax1 = fig.add_axes([0.91, 0.5, 0.01, 0.38])
    cbar = fig.colorbar(true, cax=cbar_ax1, orientation="vertical")
    cbar.ax.yaxis.set_major_formatter(plt.FormatStrFormatter("%.1f"))
    cbar_ax2 = fig.add_axes([0.91, 0.11, 0.01, 0.18])
    cbar2 = fig.colorbar(err, cax=cbar_ax2, orientation="vertical")
    cbar2.ax.yaxis.set_major_formatter(plt.FormatStrFormatter("%.3f"))
    cbar_ax3 = fig.add_axes([0.91, 0.3, 0.01, 0.18])
    cbar3 = fig.colorbar(std, cax=cbar_ax3, orientation="vertical")
    cbar3.ax.yaxis.set_major_formatter(plt.FormatStrFormatter("%.3f"))
    output_dir = f"plots/autoregressive/new_{time}"
    os.makedirs(output_dir, exist_ok=True)
    filename_plot = os.path.join(
        output_dir, f"{var_name.lower()}_auto_alt_days_with_error_std.pdf"
    )
    plt.savefig(filename_plot, dpi=300, bbox_inches="tight")
    plt.close()


def plot_velocity_auto_alternative_std(
    true_velocity_data,
    pred_velocity_data,
    lon,
    lat,
    time,
    num_days,
    time_list,
    pred_velocity_data_std,
):
    skip = slice(None, None, 15)
    epsilon = 1e-06
    indices = range(0, num_days, 2)
    ncols = len(indices) + 1
    fig, axes = plt.subplots(
        4,
        ncols,
        subplot_kw={"projection": ccrs.PlateCarree()},
        figsize=(ncols + 2, 4.5),
        sharex=True,
        sharey=True,
    )
    fig.subplots_adjust(wspace=0.05, hspace=0.05)
    all_true_mags = [np.sqrt(u**2 + v**2) for u, v in true_velocity_data]
    true_vmin = 0.0
    true_vmax = 1.6
    extent = [77, 99, 4, 23]
    u0, v0 = true_velocity_data[0]
    mag0 = np.sqrt(u0[0, 0] ** 2 + v0[0, 0] ** 2)
    true = axes[0, 0].contourf(
        lon,
        lat,
        mag0,
        cmap="cmo.speed",
        transform=ccrs.PlateCarree(),
        levels=np.linspace(true_vmin, true_vmax, 9),
        extend="both",
    )
    axes[0, 0].quiver(
        lon[skip],
        lat[skip],
        u0[0, 0][skip, skip],
        v0[0, 0][skip, skip],
        transform=ccrs.PlateCarree(),
        scale=10,
        width=0.007,
        color="black",
    )
    axes[0, 0].coastlines()
    axes[0, 0].set_extent(extent)
    axes[0, 0].set_title(f"Input ({time_list[0]})")
    axes[1, 0].set_visible(False)
    axes[2, 0].set_visible(False)
    axes[3, 0].set_visible(False)
    rel_error_vmax = 1.0
    cmap_rel = LinearSegmentedColormap.from_list("white_red", [(1, 1, 1), (1, 0, 0)])
    all_rel_errors = []
    for idx in indices:
        u_true, v_true = true_velocity_data[idx + 1]
        u_pred, v_pred = pred_velocity_data[idx]
        mag_true = np.sqrt(u_true[0, 0] ** 2 + v_true[0, 0] ** 2)
        mag_pred = np.sqrt(u_pred[0, 0] ** 2 + v_pred[0, 0] ** 2)
        rel_error = np.abs(mag_pred - mag_true) / mag_true
        all_rel_errors.append(rel_error)
    all_rel_errors_stacked = np.stack(all_rel_errors)
    global_error_min = np.nanmin(all_rel_errors_stacked)
    global_error_85th = np.nanpercentile(all_rel_errors_stacked, 85)
    error_vmin = global_error_min
    error_vmax = global_error_85th
    all_std_stack = np.stack(pred_velocity_data_std)
    global_std_min = np.nanmin(all_std_stack)
    global_std_85th = np.nanpercentile(all_std_stack, 85)
    for idx, day in enumerate(indices):
        u_true, v_true = true_velocity_data[day + 1]
        u_pred, v_pred = pred_velocity_data[day]
        u_pred_std, v_pred_std = pred_velocity_data_std[day]
        mag_true = np.sqrt(u_true[0, 0] ** 2 + v_true[0, 0] ** 2)
        mag_pred = np.sqrt(u_pred[0, 0] ** 2 + v_pred[0, 0] ** 2)
        mag_pred_std = np.sqrt(u_pred_std[0, 0] ** 2 + v_pred_std[0, 0] ** 2)
        rel_error = np.abs(mag_pred - mag_true) / (mag_true + epsilon)
        axes[0, idx + 1].contourf(
            lon,
            lat,
            mag_true,
            cmap="cmo.speed",
            transform=ccrs.PlateCarree(),
            levels=np.linspace(true_vmin, true_vmax, 9),
            extend="both",
        )
        axes[0, idx + 1].quiver(
            lon[skip],
            lat[skip],
            u_true[0, 0][skip, skip],
            v_true[0, 0][skip, skip],
            transform=ccrs.PlateCarree(),
            scale=10,
            width=0.007,
            color="black",
        )
        axes[0, idx + 1].coastlines()
        axes[0, idx + 1].set_title(time_list[day + 1])
        axes[1, idx + 1].contourf(
            lon,
            lat,
            mag_pred,
            cmap="cmo.speed",
            transform=ccrs.PlateCarree(),
            levels=np.linspace(true_vmin, true_vmax, 9),
            extend="both",
        )
        axes[1, idx + 1].quiver(
            lon[skip],
            lat[skip],
            u_pred[0, 0][skip, skip],
            v_pred[0, 0][skip, skip],
            transform=ccrs.PlateCarree(),
            scale=10,
            width=0.007,
            color="black",
        )
        axes[1, idx + 1].coastlines()
        std = axes[2, idx + 1].contourf(
            lon,
            lat,
            mag_pred_std,
            cmap="cmo.speed",
            transform=ccrs.PlateCarree(),
            levels=np.linspace(global_std_min, global_std_85th, 5),
            extend="both",
        )
        axes[2, idx + 1].coastlines()
        error_levels = np.round(np.linspace(error_vmin, error_vmax, 5), 5)
        err_plot = axes[3, idx + 1].contourf(
            lon,
            lat,
            rel_error,
            cmap=cmap_rel,
            transform=ccrs.PlateCarree(),
            levels=error_levels,
            extend="both",
        )
        axes[3, idx + 1].coastlines()
    axes[0, 0].set_ylabel("GLORYS")
    fig.text(0.23, 0.6, "AFNO", va="center", rotation="vertical")
    fig.text(0.23, 0.2, "Rel. Error", va="center", rotation="vertical")
    fig.text(0.23, 0.4, "STD", va="center", rotation="vertical")
    fig.text(0.09, 0.24, "(d) SSC", va="center", rotation="horizontal")
    for a in axes[3, :]:
        a.set_xticks(np.arange(77.0, 99.0, 8), crs=ccrs.PlateCarree())
        a.xaxis.set_major_formatter(cticker.LongitudeFormatter())
    for a in axes[:, 0]:
        a.set_yticks(np.arange(4.0, 23.0, 5), crs=ccrs.PlateCarree())
        a.yaxis.set_major_formatter(cticker.LatitudeFormatter())
    cbar_ax1 = fig.add_axes([0.91, 0.5, 0.01, 0.38])
    cbar = fig.colorbar(true, cax=cbar_ax1, orientation="vertical")
    cbar.ax.yaxis.set_major_formatter(plt.FormatStrFormatter("%.1f"))
    cbar_ax2 = fig.add_axes([0.91, 0.11, 0.01, 0.18])
    cbar2 = fig.colorbar(err_plot, cax=cbar_ax2, orientation="vertical")
    cbar2.ax.yaxis.set_major_formatter(plt.FormatStrFormatter("%.3f"))
    cbar_ax3 = fig.add_axes([0.91, 0.3, 0.01, 0.18])
    cbar3 = fig.colorbar(std, cax=cbar_ax3, orientation="vertical")
    cbar3.ax.yaxis.set_major_formatter(plt.FormatStrFormatter("%.3f"))
    output_dir = f"plots/autoregressive/new_{time}"
    os.makedirs(output_dir, exist_ok=True)
    plt.savefig(
        os.path.join(output_dir, "velocity_auto_alt_days_with_error_std.pdf"),
        dpi=300,
        bbox_inches="tight",
    )
    plt.close()


def plot_velocity_auto_alternative_std_new(
    true_velocity_data,
    pred_velocity_data,
    lon,
    lat,
    time,
    num_days,
    time_list,
    pred_velocity_data_std,
):
    skip = slice(None, None, 10)
    epsilon = 1e-06
    indices = range(0, num_days, 2)
    ncols = len(indices)
    fig, axes = plt.subplots(
        2,
        ncols,
        subplot_kw={"projection": ccrs.PlateCarree()},
        figsize=(ncols + 2, 2.5),
        sharex=True,
        sharey=True,
    )
    fig.subplots_adjust(wspace=0.05, hspace=0.05)
    all_true_mags = [np.sqrt(u**2 + v**2) for u, v in true_velocity_data]
    true_vmin = 0.0
    true_vmax = 1.6
    extent = [77, 99, 4, 23]
    u0, v0 = true_velocity_data[0]
    mag0 = np.sqrt(u0[0, 0] ** 2 + v0[0, 0] ** 2)
    rel_error_vmax = 1.0
    cmap_rel = LinearSegmentedColormap.from_list("white_red", [(1, 1, 1), (1, 0, 0)])
    all_rel_errors = []
    for idx in indices:
        u_true, v_true = true_velocity_data[idx + 1]
        u_pred, v_pred = pred_velocity_data[idx]
        mag_true = np.sqrt(u_true[0, 0] ** 2 + v_true[0, 0] ** 2)
        mag_pred = np.sqrt(u_pred[0, 0] ** 2 + v_pred[0, 0] ** 2)
        rel_error = np.abs(mag_pred - mag_true) / mag_true
        all_rel_errors.append(rel_error)
    all_rel_errors_stacked = np.stack(all_rel_errors)
    global_error_min = np.nanmin(all_rel_errors_stacked)
    global_error_85th = np.nanpercentile(all_rel_errors_stacked, 85)
    error_vmin = global_error_min
    error_vmax = global_error_85th
    all_std_stack = np.stack(pred_velocity_data_std)
    global_std_min = np.nanmin(all_std_stack)
    global_std_85th = np.nanpercentile(all_std_stack, 85)
    for idx, day in enumerate(indices):
        u_true, v_true = true_velocity_data[day + 1]
        u_pred, v_pred = pred_velocity_data[day]
        u_pred_std, v_pred_std = pred_velocity_data_std[day]
        mag_true = np.sqrt(u_true[0, 0] ** 2 + v_true[0, 0] ** 2)
        mag_pred = np.sqrt(u_pred[0, 0] ** 2 + v_pred[0, 0] ** 2)
        mag_pred_std = np.sqrt(u_pred_std[0, 0] ** 2 + v_pred_std[0, 0] ** 2)
        rel_error = np.abs(mag_pred - mag_true) / (mag_true + epsilon)
        true = axes[0, idx].contourf(
            lon,
            lat,
            mag_pred,
            cmap="cmo.speed",
            transform=ccrs.PlateCarree(),
            levels=np.linspace(true_vmin, true_vmax, 9),
            extend="both",
        )
        axes[0, idx].quiver(
            lon[skip],
            lat[skip],
            u_pred[0, 0][skip, skip],
            v_pred[0, 0][skip, skip],
            transform=ccrs.PlateCarree(),
            scale=9,
            width=0.004,
            headwidth=4.5,
            color="black",
        )
        axes[0, idx].coastlines()
        axes[0, idx].set_title(time_list[day + 1])
        error_levels_std = np.round(np.linspace(global_std_min, global_std_85th, 30), 6)
        std = axes[1, idx].contourf(
            lon,
            lat,
            mag_pred_std,
            cmap="cmo.speed",
            transform=ccrs.PlateCarree(),
            levels=error_levels_std,
            extend="both",
        )
        axes[1, idx].coastlines()
    fig.text(0.1, 0.7, "Mean", va="center", rotation="vertical")
    fig.text(0.1, 0.3, "STD", va="center", rotation="vertical")
    cbar_ax1 = fig.add_axes([0.91, 0.5, 0.01, 0.37])
    cbar = fig.colorbar(true, cax=cbar_ax1, orientation="vertical")
    cbar.ax.yaxis.set_major_formatter(plt.FormatStrFormatter("%.1f"))
    ticks = np.linspace(true_vmin, true_vmax, 6)
    cbar.set_ticks(ticks)
    cbar_ax3 = fig.add_axes([0.91, 0.11, 0.01, 0.37])
    cbar3 = fig.colorbar(std, cax=cbar_ax3, orientation="vertical")
    cbar3.ax.yaxis.set_major_formatter(plt.FormatStrFormatter("%.3f"))
    ticks = np.linspace(global_std_min, global_std_85th, 6)
    cbar3.set_ticks(ticks)
    output_dir = f"plots/autoregressive/new_{time}"
    os.makedirs(output_dir, exist_ok=True)
    plt.savefig(
        os.path.join(output_dir, "velocity_auto_alt_days_with_error_std_new.pdf"),
        dpi=300,
        bbox_inches="tight",
    )
    plt.close()


def plot_variable_auto_alternate_std_new(
    true_data,
    pred_data,
    lon,
    lat,
    var_name,
    cmap,
    time,
    num_days,
    time_list,
    pred_data_std,
):
    if var_name == "Temperature":
        true_vmin = 26.4
        true_vmax = 32.0
    elif var_name == "Salinity":
        true_vmin = 30.0
        true_vmax = 35.6
    else:
        true_vmin = 0.3
        true_vmax = 0.9
    all_rel_errors = []
    selected_indices = [0] + list(range(1, num_days + 1, 2))
    num_plots = len(selected_indices) - 1
    for idx in selected_indices[1:]:
        true_val = true_data[idx][0, 0]
        pred_val = pred_data[idx - 1][0, 0]
        rel_error = np.abs(pred_val - true_val) / (np.abs(true_val) + 1e-06)
        all_rel_errors.append(rel_error)
    all_rel_errors_stacked = np.stack(all_rel_errors)
    global_error_min = np.nanmin(all_rel_errors_stacked)
    global_error_85th = np.nanpercentile(all_rel_errors_stacked, 85)
    error_vmin = global_error_min
    error_vmax = global_error_85th
    print("error_min", error_vmin)
    print("error_max", error_vmax)
    all_std_stack = np.stack(pred_data_std)
    global_std_min = np.nanmin(all_std_stack)
    global_std_85th = np.nanpercentile(all_std_stack, 85)
    fig, axes = plt.subplots(
        2,
        num_plots,
        subplot_kw={"projection": ccrs.PlateCarree()},
        figsize=(num_plots + 2, 2.5),
        sharex=True,
        sharey=True,
    )
    fig.subplots_adjust(wspace=0.05, hspace=0.05)
    bay_of_bengal_extent = [77, 99, 4, 23]
    input_idx = selected_indices[0]
    rel_error_vmax = 1.0
    cmap_rel = LinearSegmentedColormap.from_list("white_red", [(1, 1, 1), (1, 0, 0)])
    for i, idx in enumerate(selected_indices[1:]):
        true_val = true_data[idx][0, 0]
        pred_val = pred_data[idx - 1][0, 0]
        pred_val_std = pred_data_std[idx - 1][0, 0]
        rel_error = np.abs(pred_val - true_val) / np.abs(true_val)
        true = axes[0, i].contourf(
            lon,
            lat,
            pred_val,
            cmap=cmap,
            transform=ccrs.PlateCarree(),
            levels=np.linspace(true_vmin, true_vmax, 9),
            extend="both",
        )
        axes[0, i].coastlines()
        axes[0, i].set_title(time_list[idx])
        error_levels_std = np.round(np.linspace(global_std_min, global_std_85th, 30), 6)
        std = axes[1, i].contourf(
            lon,
            lat,
            pred_val_std,
            cmap=cmap,
            transform=ccrs.PlateCarree(),
            levels=error_levels_std,
            extend="both",
        )
        axes[1, i].coastlines()
    fig.text(0.1, 0.7, "Mean", va="center", rotation="vertical")
    fig.text(0.1, 0.3, "STD", va="center", rotation="vertical")
    cbar_ax1 = fig.add_axes([0.91, 0.5, 0.01, 0.37])
    cbar = fig.colorbar(true, cax=cbar_ax1, orientation="vertical")
    cbar.ax.yaxis.set_major_formatter(plt.FormatStrFormatter("%.1f"))
    ticks = np.linspace(true_vmin, true_vmax, 6)
    cbar.set_ticks(ticks)
    cbar_ax3 = fig.add_axes([0.91, 0.11, 0.01, 0.37])
    cbar3 = fig.colorbar(std, cax=cbar_ax3, orientation="vertical")
    cbar3.ax.yaxis.set_major_formatter(plt.FormatStrFormatter("%.3f"))
    ticks = np.linspace(global_std_min, global_std_85th, 6)
    cbar3.set_ticks(ticks)
    output_dir = f"plots/autoregressive/new_{time}"
    os.makedirs(output_dir, exist_ok=True)
    filename_plot = os.path.join(
        output_dir, f"{var_name.lower()}_auto_alt_days_with_error_std_new.pdf"
    )
    plt.savefig(filename_plot, dpi=300, bbox_inches="tight")
    plt.close()
