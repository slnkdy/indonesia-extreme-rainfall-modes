"""S-mode principal component analysis of a (time, lat, lon) field."""

import numpy as np
import xarray as xr


def detrend(field):
    """Remove the linear trend and the time mean at every grid cell."""
    steps = field.assign_coords(time=np.arange(field.sizes["time"], dtype=float))
    fit = steps.polyfit("time", 1).polyfit_coefficients
    anomalies = steps - xr.polyval(steps["time"], fit)
    return anomalies.assign_coords(time=field["time"])


def principal_components(anomalies, n_modes=4):
    """Decompose anomalies, with time steps as samples and grid cells as variables.

    Cells are weighted by the square root of cos(latitude), so equal areas count
    equally. Returns a dataset with

    * ``pattern``: rainfall anomaly (mm) for one standard deviation of the score
    * ``score``: standardised time series of each mode
    * ``variance``: share of total variance (%), for all modes
    * ``variance_error``: sampling error of that share after North et al. (1982)
    """
    stacked = anomalies.stack(cell=("lat", "lon")).dropna("cell")
    weights = np.sqrt(np.cos(np.deg2rad(stacked["lat"])))
    matrix = (stacked * weights).transpose("time", "cell").values
    matrix = matrix - matrix.mean(axis=0)

    u, s, _ = np.linalg.svd(matrix, full_matrices=False)
    share = 100 * s**2 / np.sum(s**2)
    n_time = matrix.shape[0]

    scores = u[:, :n_modes] * np.sqrt(n_time - 1)
    patterns = scores.T @ stacked.transpose("time", "cell").values / (n_time - 1)

    # The sign of a mode is arbitrary. Make the area-mean pattern positive.
    sign = np.where((patterns * weights.values**2).sum(axis=1) < 0, -1, 1)
    modes = np.arange(1, n_modes + 1)
    pattern = xr.DataArray(
        patterns * sign[:, None],
        dims=("mode", "cell"),
        coords={"mode": modes, "cell": stacked["cell"]},
    ).unstack("cell")
    return xr.Dataset(
        {
            "pattern": pattern.reindex(lat=anomalies.lat, lon=anomalies.lon),
            "score": (("time", "mode"), scores * sign),
            "variance": ("rank", share),
            "variance_error": ("rank", share * np.sqrt(2 / n_time)),
        },
        coords={"time": anomalies["time"], "rank": np.arange(1, share.size + 1)},
    )
