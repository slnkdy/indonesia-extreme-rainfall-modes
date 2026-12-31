"""Find the main modes of annual maximum daily rainfall and test their periodicity.

    python scripts/run_analysis.py path/to/annual_maximum.nc

The file needs one variable with the dimensions time, lat and lon, in mm per day.
"""

import argparse
import sys
from pathlib import Path

import cartopy.crs as ccrs
import cartopy.feature as cfeature
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xarray as xr
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import ScalarFormatter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from rainfall_modes.pca import detrend, principal_components
from rainfall_modes.wavelet import wavelet_spectrum

N_MODES = 4
BLUE, INK, MUTED, GRID = "#257de0", "#191919", "#666666", "#e4e3dd"
plt.rcParams.update(
    {"font.size": 10, "text.color": INK, "axes.labelcolor": MUTED,
     "xtick.color": MUTED, "ytick.color": MUTED, "axes.edgecolor": GRID,
     "axes.spines.top": False, "axes.spines.right": False}
)


def plot_mean(rainfall, path):
    """Average of the 41 yearly maxima at every grid cell."""
    mean = rainfall.mean("time")
    fig = plt.figure(figsize=(11, 6.6))
    ax = fig.add_subplot(projection=ccrs.PlateCarree())
    colours = ["#f7fafd", "#b9d6f5", "#5a9ce6", "#1f64b4", "#0b2c5a"]
    cmap = LinearSegmentedColormap.from_list("rain", colours)
    image = ax.pcolormesh(rainfall["lon"], rainfall["lat"], mean, cmap=cmap, shading="gouraud",
                          vmin=float(mean.quantile(0.02)), vmax=float(mean.quantile(0.98)),
                          rasterized=True)
    ax.coastlines("50m", linewidth=0.8, color=INK)
    ax.add_feature(cfeature.BORDERS.with_scale("50m"), linewidth=0.9, edgecolor=INK, linestyle="--")
    ax.spines["geo"].set_edgecolor(GRID)
    ax.set_title("Mean annual maximum daily rainfall, 1980 to 2020", loc="left",
                 fontsize=13, fontweight="bold")
    bar = fig.colorbar(image, ax=ax, shrink=0.8, pad=0.02, extend="both", label="mm per day")
    bar.outline.set_visible(False)
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def plot_variance(result, path, n=15):
    fig, ax = plt.subplots(figsize=(7, 3.6))
    ax.errorbar(result["rank"][:n], result["variance"][:n], result["variance_error"][:n],
                fmt="o", color=BLUE, ecolor=MUTED, elinewidth=1, capsize=3)
    ax.set(xlabel="Mode", ylabel="Variance explained (%)", ylim=(0, None))
    ax.set_title("Variance explained, with sampling error (North et al., 1982)", loc="left", fontweight="bold")
    ax.grid(axis="y", color=GRID)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def plot_modes(result, years, path):
    """Two modes per row, each with its map above its score."""
    fig = plt.figure(figsize=(13, 11.6), layout="constrained")
    grid = fig.add_gridspec(5, 2, height_ratios=[2.7, 1, 2.7, 1, 0.1])
    limit = float(np.nanpercentile(np.abs(result["pattern"]), 99))
    for i in range(N_MODES):
        row, column = 2 * (i // 2), i % 2
        ax = fig.add_subplot(grid[row, column], projection=ccrs.PlateCarree())
        image = ax.pcolormesh(result["lon"], result["lat"], result["pattern"][i], shading="gouraud",
                              cmap="RdBu", vmin=-limit, vmax=limit, rasterized=True)
        ax.coastlines("50m", linewidth=0.7, color=INK)
        ax.add_feature(cfeature.BORDERS.with_scale("50m"), linewidth=0.9, edgecolor=INK, linestyle="--")
        ax.spines["geo"].set_edgecolor(GRID)
        ax.set_title(f"Mode {i + 1} ({float(result['variance'][i]):.1f}% of variance)",
                     loc="left", fontweight="bold", fontsize=13)

        ax = fig.add_subplot(grid[row + 1, column])
        ax.axhline(0, color=MUTED, linewidth=0.8)
        ax.plot(years, result["score"][:, i], color=BLUE, linewidth=2)
        ax.set_xlim(years[0], years[-1])
        ax.set_ylabel("Score (SD)")
        ax.grid(axis="y", color=GRID)
    fig.colorbar(image, cax=fig.add_subplot(grid[4, :]), orientation="horizontal", extend="both",
                 label="Rainfall anomaly for a score of one standard deviation (mm)")
    fig.savefig(path, dpi=140)
    plt.close(fig)


def plot_wavelets(spectra, years, path):
    fig, axes = plt.subplots(N_MODES, 2, figsize=(11, 2.6 * N_MODES), sharey=True,
                             width_ratios=[3, 1], layout="constrained")
    top = max(s.power.max() for s in spectra)
    for i, (spectrum, (ax, side)) in enumerate(zip(spectra, axes)):
        image = ax.contourf(years, spectrum.period, spectrum.power,
                            levels=np.arange(0, np.ceil(top) + 1), cmap="Blues")
        ax.contour(years, spectrum.period, spectrum.power / spectrum.threshold[:, None],
                   levels=[1], colors=INK, linewidths=1.2)
        ax.fill_between(years, np.maximum(spectrum.cone, spectrum.period[0]),
                        spectrum.period[-1], facecolor="white", alpha=0.6,
                        hatch="///", edgecolor=MUTED, linewidth=0)
        ax.set_yscale("log", base=2)
        ax.set_ylim(spectrum.period[-1], spectrum.period[0])
        ax.yaxis.set_major_formatter(ScalarFormatter())
        ax.set_ylabel("Period (years)")
        ax.set_title(f"Mode {i + 1}", loc="left", fontweight="bold")

        side.plot(spectrum.global_power, spectrum.period, color=BLUE, linewidth=2,
                  label="Time mean")
        side.plot(spectrum.global_threshold, spectrum.period, "--", color=MUTED,
                  linewidth=1.2, label="95% level")
        side.set_xlim(0, None)
        side.grid(axis="x", color=GRID)
    axes[0, 1].legend(frameon=False, loc="lower left", bbox_to_anchor=(0, 1), ncols=2,
                      fontsize=9, borderaxespad=0.2, handlelength=1.5)
    axes[-1, 1].set_xlabel("Power / variance")
    fig.colorbar(image, ax=axes[:, 0], shrink=0.4, label="Power / variance", location="bottom")
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("rainfall", help="NetCDF file with annual maximum daily rainfall")
    args = parser.parse_args()

    rainfall = xr.open_dataarray(args.rainfall).astype("float64")
    years = rainfall["time"].dt.year.values
    result = principal_components(detrend(rainfall), N_MODES)
    spectra = [wavelet_spectrum(result["score"][:, i]) for i in range(N_MODES)]

    rows = []
    for i, s in enumerate(spectra):
        inside = s.period[:, None] <= s.cone[None, :]
        peak = int(s.global_power.argmax())
        rows.append(
            {
                "mode": i + 1,
                "variance_percent": float(result["variance"][i]),
                "sampling_error_percent": float(result["variance_error"][i]),
                "lag1_autocorrelation": s.lag1,
                "peak_period_years": s.period[peak],
                "peak_is_significant": bool(s.global_power[peak] > s.global_threshold[peak]),
                "significant_share_of_reliable_area": float(
                    (s.power > s.threshold[:, None])[inside].mean()
                ),
            }
        )
    summary = pd.DataFrame(rows).round(3)
    scores = result["score"].to_pandas().set_axis(years).round(4)
    scores.columns = [f"mode_{m}" for m in scores.columns]

    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "figures").mkdir(exist_ok=True)
    summary.to_csv(ROOT / "results" / "modes_summary.csv", index=False)
    scores.to_csv(ROOT / "results" / "mode_scores.csv", index_label="year")
    plot_mean(rainfall, ROOT / "figures" / "mean_maximum.png")
    plot_variance(result, ROOT / "figures" / "variance.png")
    plot_modes(result, years, ROOT / "figures" / "modes.png")
    plot_wavelets(spectra, years, ROOT / "figures" / "wavelets.png")
    print(summary.T.to_string(header=False))


if __name__ == "__main__":
    main()
