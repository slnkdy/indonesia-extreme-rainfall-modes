"""Morlet wavelet power spectrum with a red-noise test (Torrence and Compo, 1998)."""

from dataclasses import dataclass

import numpy as np
from scipy.stats import chi2

OMEGA0 = 6.0
FOURIER_FACTOR = 4 * np.pi / (OMEGA0 + np.sqrt(2 + OMEGA0**2))
DECORRELATION = 2.32  # factor for time averaging of the Morlet wavelet


@dataclass
class WaveletSpectrum:
    period: np.ndarray
    power: np.ndarray  # (period, time), in units of the series variance
    threshold: np.ndarray  # power needed for significance at each period
    cone: np.ndarray  # longest reliable period at each time
    global_power: np.ndarray  # time mean of the power
    global_threshold: np.ndarray
    lag1: float


def lag1_autocorrelation(series):
    x = np.asarray(series, dtype=float) - np.mean(series)
    return float(np.sum(x[1:] * x[:-1]) / np.sum(x**2))


def wavelet_spectrum(series, dt=1.0, dj=0.125, level=0.95):
    """Wavelet power of an evenly spaced series.

    The background is red noise with the lag-1 autocorrelation of the series.
    A negative estimate is replaced by zero, which is white noise.
    """
    x = np.asarray(series, dtype=float)
    n = x.size
    x = (x - x.mean()) / x.std()
    lag1 = max(lag1_autocorrelation(x), 0.0)

    smallest = 2 * dt / FOURIER_FACTOR
    n_scales = int(np.log2(n * dt / 2 / smallest) / dj) + 1
    scale = smallest * 2 ** (dj * np.arange(n_scales))
    period = scale * FOURIER_FACTOR

    # Pad with zeros to limit wrap-around, then convolve in Fourier space.
    n_pad = 2 ** int(np.ceil(np.log2(n)) + 1)
    omega = 2 * np.pi * np.fft.fftfreq(n_pad, dt)
    daughter = (
        np.sqrt(2 * np.pi * scale[:, None] / dt)
        * np.pi**-0.25
        * np.exp(-((scale[:, None] * omega - OMEGA0) ** 2) / 2)
        * (omega > 0)
    )
    power = np.abs(np.fft.ifft(np.fft.fft(x, n_pad) * daughter, axis=1)[:, :n]) ** 2

    background = (1 - lag1**2) / (
        1 + lag1**2 - 2 * lag1 * np.cos(2 * np.pi * dt / period)
    )
    dof = 2 * np.sqrt(1 + (n * dt / (DECORRELATION * scale)) ** 2)
    edge_distance = dt * np.minimum(np.arange(n), np.arange(n)[::-1])
    return WaveletSpectrum(
        period=period,
        power=power,
        threshold=background * chi2.ppf(level, 2) / 2,
        cone=FOURIER_FACTOR / np.sqrt(2) * edge_distance,
        global_power=power.mean(axis=1),
        global_threshold=background * chi2.ppf(level, dof) / dof,
        lag1=lag1,
    )
