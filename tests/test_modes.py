import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import xarray as xr

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rainfall_modes.pca import detrend, principal_components
from rainfall_modes.wavelet import wavelet_spectrum


def field(values):
    n, ny, nx = values.shape
    return xr.DataArray(
        values,
        dims=("time", "lat", "lon"),
        coords={
            "time": pd.date_range("1980", periods=n, freq="YS"),
            "lat": np.linspace(10, -10, ny),
            "lon": np.linspace(95, 140, nx),
        },
    )


def test_detrend_removes_a_linear_trend():
    trend = np.arange(20.0)[:, None, None] * np.ones((20, 3, 4)) + 5
    assert np.allclose(detrend(field(trend)), 0, atol=1e-9)


def test_recovers_a_known_pattern():
    rng = np.random.default_rng(1)
    pattern = np.linspace(1, 6, 30).reshape(5, 6)
    signal = rng.standard_normal(60)
    signal = (signal - signal.mean()) / signal.std(ddof=1)
    data = field(signal[:, None, None] * pattern + rng.normal(0, 0.1, (60, 5, 6)))
    result = principal_components(data, 2)
    assert float(result.variance[0]) > 98
    assert np.allclose(result.pattern[0], pattern, atol=0.1)
    assert np.corrcoef(result.score[:, 0], signal)[0, 1] > 0.99
    assert float(result.variance.sum()) == pytest.approx(100)


def test_missing_cells_stay_missing():
    values = np.random.default_rng(2).standard_normal((20, 3, 4))
    values[:, 1, 2] = np.nan
    result = principal_components(field(values), 1)
    assert np.isnan(result.pattern[0]).values.sum() == 1


def test_wavelet_finds_the_period_of_a_sine():
    t = np.arange(128)
    spectrum = wavelet_spectrum(np.sin(2 * np.pi * t / 8))
    assert spectrum.period[spectrum.global_power.argmax()] == pytest.approx(8, rel=0.05)


def test_white_noise_has_unit_mean_power_and_few_false_alarms():
    rng = np.random.default_rng(3)
    spectra = [wavelet_spectrum(rng.standard_normal(256)) for _ in range(40)]
    short = spectra[0].period < 16
    assert np.mean([s.power[short].mean() for s in spectra]) == pytest.approx(1, abs=0.1)
    rate = np.mean([(s.power > s.threshold[:, None])[short].mean() for s in spectra])
    assert 0.02 < rate < 0.08
