<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/banner-dark.jpg">
  <img src="figures/banner-light.jpg" alt="Modes of extreme rainfall over Indonesia, 1980 to 2020. Project, Institut Teknologi Bandung, 2024.">
</picture>

This project tests whether the annual maximum of daily rainfall over Indonesia follows a large-scale pattern, and whether that pattern repeats at a regular interval. It applies principal component analysis (PCA) and wavelet analysis to 41 years of data.

I started this project in 2024 during my BSc in Meteorology at Institut Teknologi Bandung. The code here is a later rewrite with a corrected method.

## Where the heaviest days fall

![Mean annual maximum daily rainfall, 1980 to 2020](figures/mean_maximum.png)

The wettest day of an average year brings about 70 mm at a typical grid cell. The highest values lie along coasts that face the open sea, such as western Sumatra, north-western Borneo, the eastern Malay Peninsula and the eastern Philippines. The analysis below looks at how these annual maxima vary from one year to the next.

## Main results

No single pattern dominates. The first four modes explain 6.9%, 6.3%, 5.9% and 4.8% of the variance, and their sampling errors overlap, so they cannot be treated as separate physical patterns. Annual maximum rainfall is a very local quantity. One storm can set the value for a grid cell, so weak large-scale modes are a plausible outcome.

No period is statistically significant over the whole record either. The strongest signal in mode 1 has a period of about 9 years, but it stays below the 95% level for red noise. Mode 4 comes close to that level at a period of about 3 years. Short bursts at periods of 2 to 4 years do pass the test in modes 3 and 4, but they cover about 5% of the reliable area, which is what chance alone would give.

![Variance explained by each mode](figures/variance.png)

![Spatial patterns and scores of the first four modes](figures/modes.png)

*Each map shows the rainfall anomaly for one standard deviation of the score below it. Dashed lines are national borders.*

![Wavelet power of the four mode scores](figures/wavelets.png)

*Black contours mark power above the 95% level. Hatching marks the cone of influence, where the ends of the record affect the result.*

## Method

1. Remove the linear trend at every grid cell.
2. Run an S-mode PCA, with years as samples and grid cells as variables. Cells are weighted by the square root of the cosine of latitude.
3. Estimate the sampling error of each mode with the rule of North et al. (1982).
4. Compute the Morlet wavelet spectrum of each score and test it against red noise, following Torrence and Compo (1998).

### What changed from the first version

| First version | This version |
|---|---|
| Grid cells as samples, which removes the regional mean of every year | Years as samples |
| No area weights | Weights based on latitude |
| Fixed lag-1 autocorrelation of 0.72 in the wavelet test | Estimated from each series (0 to 0.39) |
| One wavelet scale per octave | Eight scales per octave |
| Modes chosen from the scree plot by eye | Sampling error reported for each mode |

## Run it

```bash
pip install -r requirements.txt
pytest                                              # uses synthetic data
python scripts/run_analysis.py annual_maximum.nc    # writes results/ and figures/
```

The input is a NetCDF file with one variable in mm per day and the dimensions `time`, `lat` and `lon`. The first run downloads a coastline from Natural Earth.

## Data

Rainfall comes from MSWEP (Multi-Source Weighted-Ensemble Precipitation) at 0.1° resolution, for 95 to 141°E and 15°S to 15°N. The rainfall file is not included. MSWEP is available from [GloH2O](https://www.gloh2o.org/mswep/) for non-commercial use under CC BY-NC 4.0. The figures and the files in `results/` are derived from it and carry the same terms.

## Limitations

- The record has 41 years, so periods longer than about 10 years can barely be tested.
- The domain covers sea and neighbouring countries as well as Indonesia.
- The year 1980 has a very large score in modes 1 to 3 and has a strong influence on them.
- Several patterns contain round spots of high values. They may come from single storms or from the way the dataset blends rain gauges. This was not tested.
- Links to climate drivers such as the El Niño-Southern Oscillation were not tested.

## References

- Beck, H. E., et al. (2019). MSWEP V2 global 3-hourly 0.1° precipitation: methodology and quantitative assessment. *Bulletin of the American Meteorological Society*, 100, 473-500. [doi:10.1175/BAMS-D-17-0138.1](https://doi.org/10.1175/BAMS-D-17-0138.1)
- North, G. R., et al. (1982). Sampling errors in the estimation of empirical orthogonal functions. *Monthly Weather Review*, 110, 699-706.
- Torrence, C., and Compo, G. P. (1998). A practical guide to wavelet analysis. *Bulletin of the American Meteorological Society*, 79, 61-78.

## Author

Shulhan Al Khalidy. The code is released under the [MIT Licence](LICENSE).
