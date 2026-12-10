# FlareHunt: Stellar Flare Detection and Energetic Analysis

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![Data Source](https://img.shields.io/badge/Data-NASA%20TESS%20%7C%20MAST-informational.svg)](https://archive.stsci.edu/)

> **Academic Context:** This project was developed as part of an **Undergraduate Research Project**, focusing on astronomical time-series analysis and stellar magnetic activity using space-based photometry. It was originally in a group repository, and soon migrated into a personal repository.
**FlareHunt** is an object-oriented Python toolkit for preprocessing light curves, removing long-term stellar variability, detecting stellar flare candidates, and estimating flare durations, equivalent durations, and bolometric energies. It is demonstrated using photometric observations of the young active M-dwarf **AU Mic (TIC 441420236)** from NASA's **Transiting Exoplanet Survey Satellite (TESS)**.

---

## Table of Contents

- [Scientific & Academic Context](#scientific--academic-context)
- [Dataset](#dataset)
- [Methodology](#methodology)
- [Key Features](#key-features)
- [Repository Structure](#repository-structure)
- [Installation & Usage](#installation--usage)
- [Results & Visualizations](#results--visualizations)
- [Future Work](#future-work)
- [License](#license)

---

## Scientific & Academic Context

Stellar flares are rapid, energetic releases of magnetic energy in stellar atmospheres that produce broadband emission enhancements across light curves. Characterizing their frequency, duration, and energy distribution is essential for understanding stellar dynamos, angular momentum evolution, and space weather conditions around exoplanets.

This repository was built during an research initiative to provide a clean, reproducible pipeline for exploring high-cadence photometric time series and comparing flare-window definitions in astrophysical literature.

---

## Dataset

Light curves are retrieved from the **Mikulski Archive for Space Telescopes (MAST)** via [`lightkurve`](https://docs.lightkurve.org/). TESS is well suited for flare studies due to its continuous monitoring and short cadences (such as 120 s and 20 s).

In the reference notebook (`Stellar_Flares.ipynb`), the workflow is demonstrated on **AU Mic (TIC 441420236)** using **SPOC** light curves across **TESS Sectors 1 and 27** (including both 120 s and 20 s cadence products).

---

## Methodology

`FlareHunt` processes each light curve through the following stages:

1. **Cleaning & Normalization:** Input `lightkurve.LightCurve` objects have `NaN` values removed, are normalized to a baseline flux near unity, and have their median cadence (exposure time) inferred automatically.
2. **Gap-Aware Detrending (`normalize_flux`):** Light curves are split across data gaps (`gap_factor * dt`) so discontinuities do not distort trend fitting. Each segment is flattened using a **Savitzky–Golay** filter (`lightkurve.LightCurve.flatten`) to remove slow rotational modulation and instrumental drifts.
3. **Residual Computation (`_residual`):** A slow background is subtracted from the detrended flux via a **median filter** (with window size scaled by cadence in days, minimum odd cadence count), isolating sharp flare features while suppressing residual low-frequency variations.
4. **Edge & Gap Masking (`_edge_mask`):** Cadences near the start/end of the baseline (0.1% of total duration) and within a buffer around large time gaps are masked to reduce boundary artifacts.
5. **Candidate Detection & Windowing (`detect_flares`):**
   - **`custom` method:** Requires `min_consecutive` (default `3`) points above `sigma_det * sigma` (default `3.0σ`), a peak above `snr_threshold * sigma` (default `3.0σ`) using sigma-clipped statistics, expands outward until the residual drops below `sigma_low * sigma` (default `2.0σ`), and optionally checks flare asymmetry (`check_shape=True`, requiring rise time shorter than decay time).
   - **`davenport` method:** Uses looser default thresholds (`2.5σ` detection/peak, `1.5σ` tail, `min_consecutive=2`), merges nearby detections separated by up to 2 cadences, and integrates flare windows up to `fwhm_tail_factor` times the Full Width at Half Maximum (FWHM) after the peak.
6. **Energetics (`FlareEnergyCalculator`):** Computes equivalent duration (in seconds) via trapezoidal integration of the residual flux over the flare window, converts it to estimated bolometric energy (in erg) using stellar radius (`R_star_solar`), effective temperature (`T_eff`), and Stefan–Boltzmann luminosity, and optionally applies a Planck blackbody bandpass correction (`bandpass_nm` and `T_flare`).

---

## Key Features

- **Multi-Curve Handling:** Instantiates once over a list of light curves with custom titles, tracking sector and inferred exposure time per curve.
- **Configurable Detection Modes:** Supports both `custom` and `davenport` detection/integration strategies with customizable sigma thresholds, gap buffers, and shape filtering.
- **Catalogues & Summary Tables:** Generates per-flare dictionaries (`get_all_flares_data`), formatted pandas tables (`create_flares_table`), and per-sector summary statistics (`FlareEnergyCalculator.get_summary`).
- **Diagnostic Visualizations:** Includes plots for raw/normalized light curves (`plot_lightcurves`), Savitzky–Golay trend overlays (`plot_trend`), detrended curves (`plot_all`), residual threshold detections (`plot_flares`), single-event zooms (`zoom_flare`, `plot_flare_idx`), and property histograms (`plot_flares_distribution`).

---
## Installation & Usage

### Requirements

Install the main scientific Python dependencies:

```bash
pip install numpy pandas matplotlib lightkurve scipy astropy jupyter
```

### Quick Example

```python
import lightkurve as lk
from flarehunt import FlareHunt

# 1. Search and download TESS light curves for AU Mic (TIC 441420236)
search = lk.search_lightcurve("TIC 441420236", author="SPOC", sector=[1, 27])
lcs = search.download_all()

# 2. Initialize FlareHunt, detrend, and detect flares
titles = [f"Sector {lc.sector} ({lc.meta.get('EXPTIME', 'N/A')}s)" for lc in lcs]
fh = FlareHunt(lcs, titles=titles)
fh.normalize_flux()
fh.detect_flares(method="custom")

# 3. Build a flare table and plot results
flares_df = fh.create_flares_table(R_star_solar=0.82, T_eff=3665, T_flare=9000)
print(flares_df.head())

fh.plot_flares()
fh.plot_flare_idx(sector=1, desired_peak=1, object_name="AU Mic")
fh.plot_flares_distribution(R_star_solar=0.82, T_eff=3665, T_flare=9000)
```

---

## Results & Visualizations

In the reference run on AU Mic (TESS Sectors 1 and 27), `FlareHunt` detects flare events across the analyzed light curves and compares property distributions between the `custom` and `davenport` methods.

> **How to add your images:** Save plots from `Stellar_Flares.ipynb` into an `assets/` folder in your repository (for example using `plt.savefig("assets/flare_zoom.png", dpi=300, bbox_inches="tight")` before `plt.show()`), commit `assets/`, and keep the image links below.

### Savitzky–Golay Trend & Detrending
![Savitzky–Golay Trend Overlay](Assets/trend.png)

### Residual Light Curve & Detected Peaks
![Detected Flares on Residual Light Curve](Assets/flares.png)

### Single-Flare Zoom & Integrated Window
![Flare Zoom and Integrated Area](Assets/area.png)

### Distribution of Flare Properties (`custom` vs. `davenport`)
![Distribution of Flare Properties](Assets/distributions.png)

---

## Future Work

- **Multi-Wavelength Follow-Up:** Cross-match detected optical flares with X-ray, ultraviolet, or radio observations to study atmospheric heating and coronal counterparts.
- **Larger Stellar Samples:** Scale the pipeline across broader catalogs of M dwarfs and other active stars to investigate flare rates and energies by spectral type and age.
- **Automated Classification & Injection-Recovery:** Quantify detection completeness and false-positive rates via synthetic flare injection-recovery tests, and explore machine learning models to separate true flares from instrumental or transit artifacts.

---

## License

This project is licensed under the **MIT License** — see the [LICENSE](LICENSE) file for details.