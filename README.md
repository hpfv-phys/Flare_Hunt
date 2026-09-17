# Stellar Flare Detection and Analysis with 'FlareHunt'

Stellar flares are sudden, intense bursts of energy from a star's surface, releasing radiation across the electromagnetic spectrum. Detecting and characterizing these events is crucial for understanding stellar magnetic activity, its impact on planetary atmospheres, and space weather. Analyzing data from space telescopes like TESS (Transiting Exoplanet Survey Satellite) allows us to study these phenomena in detail.

This project introduces FlareHunt, a Python tool designed for detecting and analyzing stellar flares from light curve data. The tool processes light curves, normalizes the underlying stellar activity trend, and identifies flare events based on user-defined parameters. It provides a suite of visualization and analysis functions to examine flare properties, such as duration, amplitude, and estimated energy, using an example light curve from the star AU Mic.

## Dataset

The data used in this project is sourced from the Mikulski Archive for Space Telescopes (MAST) and accessed via the lightkurve Python library. Light curves from NASA's TESS (Transiting Exoplanet Survey Satellite) mission are particularly well-suited for this task due to their high cadence and precision.

In the example notebook, we analyze data for AU Mic (TIC 441420236) for TESS Sectors 1 and 27. The data consists of a series of brightness measurements over time, in which flares appear as rapid, transient increases in flux.

 
## Detection Methodology

- The FlareHunt tool uses a multi-step process to robustly detect flares:


    - Light Curve Pre-processing: Multiple light curves are cleaned of NaN values and normalized to a baseline flux of 1.

    - Detrending: A Savitzky-Golay filter is applied to each light curve to model the slow, intrinsic variability of the star (e.g., due to rotation). The detrended "flat" light curve is created by dividing the original flux by this trend.

    - Residual Analysis: The detection is performed on the residuals of the detrended light curve, obtained by subtracting a median-filtered baseline. This helps to isolate rapid changes.

    - Flare Identification: Flares are identified by finding consecutive data points that rise above a detection threshold (sigma_det). The detection is confirmed if the peak exceeds a higher SNR threshold (snr_threshold). The start and end of the flare are determined by tracing the residual back down to a lower tail threshold (sigma_low).

    - False Positive Filtering: An optional check_shape parameter ensures that detected events are not overly symmetric (rise time < decay time), which is characteristic of true flares.

## Features
- Different features available for the user, such as:

    - Flexible Detection: Core detection parameters (thresholds, consecutive points, shape check) are fully configurable.

    - Multiple Methods: Includes a "custom" method and an implementation of the "FWHM" method (based on Full Width Half Measure) for defining flare duration.

    - Data Analysis: Provides a create_flares_table method to generate a pandas DataFrame with key flare properties (time, amplitude, duration, and energy).

    - Energy Estimation: Estimates the total energy of each flare in ergs by modeling the emission as a blackbody.

    - Visualization: A comprehensive set of plotting tools to view light curves, detrended data, detected flares, and detailed zoom-ins of individual events.

## Code and Implementation

- The project is contained in two main files:

     - FlareHunt.py: The main Python module. It defines the FlareHunt class, which encapsulates all the data loading, processing, detection, and analysis methods. It also includes a FlareEnergyCalculator class for estimating flare energies.

     - Stellar_Flares.ipynb: A Jupyter Notebook that demonstrates the application of the FlareHunt tool. It guides the user through the process of:

        1. Searching for and downloading TESS data using lightkurve.

        2. Initializing the FlareHunt object.

        3. Normalizing the flux and visualizing the long-term trend.

        4. Running the flare detection algorithm.

        5. Plotting the detected flares on the residual light curve.

        6. Generating and displaying a detailed table of the detected flare events.

        7. Creating a distribution analysis of the flare properties.

## Results

The FlareHunt tool successfully detected 173 flares in the analyzed light curves. Below is an example of a highly significant flare (ID 12) detected in the data for Sector 1, showing the integrated area of the flare and the original signal alongside the long-term trend.
Flare Zoom-in and Area Integration

(place for images)

- The FlareHunt tool provides a solid foundation for stellar flare analysis. Future work could include:

    - Cross-validation with Other Instruments: Correlating detected flares with observations from other instruments (e.g., X-ray or radio telescopes) to gain multi-wavelength insights.

    - Application to Large Datasets: Applying the tool to a large sample of stars to study statistical properties of flares as a function of stellar type and age.

    - Machine Learning Classification: Using the extracted flare features to train a machine learning model to classify different types of stellar variability or to differentiate between flares and other artifacts.

**This work demonstrates a practical application of astronomical time-series analysis, providing a valuable tool for researchers interested in stellar activity.**