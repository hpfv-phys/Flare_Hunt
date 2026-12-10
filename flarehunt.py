import warnings
# Filter userwarning coming from Oktopus, since it's no longer needed
warnings.filterwarnings("ignore", category=UserWarning, module="lightkurve")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import lightkurve as lk

from scipy.constants import sigma, h, c, k
from scipy.ndimage import median_filter
from scipy.integrate import trapezoid

from astropy.stats import sigma_clipped_stats
from matplotlib.ticker import MaxNLocator


# Main class
class FlareHunt:
    """
    Detect and analyse stellar flares in one or more light curves.

    Parameters
    ----------
    lightcurves : list of lightkurve.LightCurve
        Input light curves. NaNs are removed and each curve is normalised.
    titles : list of str, optional
        Human-readable labels for each light curve. Defaults to
        ``"Light curve N"``.
    """

    def __init__(self, lightcurves, titles=None):
        # Store cleaned/normalised light curves and their labels.
        self.lightcurves = [lc.remove_nans().normalize() for lc in lightcurves]
        self.titles = titles or [f"Light curve {i + 1}" for i in range(len(lightcurves))]

        # Convenience arrays: time, flux, sector and exposure time.
        self.time = [lc.time.value for lc in self.lightcurves]
        self.flux = [lc.flux.value for lc in self.lightcurves]
        self.sector = [getattr(lc, "sector", None) for lc in lightcurves]
        self.exposition = [self._infer_exposition(lc) for lc in self.lightcurves]

        # Detrending outputs (populated by ``normalize_flux``).
        self.trend = self.trend_large = self.flux_detrended = None

        # Detection outputs (populated by ``detect_flares``).
        self.id_flares = self.flare_ranges = self.plot_ranges = None
        self.median = self.sigma = self.threshold_high = self.threshold_low = []

        # Default detection method; can be overridden per call.
        self.method = "custom"

    # Light-curve utilities
    def _infer_exposition(self, lc):
        """Infer the cadence (in seconds) from the median time step."""
        t = np.array(lc.time.value)
        if len(t) < 2:
            return None
        dt = np.median(np.diff(t)) * 24 * 3600  # days -> seconds
        # Snap to the standard TESS cadences when close enough.
        for target, tol in [(20, 2), (120, 5)]:
            if abs(dt - target) < tol:
                return target
        return int(round(dt))

    @staticmethod
    def _median_window(dt, days=0.3, minimum=5):
        """Return an odd, at-least-``minimum`` median-filter window (cadences)."""
        w = int(days / dt)
        if w % 2 == 0:
            w += 1
        return max(w, minimum)

    def _residual(self, flux, dt):
        """
        Remove a slow-moving background using a median filter.

        The residual preserves flare-like features while suppressing
        low-frequency stellar variability.
        """
        w = self._median_window(dt)
        return flux - median_filter(flux, size=w)

    @staticmethod
    def _edge_mask(time, dt, gap_factor, gap_buffer_factor):
        """
        Boolean mask of cadences to ignore during detection.

        Two kinds of regions are masked:

        * the first/last 0.1 % of the time baseline (edge effects);
        * a buffer around any data gap larger than ``gap_factor * dt``.
        """
        total = time[-1] - time[0]
        mask = (time < time[0] + total * 0.001) | (time > time[-1] - total * 0.001)

        gaps = np.where(np.diff(time) > gap_factor * dt)[0]
        for gi in gaps:
            mask |= (time >= time[gi] - gap_buffer_factor * dt) & \
                    (time <= time[gi + 1] + gap_buffer_factor * dt)
        return mask

    @staticmethod
    def _expand_threshold(residual, p_idx, thr_low, edge_mask):
        """
        Grow an event around ``p_idx`` until the residual drops below
        ``thr_low`` or an edge is reached.
        """
        s = p_idx
        while s > 0 and residual[s - 1] > thr_low and not edge_mask[s - 1]:
            s -= 1
        e = p_idx
        n = len(residual)
        while e < n - 1 and residual[e + 1] > thr_low and not edge_mask[e + 1]:
            e += 1
        return s, e

    @staticmethod
    def _fwhm_indices(residual, p_idx, s_idx, edge_mask):
        """
        Return the indices bounding the full-width-half-maximum of the event
        whose peak is ``p_idx``.
        """
        n, half = len(residual), residual[p_idx] / 2
        r = p_idx
        while r > s_idx and residual[r] > half:
            r -= 1
        d = p_idx
        while d < n - 1 and residual[d] > half and not edge_mask[d]:
            d += 1
        return r, d, half

    def _range_for_peak(self, time, residual, edge_mask, p_idx, dt, thr_low,
                        method, fwhm_tail_factor=6.0):
        """
        Determine the integration window ``(start, end)`` for a flare.

        * ``custom``    : expand until the residual falls below ``thr_low``.
        * ``davenport`` : start at threshold crossing, end ``fwhm_tail_factor``
                          FWHM after the peak.
        """
        s, _ = self._expand_threshold(residual, p_idx, thr_low, edge_mask)

        if method == "custom":
            _, e = self._expand_threshold(residual, p_idx, thr_low, edge_mask)
            return s, e

        ir, id_, _ = self._fwhm_indices(residual, p_idx, s, edge_mask)
        fwhm = max(time[id_] - time[ir], dt)
        t_end = time[p_idx] + fwhm_tail_factor * fwhm
        e = p_idx
        while e < len(time) and time[e] < t_end and not edge_mask[e]:
            e += 1
        return s, min(e, len(time) - 1)

    def _prepare_curve(self, idx, gap_factor=5, gap_buffer_factor=5):
        """Return pre-processed arrays for a single light curve."""
        t = np.array(self.time[idx])
        f = np.array(self.flux_detrended[idx])
        dt = np.nanmedian(np.diff(t))
        res = self._residual(f, dt)
        em = self._edge_mask(t, dt, gap_factor, gap_buffer_factor)
        _, _, std = sigma_clipped_stats(res, sigma=3.0, maxiters=10)
        return t, f, res, em, dt, std

    def _find_curve_index(self, sector, exposition):
        """Locate the index of the light curve matching ``sector``/``exposition``."""
        if sector is None and exposition is None:
            return 0
        for i, (s, e) in enumerate(zip(self.sector, self.exposition)):
            if sector is not None and s != sector:
                continue
            if exposition is not None and (e is None or abs(e - exposition) > 1):
                continue
            return i
        print(f"No curve found for sector={sector}, exposure={exposition}. "
              f"Falling back to the first one.")
        return 0

    def _resolve_method(self, method):
        """Resolve ``None`` to the instance default method."""
        return self.method if method is None else method

    # Basic plots
    def plot_lightcurves(self, figsize=(14, 6), color="k", alpha=0.7):
        """Plot each normalised input light curve."""
        for lc, title in zip(self.lightcurves, self.titles):
            fig, ax = plt.subplots(figsize=figsize)
            lc.normalize().plot(ax=ax, color=color, alpha=alpha)
            ax.set_title(title)
            ax.set_xlabel("Time [days - BTJD]")
            ax.set_ylabel("Normalised flux")
            plt.tight_layout()
            plt.show()

    def plot_trend(self, figsize=(14, 6), color_raw='k', color_trend='r',
                   alpha=0.8, lw_raw=0.8, lw_trend=1.2):
        """Overlay the Savitzky–Golay trend on top of the raw flux."""
        if self.trend is None:
            raise RuntimeError("Call normalize_flux() first.")
        for t, f, tr, title in zip(self.time, self.flux, self.trend, self.titles):
            plt.figure(figsize=figsize)
            plt.plot(t, f, color=color_raw, lw=lw_raw, alpha=alpha,
                     label='Normalised flux')
            plt.plot(t, tr, color=color_trend, lw=lw_trend,
                     label='Trend (Savitzky–Golay)')
            plt.title(title)
            plt.xlabel("Time [days - BTJD]")
            plt.ylabel("Flux")
            plt.legend()
            plt.tight_layout()
            plt.show()

    def plot_all(self, figsize=(14, 6), color='k', linewidth=0.8):
        """Plot all detrended light curves."""
        if self.flux_detrended is None:
            raise ValueError("Call normalize_flux() first.")
        for t, f, title in zip(self.time, self.flux_detrended, self.titles):
            plt.figure(figsize=figsize)
            plt.plot(t, f, color=color, lw=linewidth)
            plt.title(title)
            plt.xlabel("Time [days - BTJD]")
            plt.ylabel("Detrended flux")
            plt.tight_layout()
            plt.show()

    # Detrending
    def normalize_flux(self, window_long_min=701, polyorder=3,
                       outlier_sigma=3.0, niters=5, gap_factor=5):
        """
        Detrend each light curve using a Savitzky–Golay filter.

        Segments separated by data gaps are flattened independently so that
        gaps do not bias the trend.
        """
        self.trend_large, self.flux_detrended = [], []
        self.trend = self.trend_large

        for t_arr, f_arr in zip(self.time, self.flux):
            dt_min = np.nanmedian(np.diff(t_arr)) * 24 * 60

            # Split at data gaps.
            gaps = np.where(np.diff(t_arr) > gap_factor * np.nanmedian(np.diff(t_arr)))[0] + 1
            segs_t = np.split(t_arr, gaps)
            segs_f = np.split(f_arr, gaps)

            tr, fl = [], []
            for ts, fs in zip(segs_t, segs_f):
                if len(ts) < 10:  # Too few points: fall back to a constant
                    tr_seg = np.full_like(fs, np.nanmedian(fs))
                    tr.append(tr_seg)
                    fl.append(fs / tr_seg)
                    continue

                lc = lk.LightCurve(time=ts, flux=fs)

                # Window length in cadences, forced odd and within bounds.
                w = int(window_long_min / dt_min)
                if w % 2 == 0:
                    w += 1
                if w >= len(ts):
                    w = len(ts) - 1 if len(ts) % 2 == 0 else len(ts)
                if w <= polyorder:
                    w = polyorder + 3

                lc_flat, lc_trend = lc.flatten(
                    window_length=w, polyorder=polyorder, sigma=outlier_sigma,
                    niters=niters, return_trend=True, break_tolerance=None,
                )
                tr.append(lc_trend.flux.value)
                fl.append(lc_flat.flux.value)

            self.trend_large.append(np.concatenate(tr))
            self.flux_detrended.append(np.concatenate(fl))

    # Candidate detection (one method per private function)
    def _detect_candidates_custom(self, f, time_arr, sigma_det, sigma_low,
                                  snr_threshold, min_consecutive, check_shape,
                                  gap_factor, gap_buffer_factor):
        """
        Strict, shape-aware detector.

        A candidate is accepted when:

        - at least "min_consecutive" consecutive cadences exceed "sigma_det * sigma"
        - the peak exceeds ``snr_threshold * sigma``;
        - the rise is shorter than the decay.
        """
        dt = np.nanmedian(np.diff(time_arr))
        res = self._residual(f, dt)
        em = self._edge_mask(time_arr, dt, gap_factor, gap_buffer_factor)
        _, med, std = sigma_clipped_stats(res, sigma=3.0, maxiters=10)

        s_det = 3.0 if sigma_det is None else sigma_det
        s_high = 3.0 if snr_threshold is None else snr_threshold
        s_low = 2.0 if sigma_low is None else sigma_low
        min_c = 3 if min_consecutive is None else min_consecutive

        thr_det = s_det * std
        thr_high = s_high * std
        thr_low = s_low * std

        peaks, s_list, e_list = [], [], []
        i, n = 0, len(f)
        while i < n - (min_c - 1):
            seg = res[i:i + min_c]
            if (not em[i] and np.all(seg > thr_det)
                    and not np.any(em[i:i + min_c])):
                # Expand right and left at the lower threshold.
                te = i + min_c
                while te < n and res[te] > thr_low and not em[te]:
                    te += 1
                s = i
                while s > 0 and res[s - 1] > thr_low and not em[s - 1]:
                    s -= 1
                p = s + np.argmax(res[s:te])
                if res[p] > thr_high:
                    if (not check_shape
                            or (time_arr[p] - time_arr[s])
                            < (time_arr[te - 1] - time_arr[p])):
                        peaks.append(p)
                        s_list.append(s)
                        e_list.append(te - 1)
                i = te
            else:
                i += 1

        stats = {"median": med, "sigma": std, "thr_high": thr_high,
                 "thr_low": thr_low, "residual": res, "dt_median": dt, "n": n}
        return np.array(peaks, dtype=int), s_list, e_list, stats

    def _detect_candidates_davenport(self, f, time_arr, sigma_det, sigma_low,
                                     snr_threshold, min_consecutive, check_shape,
                                     gap_factor, gap_buffer_factor):
        """
        Looser detector inspired by Davenport (2016).

        Uses lower thresholds and merges adjacent candidate windows that are
        separated by at most two cadences.
        """
        dt = np.nanmedian(np.diff(time_arr))
        res = self._residual(f, dt)
        em = self._edge_mask(time_arr, dt, gap_factor, gap_buffer_factor)
        _, med, std = sigma_clipped_stats(res, sigma=3.0, maxiters=10)

        s_det = 2.5 if sigma_det is None else sigma_det
        s_high = 2.5 if snr_threshold is None else snr_threshold
        s_low = 1.5 if sigma_low is None else sigma_low
        min_c = 2 if min_consecutive is None else min_consecutive

        thr_det = s_det * std
        thr_high = s_high * std
        thr_low = s_low * std

        peaks, s_list, e_list = [], [], []
        i, n = 0, len(f)
        while i < n - (min_c - 1):
            seg = res[i:i + min_c]
            if (not em[i] and np.all(seg > thr_det)
                    and not np.any(em[i:i + min_c])):
                te = i + min_c
                while te < n and res[te] > thr_low and not em[te]:
                    te += 1
                s = i
                while s > 0 and res[s - 1] > thr_low and not em[s - 1]:
                    s -= 1
                p = s + np.argmax(res[s:te])
                if res[p] > thr_high:
                    peaks.append(p)
                    s_list.append(s)
                    e_list.append(te - 1)
                i = te
            else:
                i += 1

        # Merge candidates separated by ≤ 2 cadences.
        if len(peaks) > 1:
            mp, ms, me = [peaks[0]], [s_list[0]], [e_list[0]]
            for p, s, e in zip(peaks[1:], s_list[1:], e_list[1:]):
                if s - me[-1] <= 2:
                    me[-1] = e
                    if res[p] > res[mp[-1]]:
                        mp[-1] = p
                else:
                    mp.append(p)
                    ms.append(s)
                    me.append(e)
            peaks, s_list, e_list = np.array(mp, dtype=int), ms, me

        stats = {"median": med, "sigma": std, "thr_high": thr_high,
                 "thr_low": thr_low, "residual": res, "dt_median": dt, "n": n}
        return np.array(peaks, dtype=int), s_list, e_list, stats

    # Detection dispatcher
    def _detect(self, method="custom", sigma_det=None, sigma_low=None,
                snr_threshold=None, min_consecutive=None, check_shape=True,
                gap_factor=5, gap_buffer_factor=5, fwhm_tail_factor=6.0,
                padding_cadences=5):
        """Run the requested detection method on every light curve."""
        self.method = method
        self.id_flares, self.flare_ranges, self.plot_ranges = [], [], []
        self.median, self.sigma, self.threshold_high, self.threshold_low = [], [], [], []

        total = 0
        for f, t in zip(self.flux_detrended, self.time):
            if method == "custom":
                peaks, s_list, e_list, stats = self._detect_candidates_custom(
                    f, t, sigma_det, sigma_low, snr_threshold,
                    min_consecutive, check_shape, gap_factor, gap_buffer_factor)
            elif method == "davenport":
                peaks, s_list, e_list, stats = self._detect_candidates_davenport(
                    f, t, sigma_det, sigma_low, snr_threshold,
                    min_consecutive, check_shape, gap_factor, gap_buffer_factor)
            else:
                raise ValueError("Method must be 'custom' or 'davenport'.")

            total += len(peaks)
            self.median.append(stats["median"])
            self.sigma.append(stats["sigma"])
            self.threshold_high.append(stats["thr_high"])
            self.threshold_low.append(stats["thr_low"])

            res, dt, n = stats["residual"], stats["dt_median"], stats["n"]
            em = self._edge_mask(t, dt, gap_factor, gap_buffer_factor)
            thr_low = stats["thr_low"]

            ranges, pranges = [], []
            for p, s in zip(peaks, s_list):
                _, e = self._range_for_peak(t, res, em, p, dt, thr_low,
                                            method, fwhm_tail_factor)
                ranges.append((int(s), int(e)))
                pranges.append((max(0, s - padding_cadences),
                                min(n - 1, e + padding_cadences)))
            self.id_flares.append(peaks)
            self.flare_ranges.append(ranges)
            self.plot_ranges.append(pranges)

        print(f"Total flares detected ({method}): {total}")

    def detect_flares(self, method="custom", **kwargs):
        """
        Public entry point for flare detection.

        method : {"custom", "davenport"}
        """
        if self.flux_detrended is None:
            self.normalize_flux()
        if method not in ("custom", "davenport"):
            raise ValueError("Method must be 'custom' or 'davenport'.")

        allowed = {"sigma_det", "sigma_low", "snr_threshold", "min_consecutive",
                   "check_shape", "gap_factor", "gap_buffer_factor",
                   "fwhm_tail_factor", "padding_cadences"}
        bad = set(kwargs) - allowed
        if bad:
            raise TypeError(f"Unexpected parameter(s): {bad}")

        self._detect(method=method, **kwargs)

    # Visualisation of detections
    def plot_flares(self, figsize=(14, 6)):
        """Plot the residual light curve with detection thresholds and peaks."""
        if self.id_flares is None:
            raise ValueError("Call detect_flares() first.")

        for i, (t, f, title) in enumerate(zip(self.time, self.flux_detrended,
                                             self.titles)):
            dt = np.nanmedian(np.diff(t))
            res = self._residual(f, dt)

            peaks = self.id_flares[i]
            sig = self.sigma[i] if self.sigma[i] > 0 else 1.0
            thr_h = self.threshold_high[i]
            thr_l = self.threshold_low[i]

            plt.figure(figsize=figsize)
            plt.plot(t, res, 'k', lw=0.6, alpha=0.8)
            plt.axhline(0, color='r', ls=':', label='Baseline (≈0)')
            plt.axhline(thr_h, color='g', ls=':', label=f'{thr_h / sig:.0f}σ')
            plt.axhline(thr_l, color='b', ls=':', label=f'{thr_l / sig:.0f}σ')

            if len(peaks) > 0:
                plt.scatter(t[peaks], res[peaks], s=35, marker='x',
                            color='b', label='Peaks', zorder=3)

            plt.title(title)
            plt.xlabel("Time [days - BTJD]")
            plt.ylabel("Residual flux")
            plt.legend(loc='upper right', fontsize=9)
            plt.figtext(0.5, 0.01, f"Flares detected: {len(peaks)}",
                        ha="center", fontsize=11,
                        bbox={"facecolor": "orange", "alpha": 0.2})
            plt.tight_layout(rect=[0, 0.05, 1, 1])
            plt.show()

    def _flare_zoom_plot(self, sector, exposition, desired_peak,
                         flare_duration_hours, object_name, mode,
                         fwhm_tail_factor=6.0, figsize=(14, 6)):
        """Internal helper that renders a single-flare zoom."""
        if self.id_flares is None:
            raise ValueError("Call detect_flares() first.")

        idx = self._find_curve_index(sector, exposition)
        t, f, res, em, dt, std = self._prepare_curve(idx)
        peaks = self.id_flares[idx]
        if len(peaks) == 0:
            print("No flares detected in this curve.")
            return

        # Rank flares by integrated equivalent duration (largest first).
        eds = []
        for p in peaks:
            s, e = self._range_for_peak(t, res, em, p, dt, std, self.method,
                                        fwhm_tail_factor)
            eds.append(trapezoid(res[s:e + 1], t[s:e + 1]) if e > s else 0)
        order = np.argsort(eds)[::-1]

        if desired_peak > len(peaks):
            print(f"Only {len(peaks)} flares available.")
            desired_peak = 1
        p = peaks[order[desired_peak - 1]]

        t0 = t[p]
        win = (flare_duration_hours / 24) / 2
        m = (t >= t0 - win) & (t <= t0 + win)
        sig = self.sigma[idx] or 1

        plt.figure(figsize=figsize)
        plt.scatter(0, res[p], color="red", s=80, zorder=5, label="Peak")
        plt.axhline(0, color="r", ls="--", alpha=0.6)

        if mode == "simple":
            plt.plot((t[m] - t0) * 24, res[m], color="black", lw=0.8, alpha=0.6,
                     label="Residual flux")
            plt.axhline(self.threshold_high[idx], color="g", ls=":",
                        label=f"{self.threshold_high[idx] / sig:.0f}σ (Detection)")
            plt.axhline(self.threshold_low[idx], color="b", ls=":",
                        label=f"{self.threshold_low[idx] / sig:.0f}σ (Tail)")
            tag = f"(Sector {sector}, {exposition}s)"
        else:
            s, e = self._range_for_peak(t, res, em, p, dt, std, mode,
                                        fwhm_tail_factor)
            color = "darkorange" if mode == "custom" else "mediumpurple"
            method_label = "Custom" if mode == "custom" else "Davenport"

            in_area = (np.arange(len(t)) >= s) & (np.arange(len(t)) <= e)
            plot_mask = m | in_area

            plt.plot((t[plot_mask] - t0) * 24, res[plot_mask], color="black",
                     lw=0.8, alpha=0.6, label="Residual flux")
            plt.scatter((t[in_area] - t0) * 24, res[in_area], color=color, s=32,
                        edgecolors="black", linewidths=0.4, zorder=4,
                        label="Points inside flare window")
            plt.fill_between((t[s:e + 1] - t0) * 24, 0, res[s:e + 1],
                             color=color, alpha=0.4,
                             label=f"Integrated area ({method_label})")
            if mode == "davenport":
                ir, id_, half = self._fwhm_indices(res, p, s, em)
                plt.hlines(half, (t[ir] - t0) * 24, (t[id_] - t0) * 24,
                           color="purple", lw=2.5, ls="--",
                           label="Full width at half maximum (FWHM)")
            plt.axvline((t[s] - t0) * 24, color="green", lw=1.5, label="Start")
            plt.axvline((t[e] - t0) * 24, color="blue", lw=1.5, label="End")
            tag = f"(Sector {sector}) | {method_label} method"

        plt.title(f"{object_name} — Flare {desired_peak} {tag}")
        plt.xlabel("Time relative to peak [h]")
        plt.ylabel("Residual flux")
        plt.legend(fontsize=9)
        plt.grid(alpha=0.3)
        plt.tight_layout()
        plt.show()

    def zoom_flare(self, sector=None, exposition=None, desired_peak=1,
                   flare_duration_hours=1, object_name=""):
        """Simple zoom around a single flare (no integration shading)."""
        self._flare_zoom_plot(sector, exposition, desired_peak,
                              flare_duration_hours, object_name, mode="simple")

    def plot_flare_idx(self, sector=None, exposition=None, desired_peak=1,
                       flare_duration_hours=1.5, object_name="",
                       method=None, fwhm_tail_factor=6.0):
        """Detailed zoom showing the integration window for the chosen method."""
        method = self._resolve_method(method)
        if method not in ("custom", "davenport"):
            raise ValueError("Method must be 'custom' or 'davenport'.")
        self._flare_zoom_plot(sector, exposition, desired_peak,
                              flare_duration_hours, object_name, mode=method,
                              fwhm_tail_factor=fwhm_tail_factor,
                              figsize=(10, 6))

    # Flare catalogue
    def get_all_flares_data(self, sector=None, exposition=None, method=None,
                            sigma_det=None, sigma_low=None, snr_threshold=None,
                            min_consecutive=None, check_shape=True,
                            gap_factor=5, gap_buffer_factor=5,
                            fwhm_tail_factor=6.0):
        """
        Return a list of dictionaries, one entry per detected flare.

        Each entry contains the sector, exposure, flare id, peak time,
        amplitude, durations and equivalent duration (in seconds).
        """
        method = self._resolve_method(method)

        # Re-run detection so that user-supplied parameters take effect.
        det_kwargs = dict(snr_threshold=snr_threshold, sigma_det=sigma_det,
                          sigma_low=sigma_low, min_consecutive=min_consecutive,
                          check_shape=check_shape, gap_factor=gap_factor,
                          gap_buffer_factor=gap_buffer_factor)
        if method == "davenport":
            det_kwargs["fwhm_tail_factor"] = fwhm_tail_factor
        self.detect_flares(method=method, **det_kwargs)

        out = []
        for i in range(len(self.time)):
            if sector is not None and self.sector[i] != sector:
                continue
            if exposition is not None and (
                    self.exposition[i] is None
                    or abs(self.exposition[i] - exposition) > 1):
                continue

            t, f, res, em, dt, std = self._prepare_curve(
                i, gap_factor, gap_buffer_factor)
            peaks = self.id_flares[i]
            if len(peaks) == 0:
                continue

            thr_low = (self.threshold_low[i] if len(self.threshold_low) > i
                       else (sigma_low or 2.0) * std)

            for fid, p in enumerate(peaks, 1):
                s, e = self._range_for_peak(t, res, em, p, dt, thr_low,
                                            method, fwhm_tail_factor)
                ft, fr = t[s:e + 1], res[s:e + 1]
                ed = trapezoid(fr, ft) if len(ft) > 1 else 0.0

                out.append({
                    "sector": self.sector[i],
                    "exposition": self.exposition[i],
                    "flare_id": fid,
                    "time_peak": float(t[p]),
                    "amplitude": float(f[p] - 1.0),
                    "duration": float(t[e] - t[s]),
                    "rise_time": float(t[p] - t[s]),
                    "decay_time": float(t[e] - t[p]),
                    "ed_seconds": float(ed * 24 * 3600),
                    "method": method,
                })

        out.sort(key=lambda x: x["amplitude"], reverse=True)
        return out

    @staticmethod
    def _add_time_minutes(df):
        """Add duration/rise/decay columns in minutes."""
        df = df.copy()
        for k in ("duration", "rise_time", "decay_time"):
            df[f"{k}_min"] = df[k] * 24 * 60
        return df

    def create_flares_table(self, sector=None, exposition=None, method=None,
                            snr_threshold=None, sigma_det=None, sigma_low=None,
                            min_consecutive=None, R_star_solar=0.82, T_eff=3665,
                            T_flare=9000, **kwargs):
        """Return a tidy DataFrame with the detected flares and their energies."""
        flares = self.get_all_flares_data(
            sector=sector, exposition=exposition, method=method,
            snr_threshold=snr_threshold, sigma_det=sigma_det,
            sigma_low=sigma_low, min_consecutive=min_consecutive, **kwargs)

        df = pd.DataFrame(flares)
        if df.empty:
            print("No flares detected.")
            return df

        df = self._add_time_minutes(df)
        calc = FlareEnergyCalculator(R_star_solar, T_eff, T_flare)
        df = calc.calculate_energies(df)

        table = pd.DataFrame({
            "Peak time (BTJD)": df["time_peak"],
            "Amplitude": df["amplitude"],
            "Total duration (minutes)": df["duration_min"],
            "Rise time (minutes)": df["rise_time_min"],
            "Decay time (minutes)": df["decay_time_min"],
            "Energy (erg)": df["energy_ergs"],
        })
        table = table.sort_values("Energy (erg)", ascending=False).reset_index(drop=True)
        table.insert(0, "Flare ID", range(1, len(table) + 1))

        cols = ["Peak time (BTJD)", "Amplitude", "Total duration (minutes)",
                "Rise time (minutes)", "Decay time (minutes)"]
        table[cols] = table[cols].round(3)
        table["Energy (erg)"] = table["Energy (erg)"].apply(lambda x: f"{x:.2e}")
        return table

    # Distribution plots
    def plot_flares_distribution(self, sector=None, exposition=None, method=None,
                                 snr_threshold=None, sigma_det=None, sigma_low=None,
                                 min_consecutive=None, R_star_solar=0.82,
                                 T_eff=3665, T_flare=9000, **kwargs):
        """
        Histogram grid comparing the ``custom`` and ``davenport`` catalogues.

        Note: both methods are always shown, regardless of the ``method``
        argument, so that their distributions can be compared visually.
        """
        flares = []
        for detection_method in ("custom", "davenport"):
            flares.extend(self.get_all_flares_data(
                sector=sector, exposition=exposition, method=detection_method,
                snr_threshold=snr_threshold, sigma_det=sigma_det,
                sigma_low=sigma_low, min_consecutive=min_consecutive, **kwargs))

        if not flares:
            print("No flares detected.")
            return

        df = self._add_time_minutes(pd.DataFrame(flares))
        df = FlareEnergyCalculator(R_star_solar, T_eff, T_flare).calculate_energies(df)

        fig, axes = plt.subplots(2, 2, figsize=(14, 6))
        data = [
            (df['log_energy'], 'Logarithm of energy', 'Log$_{10}$ Energy [erg]'),
            (df['duration_min'], 'Total duration', 'Duration [minutes]'),
            (df['rise_time_min'], 'Rise time', 'Rise time [minutes]'),
            (df['decay_time_min'], 'Decay time', 'Decay time [minutes]'),
        ]

        colors = {"custom": "darkorange", "davenport": "mediumpurple"}
        labels = {"custom": "Custom", "davenport": "Davenport"}

        for ax, (d, title, xlabel) in zip(axes.flat, data):
            method_data = []
            for detection_method in ("custom", "davenport"):
                clean = d[df["method"] == detection_method].dropna()
                clean = clean[np.isfinite(clean)]
                if len(clean) > 0:
                    method_data.append((clean, labels[detection_method],
                                        colors[detection_method],
                                        detection_method))

            if not method_data:
                ax.text(0.5, 0.5, 'No valid data', transform=ax.transAxes,
                        ha='center', va='center')
                continue

            # Fixed binning rules per metric.
            if "energy" in title.lower():
                bins = np.arange(31.0, 35.001, 0.25)
            elif "rise" in title.lower():
                all_vals = np.concatenate([v for v, _, _, _ in method_data])
                end = np.ceil(np.max(all_vals) / 2.5) * 2.5 if len(all_vals) else 2.5
                if end == 0:
                    end = 2.5
                bins = np.arange(0.0, end + 2.5, 2.5)
            else:
                all_vals = np.concatenate([v for v, _, _, _ in method_data])
                end = np.ceil(np.max(all_vals) / 25.0) * 25.0 if len(all_vals) else 25.0
                if end == 0:
                    end = 25.0
                bins = np.arange(0.0, end + 25.0, 25.0)

            # Filled bars for "custom", hatched outline for "davenport".
            for values, label, mcolor, dmethod in method_data:
                if dmethod == "custom":
                    ax.hist(values, bins=bins, color=mcolor, alpha=0.7,
                            edgecolor='white', label=label)
                else:
                    ax.hist(values, bins=bins, facecolor='none',
                            edgecolor=mcolor, hatch='///', linewidth=1.2,
                            label=label)

            ax.set_title(f'Distribution: {title.lower()}', fontsize=12)
            ax.set_xlabel(xlabel, fontsize=11)
            ax.set_ylabel('Number of flares', fontsize=11)
            ax.grid(axis='y', ls='--', alpha=0.3)
            ax.yaxis.set_major_locator(MaxNLocator(integer=True))
            ax.legend(fontsize=9)

        sector_txt = f"Sector {sector}" if sector else "All sectors"
        expo_txt = f"({exposition}s)" if exposition else ""
        plt.suptitle(
            f'Distribution of flare properties — {sector_txt} {expo_txt}',
            fontsize=14, y=1.02)
        plt.tight_layout()
        plt.show()


# Bolometric energy helper
class FlareEnergyCalculator:
    """
    Convert flare equivalent durations (seconds) into bolometric energies.

    The energy is estimated as the quiescent stellar luminosity multiplied by
    the equivalent duration, with an optional blackbody-based correction that
    accounts for the fact that the flare and the photosphere peak at different
    temperatures.

    Parameters

    R_star_solar : float - Stellar radius in solar units.
    T_eff : float - Effective temperature of the quiescent photosphere (K).
    T_flare : float - Characteristic flare temperature (K).
    bandpass_nm : tuple, optional - lambda_min, lambda_max in nm. When provided, the
                                    Planck-based correction is applied; otherwise correction = 1.
    """

    def __init__(self, R_star_solar=1.0, T_eff=3665, T_flare=9000,
                 bandpass_nm=None):
        self.R_sun = 6.957e10                 # cm
        self.sigma_sb = sigma * 1e3           # cgs (erg cm^-2 s^-1 K^-4)
        self.R_star = R_star_solar * self.R_sun
        self.T_eff, self.T_flare = T_eff, T_flare
        self.bandpass_nm = bandpass_nm
        self._correction = self._compute_bandpass_correction()

    def _compute_bandpass_correction(self):
        """Planck-weighted ratio between photospheric and flare emission."""
        if self.bandpass_nm is None:
            return 1.0

        lam = np.linspace(self.bandpass_nm[0] * 1e-9,
                          self.bandpass_nm[1] * 1e-9, 2000)

        def band(T):
            B = (2 * h * c ** 2 / lam ** 5) / np.expm1(h * c / (lam * k * T))
            return np.trapz(B, lam)

        return ((band(self.T_eff) / self.T_eff ** 4)
                / (band(self.T_flare) / self.T_flare ** 4))

    def calculate_energies(self, flares_data):
        """
        Add "energy_ergs" and "log_energy" columns to a flare DataFrame.

        """
        df = (pd.DataFrame(flares_data) if isinstance(flares_data, list)
              else flares_data.copy())
        if df.empty:
            return df

        area = 4 * np.pi * self.R_star ** 2
        L = area * self.sigma_sb * self.T_eff ** 4              # erg/s
        df['energy_ergs'] = (L * df['ed_seconds'].astype(float).values
                             * self._correction)

        with np.errstate(divide='ignore', invalid='ignore'):
            df['log_energy'] = np.log10(df['energy_ergs'].replace(0, np.nan))
        return df

    def get_summary(self, flares_df):
        """Return a per-sector summary table."""
        s = flares_df.groupby('sector').agg({
            'flare_id': 'count',
            'duration_hours': ['mean', 'max'],
            'energy_ergs': ['mean', 'max'],
            'amplitude': ['max'],
        })
        s.columns = ['count', 'avg_dur_h', 'max_dur_h',
                     'avg_en_erg', 'max_en_erg', 'max_amp']
        return s