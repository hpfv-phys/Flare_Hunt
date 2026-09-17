import matplotlib.pyplot as plt
import numpy as np
import lightkurve as lk
from scipy.constants import sigma
from astropy.stats import sigma_clipped_stats
import pandas as pd
from scipy.ndimage import median_filter
from matplotlib.ticker import MaxNLocator
from inspect import signature


class FlareHunt:
    # ================================================================== #
    # Init
    # ================================================================== #
    def __init__(self, lightcurves, titles=None):
        self.lightcurves = [lc.remove_nans().normalize() for lc in lightcurves]
        self.titles = titles if titles else [f"LightCurve {i+1}" for i in range(len(lightcurves))]

        self.time = [lc.time.value for lc in self.lightcurves]
        self.flux = [lc.flux.value for lc in self.lightcurves]
        self.sector = [getattr(lc, "sector", None) for lc in lightcurves]

        self.exposition = []
        for lc in self.lightcurves:
            try:
                t = np.array(lc.time.value)
                dt = np.median(np.diff(t)) * 24 * 3600 if len(t) > 1 else None
                if dt is None: self.exposition.append(None)
                elif abs(dt - 20) < 2: self.exposition.append(20)
                elif abs(dt - 120) < 5: self.exposition.append(120)
                else: self.exposition.append(int(round(dt)))
            except Exception:
                self.exposition.append(None)

        self.trend = None
        self.trend_large = []
        self.flux_detrended = None
        self.id_flares = None
        self.flare_ranges = []
        self.plot_ranges = []
        self.median, self.sigma = [], []
        self.threshold_high, self.threshold_low = [], []
        self.method = "custom"

    # ================================================================== #
    # Helpers privados (o coração da limpeza)
    # ================================================================== #
    @staticmethod
    def _median_window(dt_median, days=0.3, minimum=5):
        """Window ímpar do median_filter a partir da cadência."""
        w = int(days / dt_median)
        if w % 2 == 0: w += 1
        return max(w, minimum)

    def _residual(self, flux, dt_median):
        """Residual = flux - baseline (median filter)."""
        w = self._median_window(dt_median)
        return flux - median_filter(flux, size=w)

    @staticmethod
    def _edge_mask(time, dt_median, gap_factor, gap_buffer_factor):
        """Máscara de bordas + gaps (regiões onde não se detecta flare)."""
        total_duration = time[-1] - time[0]
        buffer = total_duration * 0.001
        mask = (time < time[0] + buffer) | (time > time[-1] - buffer)

        gap_indices = np.where(np.diff(time) > gap_factor * dt_median)[0]
        gap_buffer = gap_buffer_factor * dt_median
        for gi in gap_indices:
            mask |= ((time >= time[gi] - gap_buffer) &
                     (time <= time[gi + 1] + gap_buffer))
        return mask

    @staticmethod
    def _expand_threshold(residual, p_idx, thr_low, edge_mask):
        """Expansão por thr_low (usada por custom e pela fase inicial do davenport)."""
        n = len(residual)

        s_idx = p_idx
        while s_idx > 0:
            if residual[s_idx - 1] <= thr_low or edge_mask[s_idx - 1]:
                break
            s_idx -= 1

        e_idx = p_idx
        while e_idx < n - 1:
            if residual[e_idx + 1] <= thr_low or edge_mask[e_idx + 1]:
                break
            e_idx += 1
        return s_idx, e_idx

    @staticmethod
    def _fwhm_indices(residual, p_idx, s_idx, edge_mask):
        """Meia-altura de subida e descida em torno do pico."""
        n = len(residual)
        half_val = residual[p_idx] / 2.0

        idx_rise = p_idx
        while idx_rise > s_idx and residual[idx_rise] > half_val:
            idx_rise -= 1

        idx_decay = p_idx
        while (idx_decay < n - 1
               and residual[idx_decay] > half_val
               and not edge_mask[idx_decay]):
            idx_decay += 1
        return idx_rise, idx_decay, half_val

    @staticmethod
    def _select_peak(peaks, flux, desired_peak):
        """Ordena picos por fluxo bruto e devolve o escolhido."""
        sorted_idx = np.argsort(flux[peaks])[::-1]
        if desired_peak > len(peaks):
            print(f"Only {len(peaks)} flares available. Displaying the largest.")
            desired_peak = 1
        return peaks[sorted_idx[desired_peak - 1]]

    def _resolve_method(self, method):
        """Usa self.method quando nenhum foi passado."""
        return self.method if method is None else method

    def _prepare_curve(self, idx, gap_factor=5, gap_buffer_factor=5):
        """Devolve (time, flux, residual, edge_mask, dt_median, thr_low)."""
        time = np.array(self.time[idx])
        flux = np.array(self.flux_detrended[idx])
        dt_median = np.nanmedian(np.diff(time))
        residual = self._residual(flux, dt_median)
        edge_mask = self._edge_mask(time, dt_median, gap_factor, gap_buffer_factor)
        _, _, std_val = sigma_clipped_stats(residual, sigma=3.0, maxiters=10)
        return time, flux, residual, edge_mask, dt_median, std_val

    def _find_curve_index(self, sector, exposition):
        if sector is None and exposition is None:
            return 0
        for i, (sec, exp) in enumerate(zip(self.sector, self.exposition)):
            if sector is not None and sec != sector:
                continue
            if exposition is not None and (exp is None or abs(exp - exposition) > 1):
                continue
            return i
        print(f"No curve found for sector={sector}, exposition={exposition}. Using first.")
        return 0

    # ================================================================== #
    # Plots de luz
    # ================================================================== #
    def plot_lightcurves(self, figsize=(14, 6), color="k", alpha=0.7):
        for lc, title in zip(self.lightcurves, self.titles):
            fig, ax = plt.subplots(figsize=figsize)
            lc.normalize().plot(ax=ax, color=color, alpha=alpha)
            ax.set_title(title)
            ax.set_xlabel("Tempo [dias - BTJD]")
            ax.set_ylabel("Fluxo Normalizado")
            plt.tight_layout()
            plt.show()

    def plot_trend(self, figsize=(14, 6), color_raw='k', color_trend='r',
                   alpha=0.8, lw_raw=0.8, lw_trend=1.2):
        if self.trend is None:
            raise RuntimeError("Execute normalize_flux() first.")
        for i, (t, f_raw, trend) in enumerate(zip(self.time, self.flux, self.trend)):
            plt.figure(figsize=figsize)
            plt.plot(t, f_raw, color=color_raw, lw=lw_raw, alpha=alpha, label='Normalized Flux')
            plt.plot(t, trend, color=color_trend, lw=lw_trend, label='Trend (Savitzky-Golay)')
            plt.title(self.titles[i])
            plt.xlabel("Time [days - BTJD]")
            plt.ylabel("Flux")
            plt.legend(loc='best')
            plt.tight_layout()
            plt.show()

    def plot_all(self, figsize=(14, 6), color='k', linewidth=0.8):
        if self.flux_detrended is None:
            raise ValueError("Run normalize_flux() first.")
        for time, flux, title in zip(self.time, self.flux_detrended, self.titles):
            plt.figure(figsize=figsize)
            plt.plot(time, flux, color=color, lw=linewidth)
            plt.title(title)
            plt.xlabel("Tempo [dias - BTJD]")
            plt.ylabel("Fluxo sem tendência")
            plt.tight_layout()
            plt.show()

    # ================================================================== #
    # Detrending
    # ================================================================== #
    def normalize_flux(self, window_long_min=701, polyorder=3,
                       outlier_sigma=3.0, niters=5, gap_factor=5):
        self.trend_large = []
        self.flux_detrended = []
        self.trend = self.trend_large

        for t_arr, f_arr in zip(self.time, self.flux):
            dt = np.nanmedian(np.diff(t_arr))
            dt_min = dt * 24 * 60
            gap_indices = np.where(np.diff(t_arr) > gap_factor * dt)[0] + 1

            t_segs = np.split(t_arr, gap_indices)
            f_segs = np.split(f_arr, gap_indices)

            full_trend, full_flat = [], []
            for t_seg, f_seg in zip(t_segs, f_segs):
                if len(t_seg) < 10:
                    trend_seg = np.full_like(f_seg, np.nanmedian(f_seg))
                    full_trend.append(trend_seg)
                    full_flat.append(f_seg / trend_seg)
                    continue

                lc = lk.LightCurve(time=t_seg, flux=f_seg)

                w = int(window_long_min / dt_min)
                if w % 2 == 0: w += 1
                if w >= len(t_seg):
                    w = len(t_seg) - 1 if len(t_seg) % 2 == 0 else len(t_seg)
                if w <= polyorder:
                    w = polyorder + 3

                lc_flat, lc_trend = lc.flatten(
                    window_length=w, polyorder=polyorder,
                    sigma=outlier_sigma, niters=niters,
                    return_trend=True, break_tolerance=None
                )
                full_trend.append(lc_trend.flux.value)
                full_flat.append(lc_flat.flux.value)

            self.trend_large.append(np.concatenate(full_trend))
            self.flux_detrended.append(np.concatenate(full_flat))

    # ================================================================== #
    # Núcleo de detecção (comum aos dois métodos)
    # ================================================================== #
    def _detect_candidates(self, f, time_arr,
                           sigma_det, sigma_low, snr_threshold,
                           min_consecutive, check_shape,
                           gap_factor, gap_buffer_factor):
        """Núcleo idêntico ao detect_flares original do backup."""
        dt_median = np.nanmedian(np.diff(time_arr))
        residual = self._residual(f, dt_median)
        edge_mask = self._edge_mask(time_arr, dt_median, gap_factor, gap_buffer_factor)

        _, med_val, std_val = sigma_clipped_stats(residual, sigma=3.0, maxiters=10)
        thr_det = sigma_det * std_val
        thr_high = snr_threshold * std_val
        thr_low = sigma_low * std_val

        peaks, s_list, e_list = [], [], []
        i, n = 0, len(f)

        while i < n - (min_consecutive - 1):
            seg = residual[i:i + min_consecutive]

            if (not edge_mask[i]
                    and np.all(seg > thr_det)
                    and not np.any(edge_mask[i:i + min_consecutive])):

                temp_end = i + min_consecutive
                while temp_end < n and residual[temp_end] > thr_low and not edge_mask[temp_end]:
                    temp_end += 1

                s_idx = i
                while s_idx > 0 and residual[s_idx - 1] > thr_low and not edge_mask[s_idx - 1]:
                    s_idx -= 1

                p_idx = s_idx + np.argmax(residual[s_idx:temp_end])

                if residual[p_idx] > thr_high:
                    rise = time_arr[p_idx] - time_arr[s_idx]
                    decay = time_arr[temp_end - 1] - time_arr[p_idx]
                    if not check_shape or rise < decay:
                        peaks.append(p_idx)
                        s_list.append(s_idx)
                        e_list.append(temp_end - 1)

                i = temp_end
            else:
                i += 1

        stats = {"median": med_val, "sigma": std_val,
                 "thr_high": thr_high, "thr_low": thr_det,
                 "residual": residual, "dt_median": dt_median, "n": n}
        return np.array(peaks, dtype=int), s_list, e_list, stats

    # ================================================================== #
    # Roteador + métodos de detecção
    # ================================================================== #
    def detect_flares(self, method="custom", **kwargs):
        self.method = method

        if self.flux_detrended is None:
            self.normalize_flux()

        detectors = {"custom": self._detect_flares_custom,
                     "davenport": self._detect_flares_davenport}
        if method not in detectors:
            raise ValueError("Method must be 'custom' or 'davenport'.")

        detector = detectors[method]
        accepted = set(signature(detector).parameters)
        unexpected = sorted(set(kwargs) - accepted)
        if unexpected:
            raise TypeError(f"Unexpected parameter(s) for {method}: {', '.join(unexpected)}.")

        detector(**kwargs)

    def _range_for_peak(self, time, residual, edge_mask, p_idx, dt_median,
                        thr_low, method, fwhm_tail_factor):
        """
        Devolve (s_idx, e_idx) para um pico, de acordo com o método.
        Reaproveitado por detect_flares e get_all_flares_data.
        """
        s_idx, e_thr = self._expand_threshold(residual, p_idx, thr_low, edge_mask)

        if method == "custom":
            return s_idx, e_thr

        # davenport: fim = t_peak + fwhm_tail_factor × FWHM
        idx_rise, idx_decay, _ = self._fwhm_indices(residual, p_idx, s_idx, edge_mask)
        fwhm_days = time[idx_decay] - time[idx_rise]
        if fwhm_days <= 0:
            fwhm_days = dt_median

        t_end = time[p_idx] + fwhm_tail_factor * fwhm_days
        n = len(time)
        e_idx = p_idx
        while e_idx < n and time[e_idx] < t_end and not edge_mask[e_idx]:
            e_idx += 1
        return s_idx, min(e_idx, n - 1)

    def _detect_flares_custom(self, sigma_det=2.0, sigma_low=1.0,
                              snr_threshold=3.0, min_consecutive=3,
                              check_shape=True, gap_factor=5, gap_buffer_factor=5):
        self.id_flares, self.flare_ranges, self.plot_ranges = [], [], []
        self.median, self.sigma = [], []
        self.threshold_high, self.threshold_low = [], []

        total = 0
        for f, time_arr in zip(self.flux_detrended, self.time):
            peaks, s_list, e_list, stats = self._detect_candidates(
                f, time_arr, sigma_det, sigma_low, snr_threshold,
                min_consecutive, check_shape, gap_factor, gap_buffer_factor
            )
            total += len(peaks)

            self.median.append(stats["median"])
            self.sigma.append(stats["sigma"])
            self.threshold_high.append(stats["thr_high"])
            self.threshold_low.append(stats["thr_low"])

            n = stats["n"]
            dt = stats["dt_median"]
            pad = max(5, int(np.ceil(5 * dt / np.nanmedian(np.diff(time_arr)))))

            self.id_flares.append(peaks)
            self.flare_ranges.append([(int(s), int(e)) for s, e in zip(s_list, e_list)])
            self.plot_ranges.append([(max(0, s - pad), min(n - 1, e + pad))
                                     for s, e in zip(s_list, e_list)])

        print(f"Total flares detected (custom): {total}")

    def _detect_flares_davenport(self, sigma_det=2.0, sigma_low=1.0,
                                 snr_threshold=3.0, min_consecutive=3,
                                 check_shape=True, gap_factor=5, gap_buffer_factor=5,
                                 fwhm_tail_factor=6.0, padding_cadences=5):
        self.id_flares, self.flare_ranges, self.plot_ranges = [], [], []
        self.median, self.sigma = [], []
        self.threshold_high, self.threshold_low = [], []

        total = 0
        for f, time_arr in zip(self.flux_detrended, self.time):
            peaks, s_list, e_list, stats = self._detect_candidates(
                f, time_arr, sigma_det, sigma_low, snr_threshold,
                min_consecutive, check_shape, gap_factor, gap_buffer_factor
            )
            total += len(peaks)

            self.median.append(stats["median"])
            self.sigma.append(stats["sigma"])
            self.threshold_high.append(stats["thr_high"])
            self.threshold_low.append(stats["thr_low"])

            residual = stats["residual"]
            dt = stats["dt_median"]
            n = stats["n"]
            edge_mask = self._edge_mask(time_arr, dt, gap_factor, gap_buffer_factor)
            thr_low = sigma_low * stats["sigma"]

            ranges, plot_ranges = [], []
            for p_idx, s_idx in zip(peaks, s_list):
                _, e_idx = self._range_for_peak(
                    time_arr, residual, edge_mask, p_idx, dt, thr_low,
                    "davenport", fwhm_tail_factor
                )
                ranges.append((int(s_idx), int(e_idx)))
                plot_ranges.append((max(0, s_idx - padding_cadences),
                                    min(n - 1, e_idx + padding_cadences)))

            self.id_flares.append(peaks)
            self.flare_ranges.append(ranges)
            self.plot_ranges.append(plot_ranges)

        print(f"Total flares detected (davenport): {total}")

    # ================================================================== #
    # Plots de detecção
    # ================================================================== #
    def plot_flares(self, figsize=(14, 6)):
        if self.id_flares is None:
            raise ValueError("Execute detect_flares() first.")

        for i, (time, flux, title) in enumerate(zip(self.time, self.flux_detrended, self.titles)):
            dt = np.nanmedian(np.diff(time))
            residual = self._residual(flux, dt)

            peaks = self.id_flares[i]
            sig = self.sigma[i] if self.sigma[i] > 0 else 1.0
            thr_h, thr_l = self.threshold_high[i], self.threshold_low[i]

            plt.figure(figsize=figsize)
            plt.plot(time, residual, 'k', lw=0.6, alpha=0.8)
            plt.axhline(0, color='r', ls=':', label='baseline (≈0)')
            plt.axhline(thr_h, color='g', ls=':', label=f'{thr_h/sig:.0f}σ')
            plt.axhline(thr_l, color='b', ls=':', label=f'{thr_l/sig:.0f}σ')

            if len(peaks) > 0:
                plt.scatter(time[peaks], residual[peaks], s=35, marker='x',
                            color='b', label='Peaks', zorder=3)

            plt.title(title)
            plt.xlabel("Time [days - BTJD]")
            plt.ylabel("Residual Flux")
            plt.legend(loc='upper right', fontsize=9)
            plt.figtext(0.5, 0.01, f"Flares detected: {len(peaks)}",
                        ha="center", fontsize=11,
                        bbox={"facecolor": "orange", "alpha": 0.2})
            plt.tight_layout(rect=[0, 0.05, 1, 1])
            plt.show()

    def _flare_zoom_plot(self, sector, exposition, desired_peak, flare_duration_hours,
                         object_name, mode, fwhm_tail_factor=6.0, figsize=(10, 6)):
        """
        Plot comum de zoom. mode='simple' → só resíduo + pico.
        mode='area' → pinta área integrada + (FWHM se davenport).
        """
        if self.id_flares is None:
            raise ValueError("Run detect_flares() first.")

        idx = self._find_curve_index(sector, exposition)
        time, flux, residual, edge_mask, dt_median, std_val = self._prepare_curve(idx)

        peaks = self.id_flares[idx]
        if len(peaks) == 0:
            print("No flares detected in this curve.")
            return

        p_idx = self._select_peak(peaks, flux, desired_peak)
        t0 = time[p_idx]
        win = (flare_duration_hours / 24) / 2
        mask = (time >= t0 - win) & (time <= t0 + win)

        thr_h, thr_l = self.threshold_high[idx], self.threshold_low[idx]
        sig = self.sigma[idx] if self.sigma[idx] > 0 else 1.0

        plt.figure(figsize=figsize)
        plt.plot((time[mask] - t0) * 24, residual[mask], "ko-", ms=3,
                 label="Residual Flux", alpha=0.6)
        plt.scatter(0, residual[p_idx], color="red", s=80, zorder=5, label="Peak")
        plt.axhline(0, color="r", ls="--", alpha=0.6, label="Median")

        if mode == "simple":
            plt.axhline(thr_h, color="g", ls=":", label=f"{thr_h/sig:.0f}σ (Detection)")
            plt.axhline(thr_l, color="b", ls=":", label=f"{thr_l/sig:.0f}σ (Tail)")
            tag = f"(Sector {sector}, {exposition}s)"

        else:  # area
            method = self._resolve_method(mode if mode in ("custom", "davenport") else None)
            method = self.method if mode == "area" else mode
            thr_low_val = 1.0 * std_val

            s_idx, e_idx = self._range_for_peak(
                time, residual, edge_mask, p_idx, dt_median, thr_low_val,
                method, fwhm_tail_factor
            )

            area_color = "orange" if method == "custom" else "mediumpurple"
            area_label = ("Integrated area (custom — thr$_{low}$ to thr$_{low}$)"
                          if method == "custom"
                          else f"Integrated area (davenport — up to {fwhm_tail_factor:g}×FWHM)")
            start_label = "Start (thr$_{low}$)"
            end_label = ("End (thr$_{low}$)" if method == "custom"
                         else f"End (t$_{{peak}}$ + {fwhm_tail_factor:g}×FWHM)")
            title_tag = method.upper()

            t_flare = (time[s_idx:e_idx + 1] - t0) * 24
            r_flare = residual[s_idx:e_idx + 1]
            plt.fill_between(t_flare, 0, r_flare, color=area_color, alpha=0.4,
                             label=area_label)

            if method == "davenport":
                idx_rise, idx_decay, half_val = self._fwhm_indices(
                    residual, p_idx, s_idx, edge_mask
                )
                tr = (time[idx_rise] - t0) * 24
                td = (time[idx_decay] - t0) * 24
                plt.hlines(half_val, tr, td, color="purple", lw=2.5, ls="--", label="FWHM")
                plt.plot([tr, td], [half_val, half_val], "X", color="purple", ms=8, zorder=4)

            plt.axvline((time[s_idx] - t0) * 24, color="green", ls="-", lw=1.5, label=start_label)
            plt.axvline((time[e_idx] - t0) * 24, color="blue", ls="-", lw=1.5, label=end_label)
            plt.axhline(0, color="red", ls=":", alpha=0.5, label="Baseline (0)")

            tag = f"(Sector {sector}) | {title_tag} area"

        plt.title(f"{object_name} — Flare {desired_peak} {tag}")
        plt.xlabel("Time relative to peak [h]")
        plt.ylabel("Residual Flux")
        plt.legend(loc="best", fontsize=9)
        plt.grid(alpha=0.3)
        plt.tight_layout()
        plt.show()

    def zoom_flare(self, sector=None, exposition=None, desired_peak=1,
                   flare_duration_hours=1, object_name=""):
        self._flare_zoom_plot(sector, exposition, desired_peak,
                              flare_duration_hours, object_name,
                              mode="simple", figsize=(10, 10))

    def plot_flare_idx(self, sector=None, exposition=None, desired_peak=1,
                       flare_duration_hours=1.5, object_name="",
                       method=None, fwhm_tail_factor=6.0):
        method = self._resolve_method(method)
        if method not in ("custom", "davenport"):
            raise ValueError("method must be 'custom' or 'davenport'.")
        self._flare_zoom_plot(sector, exposition, desired_peak,
                              flare_duration_hours, object_name,
                              mode=method, fwhm_tail_factor=fwhm_tail_factor,
                              figsize=(10, 6))

    # ================================================================== #
    # Extração de dados + tabela + distribuição
    # ================================================================== #
    def get_all_flares_data(self, sector=None, exposition=None, method=None,
                            sigma_det=2.0, sigma_low=1.0, snr_threshold=3.0,
                            min_consecutive=3, check_shape=True,
                            gap_factor=5, gap_buffer_factor=5,
                            fwhm_tail_factor=6.0):
        method = self._resolve_method(method)

        if self.id_flares is None:
            det_kwargs = dict(snr_threshold=snr_threshold, sigma_det=sigma_det,
                              sigma_low=sigma_low, min_consecutive=min_consecutive,
                              check_shape=check_shape, gap_factor=gap_factor,
                              gap_buffer_factor=gap_buffer_factor)
            if method == "davenport":
                det_kwargs["fwhm_tail_factor"] = fwhm_tail_factor
            self.detect_flares(method=method, **det_kwargs)

        all_flares = []
        for i in range(len(self.time)):
            if sector is not None and self.sector[i] != sector:
                continue
            if exposition is not None:
                if self.exposition[i] is None or abs(self.exposition[i] - exposition) > 1:
                    continue

            time, flux, residual, edge_mask, dt_median, std_val = self._prepare_curve(
                i, gap_factor, gap_buffer_factor
            )
            peaks = self.id_flares[i]
            if len(peaks) == 0:
                continue

            thr_low = sigma_low * std_val

            for f_idx, p_idx in enumerate(peaks):
                s_idx, e_idx = self._range_for_peak(
                    time, residual, edge_mask, p_idx, dt_median, thr_low,
                    method, fwhm_tail_factor
                )

                f_time = time[s_idx:e_idx + 1]
                f_res = residual[s_idx:e_idx + 1]

                trapezoid = getattr(np, "trapezoid", None) or np.trapz
                ed_days = trapezoid(f_res, f_time) if len(f_time) > 1 else 0.0

                all_flares.append({
                    "sector": self.sector[i],
                    "exposition": self.exposition[i],
                    "flare_id": f_idx + 1,
                    "time_peak": float(time[p_idx]),
                    "amplitude": float(flux[p_idx] - 1.0),
                    "duration": float(time[e_idx] - time[s_idx]),
                    "rise_time": float(time[p_idx] - time[s_idx]),
                    "decay_time": float(time[e_idx] - time[p_idx]),
                    "ed_seconds": float(ed_days * 24 * 3600),
                    "method": method,
                })

        all_flares.sort(key=lambda x: x["amplitude"], reverse=True)
        return all_flares

    @staticmethod
    def _add_time_minutes(df):
        df = df.copy()
        df["duration_min"] = df["duration"] * 24 * 60
        df["rise_time_min"] = df["rise_time"] * 24 * 60
        df["decay_time_min"] = df["decay_time"] * 24 * 60
        return df

    def create_flares_table(self, sector=None, exposition=None, method=None,
                            snr_threshold=3.0, sigma_det=2.0, sigma_low=1.0,
                            min_consecutive=3, R_star_solar=0.82, T_eff=3665,
                            T_flare=10000, **kwargs):
        flares = self.get_all_flares_data(
            sector=sector, exposition=exposition, method=method,
            snr_threshold=snr_threshold, sigma_det=sigma_det, sigma_low=sigma_low,
            min_consecutive=min_consecutive, **kwargs
        )
        df = pd.DataFrame(flares)
        if df.empty:
            print("No flare detected")
            return df

        df = self._add_time_minutes(df)
        calc = FlareEnergyCalculator(R_star_solar=R_star_solar, T_eff=T_eff, T_flare=T_flare)
        df = calc.calculate_energies(df)

        table = pd.DataFrame({
            "Time peak (BTJD)": df["time_peak"],
            "Amplitude": df["amplitude"],
            "Duration (minutes)": df["duration_min"],
            "Rise time (minutes)": df["rise_time_min"],
            "Decay time (minutes)": df["decay_time_min"],
            "Energy (erg)": df["energy_ergs"],
        })
        table = table.sort_values("Energy (erg)", ascending=False).reset_index(drop=True)
        table.insert(0, "Flare id", range(1, len(table) + 1))

        cols = ["Time peak (BTJD)", "Amplitude", "Duration (minutes)",
                "Rise time (minutes)", "Decay time (minutes)"]
        table[cols] = table[cols].round(3)
        table["Energy (erg)"] = table["Energy (erg)"].apply(lambda x: f"{x:.2e}")
        return table

    def plot_flares_distribution(self, sector=None, exposition=None, method=None,
                                 snr_threshold=3.0, sigma_det=2.0, sigma_low=1.0,
                                 min_consecutive=3, R_star_solar=0.82,
                                 T_eff=3665, T_flare=10000, **kwargs):
        flares = self.get_all_flares_data(
            sector=sector, exposition=exposition, method=method,
            snr_threshold=snr_threshold, sigma_det=sigma_det, sigma_low=sigma_low,
            min_consecutive=min_consecutive, **kwargs
        )
        if not flares:
            print("No flare detected")
            return

        df = self._add_time_minutes(pd.DataFrame(flares))
        calc = FlareEnergyCalculator(R_star_solar=R_star_solar, T_eff=T_eff, T_flare=T_flare)
        df = calc.calculate_energies(df)

        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        hist_data = [
            (df['log_energy'], 'Log energy', 'Log$_{10}$ Energy [ergs]', 'darkred'),
            (df['duration_min'], 'Total duration', 'Duration [minutes]', 'darkblue'),
            (df['rise_time_min'], 'Rise time', 'Rise time [minutes]', 'darkgreen'),
            (df['decay_time_min'], 'Decay time', 'Decay time [minutes]', 'darkorange'),
        ]
        for ax, (data, title, xlabel, color) in zip(axes.flat, hist_data):
            clean = data.dropna()
            clean = clean[np.isfinite(clean)]
            if len(clean) == 0:
                ax.text(0.5, 0.5, 'Sem dados válidos',
                        transform=ax.transAxes, ha='center', va='center')
                continue
            ax.hist(clean, bins=15, color=color, edgecolor='white', alpha=0.8, rwidth=0.9)
            ax.set_title(f'{title} distribution', fontsize=12)
            ax.set_xlabel(xlabel, fontsize=11)
            ax.set_ylabel('Number of flares', fontsize=11)
            ax.grid(axis='y', linestyle='--', alpha=0.3)
            ax.yaxis.set_major_locator(MaxNLocator(integer=True))
            ax.legend(loc='upper right', fontsize=9)

        sector_text = f"Setor {sector}" if sector else "All sectors"
        exptime_text = f"({exposition}s)" if exposition else ""
        plt.suptitle(f'Flare property distribution - {sector_text} {exptime_text}',
                     fontsize=14, y=1.02)
        plt.tight_layout()
        plt.show()


# ====================================================================== #
# Energy calculator
# ====================================================================== #
class FlareEnergyCalculator:
    def __init__(self, R_star_solar=1.0, T_eff=5778, T_flare=9000,
                 bandpass_nm=None):
        self.R_sun = 6.957e10
        self.sigma_sb = sigma * 1e3
        self.R_star = R_star_solar * self.R_sun
        self.T_eff = T_eff
        self.T_flare = T_flare
        self.bandpass_nm = bandpass_nm
        self._correction = self._compute_bandpass_correction() 

    def _compute_bandpass_correction(self):
            if self.bandpass_nm is None:
                return 1.0
    
            lam = np.linspace(self.bandpass_nm[0] * 1e-9,
                              self.bandpass_nm[1] * 1e-9, 2000)
    
            def band_integral(T):
                B = (2 * 6.62607015e-34 * 299792458 ** 2 / lam ** 5) / \
                    np.expm1(6.62607015e-34 * 299792458 / (lam * 1.38e-23 * T))
                return np.trapz(B, lam)
    
            integ_eff = band_integral(self.T_eff)
            integ_flare = band_integral(self.T_flare)
            # f(T) ∝ ∫_band B_λ dλ / T⁴  (pois ∫₀^∞ B_λ dλ = σT⁴/π)
            return (integ_eff / self.T_eff ** 4) / (integ_flare / self.T_flare ** 4)

    def calculate_energies(self, flares_data):
            df = pd.DataFrame(flares_data) if isinstance(flares_data, list) else flares_data.copy()
            if df.empty:
                return df
    
            ed_array = df['ed_seconds'].astype(float).values
            area_star = 4 * np.pi * (self.R_star ** 2)
            l_star = area_star * self.sigma_sb * (self.T_eff ** 4)
            df['energy_ergs'] = l_star * ed_array * self._correction
    
            with np.errstate(divide='ignore', invalid='ignore'):
                df['log_energy'] = np.log10(df['energy_ergs'].replace(0, np.nan))
            return df

    def get_summary(self, flares_df):
        summary = flares_df.groupby('sector').agg({
            'flare_id': 'count',
            'duration_hours': ['mean', 'max'],
            'energy_ergs': ['mean', 'max'],
            'amplitude': ['max']
        })
        summary.columns = ['count', 'avg_dur_h', 'max_dur_h',
                           'avg_en_erg', 'max_en_erg', 'max_amp']
        return summary