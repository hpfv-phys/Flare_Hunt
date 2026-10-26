import numpy as np, pandas as pd, matplotlib.pyplot as plt, lightkurve as lk
from scipy.constants import sigma, h, c, k
from scipy.ndimage import median_filter
from astropy.stats import sigma_clipped_stats
from matplotlib.ticker import MaxNLocator

class FlareHunt:
    def __init__(self, lightcurves, titles=None):
        self.lightcurves = [lc.remove_nans().normalize() for lc in lightcurves]
        self.titles = titles or [f"Curva de luz {i+1}" for i in range(len(lightcurves))]
        self.time = [lc.time.value for lc in self.lightcurves]
        self.flux = [lc.flux.value for lc in self.lightcurves]
        self.sector = [getattr(lc, "sector", None) for lc in lightcurves]
        self.exposition = [self._infer_exposition(lc) for lc in self.lightcurves]
        self.trend = self.trend_large = self.flux_detrended = None
        self.id_flares = self.flare_ranges = self.plot_ranges = None
        self.median = self.sigma = self.threshold_high = self.threshold_low = []
        self.method = "custom"

    def _infer_exposition(self, lc):
        t = np.array(lc.time.value)
        if len(t) < 2: return None
        dt = np.median(np.diff(t)) * 24 * 3600
        for target, tol in [(20, 2), (120, 5)]:
            if abs(dt - target) < tol: return target
        return int(round(dt))

    @staticmethod
    def _median_window(dt, days=0.3, minimum=5):
        w = int(days / dt)
        if w % 2 == 0: w += 1
        return max(w, minimum)

    def _residual(self, flux, dt):
        w = self._median_window(dt)
        return flux - median_filter(flux, size=w)

    @staticmethod
    def _edge_mask(time, dt, gap_factor, gap_buffer_factor):
        total = time[-1] - time[0]
        mask = (time < time[0] + total*0.001) | (time > time[-1] - total*0.001)
        gaps = np.where(np.diff(time) > gap_factor * dt)[0]
        for gi in gaps:
            mask |= (time >= time[gi] - gap_buffer_factor*dt) & \
                    (time <= time[gi+1] + gap_buffer_factor*dt)
        return mask

    @staticmethod
    def _expand_threshold(residual, p_idx, thr_low, edge_mask):
        s = p_idx
        while s > 0 and residual[s-1] > thr_low and not edge_mask[s-1]: s -= 1
        e = p_idx
        n = len(residual)
        while e < n-1 and residual[e+1] > thr_low and not edge_mask[e+1]: e += 1
        return s, e

    @staticmethod
    def _fwhm_indices(residual, p_idx, s_idx, edge_mask):
        n, half = len(residual), residual[p_idx]/2
        r = p_idx
        while r > s_idx and residual[r] > half: r -= 1
        d = p_idx
        while d < n-1 and residual[d] > half and not edge_mask[d]: d += 1
        return r, d, half

    def _range_for_peak(self, time, residual, edge_mask, p_idx, dt, thr_low,
                        method, fwhm_tail_factor=6.0):
        s, _ = self._expand_threshold(residual, p_idx, thr_low, edge_mask)
        if method == "custom":
            _, e = self._expand_threshold(residual, p_idx, thr_low, edge_mask)
            return s, e
        ir, id_, _ = self._fwhm_indices(residual, p_idx, s, edge_mask)
        fwhm = max(time[id_] - time[ir], dt)
        t_end = time[p_idx] + fwhm_tail_factor * fwhm
        e = p_idx
        while e < len(time) and time[e] < t_end and not edge_mask[e]: e += 1
        return s, min(e, len(time)-1)

    def _prepare_curve(self, idx, gap_factor=5, gap_buffer_factor=5):
        t = np.array(self.time[idx]); f = np.array(self.flux_detrended[idx])
        dt = np.nanmedian(np.diff(t))
        res = self._residual(f, dt)
        em = self._edge_mask(t, dt, gap_factor, gap_buffer_factor)
        _, _, std = sigma_clipped_stats(res, sigma=3.0, maxiters=10)
        return t, f, res, em, dt, std

    def _find_curve_index(self, sector, exposition):
        if sector is None and exposition is None: return 0
        for i, (s, e) in enumerate(zip(self.sector, self.exposition)):
            if sector is not None and s != sector: continue
            if exposition is not None and (e is None or abs(e - exposition) > 1): continue
            return i
        print(f"Nenhuma curva encontrada para setor={sector}, exposição={exposition}. Usando a primeira.")
        return 0

    def _resolve_method(self, method):
        return self.method if method is None else method

    # --- plots básicos ---
    def plot_lightcurves(self, figsize=(14,6), color="k", alpha=0.7):
        for lc, title in zip(self.lightcurves, self.titles):
            fig, ax = plt.subplots(figsize=figsize)
            lc.normalize().plot(ax=ax, color=color, alpha=alpha)
            ax.set_title(title); ax.set_xlabel("Tempo [dias - BTJD]")
            ax.set_ylabel("Fluxo normalizado"); plt.tight_layout(); plt.show()

    def plot_trend(self, figsize=(14,6), color_raw='k', color_trend='r',
                   alpha=0.8, lw_raw=0.8, lw_trend=1.2):
        if self.trend is None: raise RuntimeError("Execute normalize_flux() primeiro.")
        for t, f, tr, title in zip(self.time, self.flux, self.trend, self.titles):
            plt.figure(figsize=figsize)
            plt.plot(t, f, color=color_raw, lw=lw_raw, alpha=alpha, label='Fluxo normalizado')
            plt.plot(t, tr, color=color_trend, lw=lw_trend, label='Tendência (Savitzky-Golay)')
            plt.title(title); plt.xlabel("Tempo [dias - BTJD]"); plt.ylabel("Fluxo")
            plt.legend(); plt.tight_layout(); plt.show()

    def plot_all(self, figsize=(14,6), color='k', linewidth=0.8):
        if self.flux_detrended is None: raise ValueError("Execute normalize_flux() primeiro.")
        for t, f, title in zip(self.time, self.flux_detrended, self.titles):
            plt.figure(figsize=figsize)
            plt.plot(t, f, color=color, lw=linewidth)
            plt.title(title); plt.xlabel("Tempo [dias - BTJD]")
            plt.ylabel("Fluxo sem tendência"); plt.tight_layout(); plt.show()

    # --- detrending ---
    def normalize_flux(self, window_long_min=701, polyorder=3,
                       outlier_sigma=3.0, niters=5, gap_factor=5):
        self.trend_large, self.flux_detrended = [], []
        self.trend = self.trend_large
        for t_arr, f_arr in zip(self.time, self.flux):
            dt_min = np.nanmedian(np.diff(t_arr)) * 24 * 60
            gaps = np.where(np.diff(t_arr) > gap_factor * np.nanmedian(np.diff(t_arr)))[0] + 1
            segs_t = np.split(t_arr, gaps); segs_f = np.split(f_arr, gaps)
            tr, fl = [], []
            for ts, fs in zip(segs_t, segs_f):
                if len(ts) < 10:
                    tr_seg = np.full_like(fs, np.nanmedian(fs))
                    tr.append(tr_seg); fl.append(fs/tr_seg); continue
                lc = lk.LightCurve(time=ts, flux=fs)
                w = int(window_long_min / dt_min)
                if w % 2 == 0: w += 1
                if w >= len(ts): w = len(ts)-1 if len(ts) % 2 == 0 else len(ts)
                if w <= polyorder: w = polyorder + 3
                lc_flat, lc_trend = lc.flatten(window_length=w, polyorder=polyorder,
                                               sigma=outlier_sigma, niters=niters,
                                               return_trend=True, break_tolerance=None)
                tr.append(lc_trend.flux.value); fl.append(lc_flat.flux.value)
            self.trend_large.append(np.concatenate(tr))
            self.flux_detrended.append(np.concatenate(fl))

    # --- detecção separada (Custom vs Davenport) ---
    def _detect_candidates_custom(self, f, time_arr, sigma_det, sigma_low, snr_threshold,
                                   min_consecutive, check_shape, gap_factor, gap_buffer_factor):
        dt = np.nanmedian(np.diff(time_arr))
        res = self._residual(f, dt)
        em = self._edge_mask(time_arr, dt, gap_factor, gap_buffer_factor)
        _, med, std = sigma_clipped_stats(res, sigma=3.0, maxiters=10)
        
        s_det = 3.0 if sigma_det is None else sigma_det
        s_high = 3.0 if snr_threshold is None else snr_threshold
        s_low = 2.0 if sigma_low is None else sigma_low
        min_c = 3 if min_consecutive is None else min_consecutive

        thr_det, thr_high, thr_low = s_det * std, s_high * std, s_low * std
        peaks, s_list, e_list = [], [], []
        i, n = 0, len(f)
        while i < n - (min_c - 1):
            seg = res[i:i+min_c]
            if (not em[i] and np.all(seg > thr_det)
                    and not np.any(em[i:i+min_c])):
                te = i + min_c
                while te < n and res[te] > thr_low and not em[te]: te += 1
                s = i
                while s > 0 and res[s-1] > thr_low and not em[s-1]: s -= 1
                p = s + np.argmax(res[s:te])
                if res[p] > thr_high:
                    if not check_shape or (time_arr[p]-time_arr[s]) < (time_arr[te-1]-time_arr[p]):
                        peaks.append(p); s_list.append(s); e_list.append(te-1)
                i = te
            else: i += 1
        stats = {"median": med, "sigma": std, "thr_high": thr_high, "thr_low": thr_low,
                 "residual": res, "dt_median": dt, "n": n}
        return np.array(peaks, dtype=int), s_list, e_list, stats

    def _detect_candidates_davenport(self, f, time_arr, sigma_det, sigma_low, snr_threshold,
                                      min_consecutive, check_shape, gap_factor, gap_buffer_factor):
        dt = np.nanmedian(np.diff(time_arr))
        res = self._residual(f, dt)
        em = self._edge_mask(time_arr, dt, gap_factor, gap_buffer_factor)
        _, med, std = sigma_clipped_stats(res, sigma=3.0, maxiters=10)
        
        s_det = 2.5 if sigma_det is None else sigma_det
        s_high = 2.5 if snr_threshold is None else snr_threshold
        s_low = 1.5 if sigma_low is None else sigma_low
        min_c = 2 if min_consecutive is None else min_consecutive

        thr_det, thr_high, thr_low = s_det * std, s_high * std, s_low * std
        peaks, s_list, e_list = [], [], []
        i, n = 0, len(f)
        while i < n - (min_c - 1):
            seg = res[i:i+min_c]
            if (not em[i] and np.all(seg > thr_det)
                    and not np.any(em[i:i+min_c])):
                te = i + min_c
                while te < n and res[te] > thr_low and not em[te]: te += 1
                s = i
                while s > 0 and res[s-1] > thr_low and not em[s-1]: s -= 1
                p = s + np.argmax(res[s:te])
                if res[p] > thr_high:
                    peaks.append(p); s_list.append(s); e_list.append(te-1)
                i = te
            else: i += 1

        if len(peaks) > 1:
            mp, ms, me = [peaks[0]], [s_list[0]], [e_list[0]]
            for p, s, e in zip(peaks[1:], s_list[1:], e_list[1:]):
                if s - me[-1] <= 2:
                    me[-1] = e
                    if res[p] > res[mp[-1]]:
                        mp[-1] = p
                else:
                    mp.append(p); ms.append(s); me.append(e)
            peaks, s_list, e_list = np.array(mp, dtype=int), ms, me

        stats = {"median": med, "sigma": std, "thr_high": thr_high, "thr_low": thr_low,
                 "residual": res, "dt_median": dt, "n": n}
        return np.array(peaks, dtype=int), s_list, e_list, stats

    def _detect(self, method="custom", sigma_det=None, sigma_low=None,
                snr_threshold=None, min_consecutive=None, check_shape=True,
                gap_factor=5, gap_buffer_factor=5, fwhm_tail_factor=6.0,
                padding_cadences=5):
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
                raise ValueError("O método deve ser 'custom' ou 'davenport'.")

            total += len(peaks)
            self.median.append(stats["median"]); self.sigma.append(stats["sigma"])
            self.threshold_high.append(stats["thr_high"]); self.threshold_low.append(stats["thr_low"])
            res, dt, n = stats["residual"], stats["dt_median"], stats["n"]
            em = self._edge_mask(t, dt, gap_factor, gap_buffer_factor)
            thr_low = stats["thr_low"]
            ranges, pranges = [], []
            for p, s in zip(peaks, s_list):
                _, e = self._range_for_peak(t, res, em, p, dt, thr_low,
                                            method, fwhm_tail_factor)
                ranges.append((int(s), int(e)))
                pranges.append((max(0, s-padding_cadences),
                                min(n-1, e+padding_cadences)))
            self.id_flares.append(peaks); self.flare_ranges.append(ranges)
            self.plot_ranges.append(pranges)
        print(f"Total de erupções detectadas ({method}): {total}")

    def detect_flares(self, method="custom", **kwargs):
        if self.flux_detrended is None: self.normalize_flux()
        if method not in ("custom", "davenport"):
            raise ValueError("O método deve ser 'custom' ou 'davenport'.")
        allowed = {"sigma_det","sigma_low","snr_threshold","min_consecutive",
                   "check_shape","gap_factor","gap_buffer_factor","fwhm_tail_factor",
                   "padding_cadences"}
        bad = set(kwargs) - allowed
        if bad: raise TypeError(f"Parâmetro(s) inesperado(s): {bad}")
        self._detect(method=method, **kwargs)

    def plot_flares(self, figsize=(14, 6)):
        if self.id_flares is None:
            raise ValueError("Execute detect_flares() primeiro.")

        for i, (t, f, title) in enumerate(zip(self.time, self.flux_detrended, self.titles)):
            dt = np.nanmedian(np.diff(t))
            res = self._residual(f, dt)

            peaks = self.id_flares[i]
            sig = self.sigma[i] if self.sigma[i] > 0 else 1.0
            thr_h = self.threshold_high[i]
            thr_l = self.threshold_low[i]

            plt.figure(figsize=figsize)
            plt.plot(t, res, 'k', lw=0.6, alpha=0.8)
            plt.axhline(0, color='r', ls=':', label='Nível de base (≈0)')
            plt.axhline(thr_h, color='g', ls=':', label=f'{thr_h/sig:.0f}σ')
            plt.axhline(thr_l, color='b', ls=':', label=f'{thr_l/sig:.0f}σ')

            if len(peaks) > 0:
                plt.scatter(t[peaks], res[peaks], s=35, marker='x',
                            color='b', label='Picos', zorder=3)

            plt.title(title)
            plt.xlabel("Tempo [dias - BTJD]")
            plt.ylabel("Fluxo residual")
            plt.legend(loc='upper right', fontsize=9)

            plt.figtext(0.5, 0.01, f"Erupções detectadas: {len(peaks)}",
                        ha="center", fontsize=11,
                        bbox={"facecolor": "orange", "alpha": 0.2})

            plt.tight_layout(rect=[0, 0.05, 1, 1])
            plt.show()

    def _flare_zoom_plot(self, sector, exposition, desired_peak, flare_duration_hours,
                         object_name, mode, fwhm_tail_factor=6.0, figsize=(14,6)):
        if self.id_flares is None: raise ValueError("Execute detect_flares() primeiro.")
        idx = self._find_curve_index(sector, exposition)
        t, f, res, em, dt, std = self._prepare_curve(idx)
        peaks = self.id_flares[idx]
        if len(peaks) == 0: print("Nenhuma erupção detectada nesta curva."); return

        from scipy.integrate import trapezoid
        eds = []
        for p in peaks:
            s, e = self._range_for_peak(t, res, em, p, dt, std, self.method,
                                        fwhm_tail_factor)
            eds.append(trapezoid(res[s:e+1], t[s:e+1]) if e > s else 0)
        order = np.argsort(eds)[::-1]
        if desired_peak > len(peaks):
            print(f"Há apenas {len(peaks)} erupções disponíveis.")
            desired_peak = 1
        p = peaks[order[desired_peak-1]]
        t0 = t[p]; win = (flare_duration_hours/24)/2
        m = (t >= t0-win) & (t <= t0+win)
        sig = self.sigma[idx] or 1

        plt.figure(figsize=figsize)
        plt.scatter(0, res[p], color="red", s=80, zorder=5, label="Pico")
        plt.axhline(0, color="r", ls="--", alpha=0.6)

        if mode == "simple":
            plt.plot((t[m]-t0)*24, res[m], color="black", lw=0.8, alpha=0.6,
                     label="Fluxo residual")
            plt.axhline(self.threshold_high[idx], color="g", ls=":", label=f"{self.threshold_high[idx]/sig:.0f}σ (Detecção)")
            plt.axhline(self.threshold_low[idx], color="b", ls=":", label=f"{self.threshold_low[idx]/sig:.0f}σ (Cauda)")
            tag = f"(Setor {sector}, {exposition}s)"
        else:
            s, e = self._range_for_peak(t, res, em, p, dt, std, mode,
                                        fwhm_tail_factor)
            color = "darkorange" if mode == "custom" else "mediumpurple"
            method_label = "Personalizado" if mode == "custom" else "Davenport"
            in_area = (np.arange(len(t)) >= s) & (np.arange(len(t)) <= e)
            plot_mask = m | in_area
            plt.plot((t[plot_mask]-t0)*24, res[plot_mask], color="black", lw=0.8,
                     alpha=0.6, label="Fluxo residual")
            plt.scatter((t[in_area]-t0)*24, res[in_area], color=color, s=32,
                        edgecolors="black", linewidths=0.4, zorder=4,
                        label="Pontos dentro da área da erupção")
            plt.fill_between((t[s:e+1]-t0)*24, 0, res[s:e+1], color=color, alpha=0.4,
                             label=f"Área integrada ({method_label})")
            if mode == "davenport":
                ir, id_, half = self._fwhm_indices(res, p, s, em)
                plt.hlines(half, (t[ir]-t0)*24, (t[id_]-t0)*24, color="purple",
                           lw=2.5, ls="--", label="Largura a meia altura (FWHM)")
            plt.axvline((t[s]-t0)*24, color="green", lw=1.5, label="Início")
            plt.axvline((t[e]-t0)*24, color="blue", lw=1.5, label="Fim")
            tag = f"(Setor {sector}) | Método {method_label}"

        plt.title(f"{object_name} — Erupção {desired_peak} {tag}")
        plt.xlabel("Tempo em relação ao pico [h]"); plt.ylabel("Fluxo residual")
        plt.legend(fontsize=9); plt.grid(alpha=0.3); plt.tight_layout(); plt.show()

    def zoom_flare(self, sector=None, exposition=None, desired_peak=1,
                   flare_duration_hours=1, object_name=""):
        self._flare_zoom_plot(sector, exposition, desired_peak,
                              flare_duration_hours, object_name, mode="simple")

    def plot_flare_idx(self, sector=None, exposition=None, desired_peak=1,
                       flare_duration_hours=1.5, object_name="",
                       method=None, fwhm_tail_factor=6.0):
        method = self._resolve_method(method)
        if method not in ("custom","davenport"):
            raise ValueError("O método deve ser 'custom' ou 'davenport'.")
        self._flare_zoom_plot(sector, exposition, desired_peak, flare_duration_hours,
                              object_name, mode=method, fwhm_tail_factor=fwhm_tail_factor,
                              figsize=(10,6))

    def get_all_flares_data(self, sector=None, exposition=None, method=None,
                                sigma_det=None, sigma_low=None, snr_threshold=None,
                                min_consecutive=None, check_shape=True,
                                gap_factor=5, gap_buffer_factor=5, fwhm_tail_factor=6.0):
            from scipy.integrate import trapezoid
            method = self._resolve_method(method)
            
            det_kwargs = dict(snr_threshold=snr_threshold, sigma_det=sigma_det,
                              sigma_low=sigma_low, min_consecutive=min_consecutive,
                              check_shape=check_shape, gap_factor=gap_factor,
                              gap_buffer_factor=gap_buffer_factor)
            if method == "davenport":
                det_kwargs["fwhm_tail_factor"] = fwhm_tail_factor
            self.detect_flares(method=method, **det_kwargs)
    
            out = []
            for i in range(len(self.time)):
                if sector is not None and self.sector[i] != sector: continue
                if exposition is not None and (self.exposition[i] is None
                        or abs(self.exposition[i]-exposition) > 1): continue
                t, f, res, em, dt, std = self._prepare_curve(i, gap_factor, gap_buffer_factor)
                peaks = self.id_flares[i]
                if len(peaks) == 0: continue
                thr_low = self.threshold_low[i] if len(self.threshold_low) > i else (sigma_low or 2.0) * std
                for fid, p in enumerate(peaks, 1):
                    s, e = self._range_for_peak(t, res, em, p, dt, thr_low,
                                                method, fwhm_tail_factor)
                    ft, fr = t[s:e+1], res[s:e+1]
                    ed = trapezoid(fr, ft) if len(ft) > 1 else 0.0
                    out.append({"sector": self.sector[i], "exposition": self.exposition[i],
                                "flare_id": fid, "time_peak": float(t[p]),
                                "amplitude": float(f[p]-1.0),
                                "duration": float(t[e]-t[s]),
                                "rise_time": float(t[p]-t[s]),
                                "decay_time": float(t[e]-t[p]),
                                "ed_seconds": float(ed*24*3600), "method": method})
            out.sort(key=lambda x: x["amplitude"], reverse=True)
            return out

    @staticmethod
    def _add_time_minutes(df):
        df = df.copy()
        for k in ("duration","rise_time","decay_time"):
            df[f"{k}_min"] = df[k]*24*60
        return df

    def create_flares_table(self, sector=None, exposition=None, method=None,
                            snr_threshold=None, sigma_det=None, sigma_low=None,
                            min_consecutive=None, R_star_solar=0.82, T_eff=3665,
                            T_flare=9000, **kwargs):
        flares = self.get_all_flares_data(sector=sector, exposition=exposition,
            method=method, snr_threshold=snr_threshold, sigma_det=sigma_det,
            sigma_low=sigma_low, min_consecutive=min_consecutive, **kwargs)
        df = pd.DataFrame(flares)
        if df.empty: print("Nenhuma erupção detectada."); return df
        df = self._add_time_minutes(df)
        calc = FlareEnergyCalculator(R_star_solar, T_eff, T_flare)
        df = calc.calculate_energies(df)
        table = pd.DataFrame({
            "Pico temporal (BTJD)": df["time_peak"], "Amplitude": df["amplitude"],
            "Duração total (minutos)": df["duration_min"],
            "Tempo de subida (minutos)": df["rise_time_min"],
            "Tempo de decaimento (minutos)": df["decay_time_min"],
            "Energia (erg)": df["energy_ergs"]})
        table = table.sort_values("Energia (erg)", ascending=False).reset_index(drop=True)
        table.insert(0, "ID da erupção", range(1, len(table)+1))
        cols = ["Pico temporal (BTJD)","Amplitude","Duração total (minutos)",
                "Tempo de subida (minutos)","Tempo de decaimento (minutos)"]
        table[cols] = table[cols].round(3)
        table["Energia (erg)"] = table["Energia (erg)"].apply(lambda x: f"{x:.2e}")
        return table

    def plot_flares_distribution(self, sector=None, exposition=None, method=None,
                                 snr_threshold=None, sigma_det=None, sigma_low=None,
                                 min_consecutive=None, R_star_solar=0.82,
                                 T_eff=3665, T_flare=9000, **kwargs):
        flares = []
        for detection_method in ("custom", "davenport"):
            flares.extend(self.get_all_flares_data(
                sector=sector, exposition=exposition, method=detection_method,
                snr_threshold=snr_threshold, sigma_det=sigma_det, sigma_low=sigma_low,
                min_consecutive=min_consecutive, **kwargs))
        if not flares: print("Nenhuma erupção detectada."); return
        df = self._add_time_minutes(pd.DataFrame(flares))
        df = FlareEnergyCalculator(R_star_solar, T_eff, T_flare).calculate_energies(df)
        
        fig, axes = plt.subplots(2, 2, figsize=(14,6))
        data = [(df['log_energy'],'Logaritmo da energia','Log$_{10}$ Energia [erg]'),
                (df['duration_min'],'Duração total','Duração [minutos]'),
                (df['rise_time_min'],'Tempo de subida','Tempo de subida [minutos]'),
                (df['decay_time_min'],'Tempo de decaimento','Tempo de decaimento [minutos]')]
        
        for ax, (d, title, xlabel) in zip(axes.flat, data):
            method_data = []
            colors = {"custom": "darkorange", "davenport": "mediumpurple"}
            labels = {"custom": "Personalizado", "davenport": "Davenport"}
            for detection_method in ("custom", "davenport"):
                clean = d[df["method"] == detection_method].dropna()
                clean = clean[np.isfinite(clean)]
                if len(clean) > 0:
                    method_data.append((clean, labels[detection_method],
                                        colors[detection_method], detection_method))
            if not method_data:
                ax.text(0.5, 0.5, 'Sem dados válidos', transform=ax.transAxes,
                        ha='center', va='center'); continue
            
            # --- Configuração exata de bins por métrica ---
            if "energia" in title.lower():
                # Log de energia: fixo de 31 a 35 com bins de 0.25
                bins = np.arange(31.0, 35.001, 0.25)
            elif "subida" in title.lower():
                # Tempo de subida: bins de 2.5 em 2.5 minutos
                all_vals = np.concatenate([values for values, _, _, _ in method_data])
                max_val = np.max(all_vals) if len(all_vals) > 0 else 2.5
                end = np.ceil(max_val / 2.5) * 2.5
                if end == 0: end = 2.5
                bins = np.arange(0.0, end + 2.5, 2.5)
            else:
                # Duração total e Tempo de decaimento: bins de 25 em 25 minutos
                all_vals = np.concatenate([values for values, _, _, _ in method_data])
                max_val = np.max(all_vals) if len(all_vals) > 0 else 25.0
                end = np.ceil(max_val / 25.0) * 25.0
                if end == 0: end = 25.0
                bins = np.arange(0.0, end + 25.0, 25.0)
            # ---------------------------------------------
            
            for values, label, method_color, detection_method in method_data:
                if detection_method == "custom":
                    ax.hist(values, bins=bins, color=method_color, alpha=0.7,
                            edgecolor='white', label=label)
                else:
                    ax.hist(values, bins=bins, facecolor='none',
                            edgecolor=method_color, hatch='///', linewidth=1.2,
                            label=label)
            ax.set_title(f'Distribuição: {title.lower()}', fontsize=12)
            ax.set_xlabel(xlabel, fontsize=11); ax.set_ylabel('Número de erupções', fontsize=11)
            ax.grid(axis='y', ls='--', alpha=0.3)
            ax.yaxis.set_major_locator(MaxNLocator(integer=True)); ax.legend(fontsize=9)
            
        s_txt = f"Setor {sector}" if sector else "Todos os setores"
        e_txt = f"({exposition}s)" if exposition else ""
        plt.suptitle(f'Distribuição das propriedades das erupções - {s_txt} {e_txt}',
                     fontsize=14, y=1.02)
        plt.tight_layout(); plt.show()

class FlareEnergyCalculator:
    def __init__(self, R_star_solar=1.0, T_eff=3665, T_flare=9000, bandpass_nm=None):
        self.R_sun = 6.957e10
        self.sigma_sb = sigma * 1e3
        self.R_star = R_star_solar * self.R_sun
        self.T_eff, self.T_flare = T_eff, T_flare
        self.bandpass_nm = bandpass_nm
        self._correction = self._compute_bandpass_correction()

    def _compute_bandpass_correction(self):
        if self.bandpass_nm is None: return 1.0
        lam = np.linspace(self.bandpass_nm[0]*1e-9, self.bandpass_nm[1]*1e-9, 2000)
        def band(T):
            B = (2*h*c**2/lam**5)/np.expm1(h*c/(lam*k*T))
            return np.trapz(B, lam)
        return (band(self.T_eff)/self.T_eff**4) / (band(self.T_flare)/self.T_flare**4)

    def calculate_energies(self, flares_data):
        df = pd.DataFrame(flares_data) if isinstance(flares_data, list) else flares_data.copy()
        if df.empty: return df
        area = 4*np.pi*self.R_star**2
        L = area * self.sigma_sb * self.T_eff**4
        df['energy_ergs'] = L * df['ed_seconds'].astype(float).values * self._correction
        with np.errstate(divide='ignore', invalid='ignore'):
            df['log_energy'] = np.log10(df['energy_ergs'].replace(0, np.nan))
        return df

    def get_summary(self, flares_df):
        s = flares_df.groupby('sector').agg({
            'flare_id':'count','duration_hours':['mean','max'],
            'energy_ergs':['mean','max'],'amplitude':['max']})
        s.columns = ['count','avg_dur_h','max_dur_h','avg_en_erg','max_en_erg','max_amp']
        return s