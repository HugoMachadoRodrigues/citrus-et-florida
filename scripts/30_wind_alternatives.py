"""Alternative treatments of the FAWN wind record (first revision).

The wind-standardized scenario replaces each station's daily 10-m wind by its calendar-month
mean, which removes any wind trend together with the genuine day-to-day and year-to-year
variability of wind. This script tests how much the results depend on that choice, with four
alternatives that keep measured radiation, temperature and humidity:

  detrended   measured daily wind minus the station's linear (Sen) trend in annual mean wind,
              centred on the middle of its record: keeps the measured variability, removes the
              trend (real or instrumental);
  era5        FAWN calendar-month climatology multiplied by the daily relative anomaly of
              ERA5-Land wind at the station (daily wind / its calendar-month mean): keeps the
              reanalysis variability and trend at the station's own wind level;
  gridmet     the same with gridMET daily mean 10-m wind;
  fao_2ms     a constant 2 m s-1 at 2 m, the FAO-56 default when wind data are missing.

Each series goes through the same steps as the main FAWN scenarios: daily FAO-56 ETo, monthly
totals (at least 22 valid days), the station x calendar-month scaling factors of script 05,
the relative screening against the network, the Fort Pierce fill and inverse-distance
interpolation from the fixed set of 16 stations (script 06). Annual ETo uses the gap fill of
script 03, on the cell-years of the main analysis.

The script also quantifies what the climatological standardization does to ETo itself at the
daily, monthly and annual scales (difference from ETo with measured wind).

Steps:
    EE_PROJECT=<project> python scripts/30_wind_alternatives.py fetch   # ERA5-Land, gridMET wind
    python scripts/30_wind_alternatives.py build                        # ETo, cells, results
Writes: data/raw/fawn/wind_reanalysis_at_stations.csv, data/processed/fawn_station_monthly_wind_alt.csv,
        data/processed/series/fawn_eto_cells_<alt>.csv, data/processed/wind_alternatives.csv,
        data/processed/wind_standardization_effect.csv
"""

import importlib.util
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
RAW = ROOT / "data" / "raw" / "fawn" / "wind_reanalysis_at_stations.csv"
START, END = 2000, 2025
ALTS = ["detrended", "era5", "gridmet", "fao_2ms"]
U2_FACTOR = 4.87 / np.log(67.8 * 10 - 5.42)  # 10 m -> 2 m (FAO-56), 0.748


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def retry(fn, tries=6):
    import time
    for k in range(tries):
        try:
            return fn()
        except Exception as exc:  # e.g. "Too many concurrent aggregations"
            if k == tries - 1:
                raise
            time.sleep(30 * (k + 1))


def fetch(args=None):
    import ee
    ee.Initialize(project=os.environ["EE_PROJECT"])
    st = pd.read_csv(PROC / "fawn_stations.csv")
    pts = ee.FeatureCollection([ee.Feature(ee.Geometry.Point([r.lon, r.lat]), {"station": int(r.station)})
                                for r in st.itertuples()])
    era = ee.ImageCollection("ECMWF/ERA5_LAND/DAILY_AGGR")
    gm = ee.ImageCollection("IDAHO_EPSCOR/GRIDMET").select("vs")
    rows = []
    for year in range(START, END + 1):
        for half in ((1, 7), (7, 13)):
            s = ee.Date.fromYMD(year, half[0], 1)
            e = ee.Date.fromYMD(year + (half[1] == 13), 1 if half[1] == 13 else half[1], 1)
            ec = era.filterDate(s, e).map(lambda im: im.select("u_component_of_wind_10m")
                                          .hypot(im.select("v_component_of_wind_10m"))
                                          .rename("era5").set("system:time_start", im.get("system:time_start")))
            def table(col, band, scale):
                fc = col.map(lambda im: im.reduceRegions(pts, ee.Reducer.first().setOutputs([band]), scale)
                             .map(lambda f: f.set("t", im.get("system:time_start")))).flatten()
                return ee.data.computeFeatures({"expression": fc.map(lambda f: ee.Feature(None, f.toDictionary())),
                                                "fileFormat": "PANDAS_DATAFRAME"})
            a = retry(lambda: table(ec, "era5", 11132))
            b = retry(lambda: table(gm.filterDate(s, e), "vs", 4000))
            for df, band in ((a, "era5"), (b, "vs")):
                df["date"] = pd.to_datetime(df["t"], unit="ms").dt.normalize()
                rows.append(df[["station", "date", band]].rename(columns={band: "value"}).assign(source=band))
        print(year, flush=True)
    out = pd.concat(rows)
    out = out.pivot_table(index=["station", "date"], columns="source", values="value").reset_index()
    out = out.rename(columns={"vs": "gridmet_wind10"}).rename(columns={"era5": "era5_wind10"})
    RAW.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(RAW, index=False, float_format="%.3f")
    print(f"Wrote {RAW}: {len(out)} station-days")


def alt_winds(d, ref):
    """Daily 10-m wind under each alternative for one station (d: daily FAWN rows)."""
    d = d.copy()
    month = d["date"].dt.month
    valid = d["wind10"].notna()
    clim = d.groupby(month)["wind10"].transform("mean")
    out = {}
    # detrended: Sen slope of annual mean wind (years with >= 330 valid days).
    yr = d[valid].groupby(d["date"].dt.year)["wind10"].agg(["mean", "count"])
    yr = yr[yr["count"] >= 330]
    if len(yr) >= 5:
        x = yr.index.values.astype(float)
        i, j = np.triu_indices(len(x), 1)
        slope = float(np.median((yr["mean"].values[j] - yr["mean"].values[i]) / (x[j] - x[i])))
    else:
        slope = 0.0
    t = d["date"].dt.year + (d["date"].dt.dayofyear - 0.5) / 365.25
    tmid = t[valid].mean()
    out["detrended"] = (d["wind10"] - slope * (t - tmid)).clip(lower=0.1)
    r = d[["date"]].merge(ref, on="date", how="left")
    for src, col in (("era5", "era5_wind10"), ("gridmet", "gridmet_wind10")):
        v = r[col].values
        rclim = pd.Series(v).where(valid.values).groupby(month.values).transform("mean").values
        out[src] = (clim.values * v / rclim)
        out[src] = pd.Series(out[src], index=d.index).where(valid)
    out["fao_2ms"] = pd.Series(2.0 / U2_FACTOR, index=d.index).where(valid)
    return out, slope


def build(args=None):
    s05 = load("s05", ROOT / "scripts" / "05_fawn_eto.py")
    s06 = load("s06", ROOT / "scripts" / "06_fawn_vs_gridmet.py")
    s03 = load("s03", ROOT / "scripts" / "03_summarize_series.py")
    s19 = load("s19", ROOT / "scripts" / "19_trend_robustness.py")
    st = pd.read_csv(PROC / "fawn_stations.csv")
    daily = pd.read_csv(PROC / "fawn_daily.csv", parse_dates=["date"])
    ref = pd.read_csv(RAW, parse_dates=["date"])
    mon_main = pd.read_csv(PROC / "fawn_station_monthly.csv")
    factors = mon_main[["station", "month", "factor"]].drop_duplicates(["station", "month"])

    # 1. Daily ETo under each alternative; monthly totals scaled as in script 05.
    frames, slopes = [], {}
    for r in st.itertuples():
        d = daily[daily["station"] == r.station].sort_values("date").reset_index(drop=True)
        if d.empty:
            continue
        winds, slopes[r.station] = alt_winds(d, ref[ref["station"] == r.station][["date", "era5_wind10", "gridmet_wind10"]])
        for alt, w in winds.items():
            d[f"eto_{alt}"] = s05.fao56_eto(d.assign(wind10=w), r.lat, r.elev_m)
        frames.append(d)
    daily = pd.concat(frames, ignore_index=True)
    daily["year"], daily["month"] = daily["date"].dt.year, daily["date"].dt.month
    g = daily.groupby(["station", "year", "month"])
    ndays = None
    mon = g.size().rename("days").reset_index()[["station", "year", "month"]]
    ndays = pd.to_datetime(dict(year=mon["year"], month=mon["month"], day=1)).dt.days_in_month.values
    for col in ["eto_pm", "eto_pm_wc"] + [f"eto_{a}" for a in ALTS]:
        n = g[col].count().values
        m = g[col].mean().values
        mon[col] = np.where(n >= s05.MIN_DAYS, m * ndays, np.nan)
    mon = mon.merge(factors, on=["station", "month"], how="left")
    for col in ["eto_pm", "eto_pm_wc"] + [f"eto_{a}" for a in ALTS]:
        mon[col] = mon[col] * mon["factor"]
    mon.to_csv(PROC / "fawn_station_monthly_wind_alt.csv", index=False, float_format="%.2f")

    # 2. Effect of the climatological standardization on ETo itself.
    eff = []
    # Days with ETo below 0.5 mm are left out of the relative daily differences.
    dd = daily.dropna(subset=["eto_pm", "eto_pm_wc"]).query("eto_pm >= 0.5")
    for scale, frame in (("daily", dd.assign(a=dd["eto_pm"], b=dd["eto_pm_wc"])),
                         ("monthly", mon.dropna(subset=["eto_pm", "eto_pm_wc"]).assign(a=lambda x: x["eto_pm"], b=lambda x: x["eto_pm_wc"]))):
        diff = 100 * (frame["b"] / frame["a"] - 1)
        eff.append({"scale": scale, "n": len(frame), "mean_diff_pct": diff.mean(),
                    "abs_diff_median_pct": diff.abs().median(), "abs_diff_p90_pct": diff.abs().quantile(0.9),
                    "r": np.corrcoef(frame["a"], frame["b"])[0, 1]})
    yr = mon.groupby(["station", "year"]).agg(n=("eto_pm", "count"), a=("eto_pm", "sum"), b=("eto_pm_wc", "sum"),
                                              nb=("eto_pm_wc", "count")).reset_index()
    yr = yr[(yr["n"] == 12) & (yr["nb"] == 12)]
    diff = 100 * (yr["b"] / yr["a"] - 1)
    eff.append({"scale": "annual", "n": len(yr), "mean_diff_pct": diff.mean(),
                "abs_diff_median_pct": diff.abs().median(), "abs_diff_p90_pct": diff.abs().quantile(0.9),
                "r": np.corrcoef(yr["a"], yr["b"])[0, 1]})
    # Early vs late years at the ten long-record stations.
    lr = yr[yr["station"].isin(s06.LONG_STATIONS)]
    for lab, (y0, y1) in (("annual 2000-2005", (2000, 2005)), ("annual 2019-2025", (2019, 2025))):
        q = lr[lr["year"].between(y0, y1)]
        eff.append({"scale": lab, "n": len(q), "mean_diff_pct": 100 * (q["b"].sum() / q["a"].sum() - 1)})
    eff = pd.DataFrame(eff)
    eff.to_csv(PROC / "wind_standardization_effect.csv", index=False, float_format="%.3f")

    # 3. Cells: same screening, fill and interpolation as the main FAWN scenarios.
    cl = pd.read_csv(PROC / "citrus_cells_1km.csv")
    cl["region"] = cl["county"].map(s03.region_of)
    main_cells = pd.read_csv(PROC / "annual_cells_fawn_windclim.csv")
    keep_ids = None
    results = []
    for alt in ["pm_wc"] + ALTS:
        col = f"eto_{alt}"
        fawn = mon[["station", "year", "month", col]].rename(columns={col: "eto_mm"})
        fawn = s06.fill_from_neighbour(s06.qc_relative(fawn))
        share = fawn.groupby("station")["eto_mm"].count() / ((END - START + 1) * 12)
        if keep_ids is None:
            keep_ids = share[share >= 0.8].index  # fixed station set from the main series
        sts = st[st["station"].isin(keep_ids)].reset_index(drop=True)
        dist = s06.haversine_km(cl["lat"].values[:, None], cl["lon"].values[:, None],
                                sts["lat"].values[None, :], sts["lon"].values[None, :])
        wide = (fawn[fawn["station"].isin(keep_ids)]
                .pivot_table(index=["year", "month"], columns="station", values="eto_mm")
                .reindex(columns=sts["station"]))
        out = []
        for (year, month), vals in wide.iterrows():
            v = vals.values
            dk_ = np.where(np.isnan(v)[None, :] | (dist > 80), np.inf, dist)
            idx = np.argsort(dk_, axis=1)[:, :3]
            dk = np.take_along_axis(dk_, idx, axis=1)
            w = np.where(np.isfinite(dk), 1 / np.maximum(dk, 1.0) ** 2, 0)
            vk = np.nan_to_num(v[idx])
            eto = np.where(w.sum(1) > 0, (w * vk).sum(1) / np.where(w.sum(1) > 0, w.sum(1), 1), np.nan)
            out.append(pd.DataFrame({"cell_id": cl["cell_id"], "year": year, "month": month, "eto_mm": eto}))
        e = pd.concat(out, ignore_index=True)
        if alt != "pm_wc":
            e.to_csv(PROC / "series" / f"fawn_eto_cells_{alt}.csv", index=False, float_format="%.2f")
        # Annual ETo with the gap fill of script 03, on the main cell-years.
        e["filled"] = e["eto_mm"].isna()
        clim = e.groupby(["cell_id", "month"])["eto_mm"].transform("mean")
        nmiss = e.groupby(["cell_id", "year"])["filled"].transform("sum")
        e.loc[e["filled"] & (nmiss <= s03.MAX_ETO_FILL), "eto_mm"] = clim
        ga = e.groupby(["cell_id", "year"])["eto_mm"]
        ann = ga.sum(min_count=12).where(ga.count() == 12).rename("eto_alt").reset_index()
        a = main_cells.merge(ann, on=["cell_id", "year"], how="left")
        a = a.dropna(subset=["eto_alt"])
        a = a.assign(eto_year=a["eto_alt"])
        reg = s03.aggregate(a)
        for region in ("All", "Ridge"):
            gg = reg[reg["region"] == region].sort_values("year")
            yrs = gg["year"].values
            kc = (gg["et_mm"] / gg["eto_mm"]).values
            p_hr, _ = s19.mk_hamed_rao(kc)
            row = {"wind": alt, "region": region, "cell_years": int(len(a)),
                   "eto_sen_mm_yr": s19.sen(gg["eto_mm"].values, yrs),
                   "eto_mk_p": s19.mk_hamed_rao(gg["eto_mm"].values)[0],
                   "kc_sen_per_yr": s19.sen(kc, yrs), "kc_mk_p": p_hr,
                   "kc_mean": float(np.mean(kc))}
            for name, pa, pb in (("long", (2000, 2005), (2019, 2025)), ("recent", (2015, 2019), (2021, 2025))):
                c = s19.contrast(gg.assign(kc=kc), pa, pb)
                row.update({f"{name}_dln_kc": c["dln_kc"], f"{name}_kc_lo": c.get("kc_lo"),
                            f"{name}_kc_hi": c.get("kc_hi"), f"{name}_dln_eto": c["dln_eto"]})
            results.append(row)
    res = pd.DataFrame(results)
    res["wind_slope_note"] = ""
    res.to_csv(PROC / "wind_alternatives.csv", index=False, float_format="%.4f")
    sl = pd.Series(slopes).rename("wind_sen_m_s_per_yr")
    sl.to_csv(PROC / "wind_station_trends.csv", header=True, float_format="%.4f")
    pd.set_option("display.width", 220)
    print("Effect of the climatological standardization on ETo (wind-standardized vs measured wind):")
    print(eff.round(2).to_string(index=False))
    print("\nResults under each wind treatment (pm_wc = main wind-standardized scenario):")
    print(res.round(3).to_string(index=False))


if __name__ == "__main__":
    step = sys.argv[1] if len(sys.argv) > 1 else "build"
    {"fetch": fetch, "build": build}[step]()
