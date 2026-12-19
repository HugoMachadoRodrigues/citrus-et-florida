"""Validate OpenET against the only public citrus ET tower in Florida.

USGS 271042081462301, "2X4 Citrus Climate Station near Arcadia" (DeSoto County, flatwoods
orange grove; Jia et al. 2007, Trans. ASABE). Daily ET in NWIS (parameter 72159) runs from
5 May 2004 to 10 August 2010 (first revision: the download used for the submitted version
ended on 10 May 2005; the full record is used now). Monthly tower ET (months with >= 27 days,
scaled to the full month; 75 months, May 2004 to July 2010) is compared with the OpenET
ensemble and its six models over the orange pixels (CDL 212/72 in 2008) within `--radius` m
of the tower.

Metrics: bias of the total (PBIAS), mean absolute error, RMSE, RMSE normalized by the mean
tower ET, r and the Kling-Gupta efficiency with its three components (r, ratio of standard
deviations, ratio of means), for the whole record, for its first 12 months (the window of the
submitted version) and for each 12-month year from May to April; the monthly bias by calendar
month; and the change in ET between the first two and the last two May-April years, measured
by the tower and by each product.

Steps:
    python scripts/12_validate_tower.py fetch     # NWIS daily values -> data/raw/usgs/
    python scripts/12_validate_tower.py extract   # OpenET monthly at the tower (Earth Engine)
    python scripts/12_validate_tower.py compare   # bias, RMSE, r, KGE per model; Kc

Outputs: data/processed/tower_monthly.csv, tower_metrics.csv
"""

import argparse
import importlib.util
import os
import sys
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
RAW = ROOT / "data" / "raw" / "usgs" / "2x4_citrus_dv.rdb"
SITE = "271042081462301"
LON, LAT = -81.77285919, 27.17866155
NWIS_URL = ("https://waterservices.usgs.gov/nwis/dv/?format=rdb&sites=" + SITE +
            "&startDT=2004-01-01&endDT=2010-12-31"
            "&parameterCd=72159,99772,62608,72124,00052,00020")
MODELS = ["ensemble", "disalexi", "eemetric", "geesebal", "ptjpl", "sims", "ssebop"]
CITRUS_CLASSES = [72, 212]


def fetch(args):
    RAW.parent.mkdir(parents=True, exist_ok=True)
    RAW.write_bytes(urllib.request.urlopen(NWIS_URL, timeout=120).read())
    print(f"Wrote {RAW}")


def extract(args):
    import ee
    try:
        ee.Initialize(project=os.environ["EE_PROJECT"])
    except Exception as exc:
        sys.exit(f"Earth Engine init failed: {exc}")
    region = ee.Geometry.Point([LON, LAT]).buffer(args.radius)
    mask = (ee.Image("USDA/NASS/CDL/2008").select("cropland")
            .remap(CITRUS_CLASSES, [1] * len(CITRUS_CLASSES), 0).selfMask())
    rows = []
    months = pd.period_range("2004-01", "2010-12", freq="M")
    for model in MODELS:
        band = "et_ensemble_mad" if model == "ensemble" else "et"
        col = ee.ImageCollection(f"projects/openet/assets/{model}/conus/gridmet/monthly/v2_1")
        imgs = []
        for ym in months:
            s = ee.Date.fromYMD(ym.year, ym.month, 1)
            imgs.append(col.filterDate(s, s.advance(1, "month")).select(band).mosaic()
                        .updateMask(mask).rename(f"m{ym.year}_{ym.month:02d}"))
        stack = ee.ImageCollection(imgs).toBands()
        st = stack.reduceRegion(ee.Reducer.mean().combine(ee.Reducer.count(), sharedInputs=True),
                                region, 30).getInfo()
        for i, ym in enumerate(months):
            key = f"{i}_m{ym.year}_{ym.month:02d}"
            rows.append({"model": model, "year": ym.year, "month": ym.month,
                         "et_mm": st.get(f"{key}_mean"), "px": st.get(f"{key}_count")})
        print(f"{model}: done")
    pd.DataFrame(rows).to_csv(PROC / "tower_openet_monthly.csv", index=False)


def tower_monthly():
    d = pd.read_csv(RAW, sep="\t", comment="#").iloc[1:]
    d["date"] = pd.to_datetime(d["datetime"])
    col = next(c for c in d.columns if c.endswith("_72159_00006"))
    d["et"] = pd.to_numeric(d[col], errors="coerce")
    g = d.groupby([d["date"].dt.year.rename("year"), d["date"].dt.month.rename("month")])
    m = g["et"].agg(["count", "mean"]).reset_index()
    m["days"] = pd.to_datetime(dict(year=m["year"], month=m["month"], day=1)).dt.days_in_month
    m = m[m["count"] >= 27]
    m["tower_mm"] = m["mean"] * m["days"]
    return m[["year", "month", "count", "tower_mm"]]


def tower_eto():
    """Central ETo (FAWN, wind held) at the tower: same IDW and station set as script 06."""
    spec = importlib.util.spec_from_file_location("s06", ROOT / "scripts" / "06_fawn_vs_gridmet.py")
    s06 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(s06)
    fawn = s06.fill_from_neighbour(s06.qc_relative(s06.load_fawn("eto_windclim_mm")))
    st = pd.read_csv(PROC / "fawn_stations.csv")
    share = fawn.groupby("station")["eto_mm"].count() / ((s06.END - s06.START + 1) * 12)
    st = st[st["station"].isin(share[share >= 0.8].index)].copy()
    st["d"] = s06.haversine_km(LAT, LON, st["lat"], st["lon"])
    rows = []
    for (y, mo), g in fawn.merge(st[["station", "d"]], on="station").dropna(
            subset=["eto_mm"]).groupby(["year", "month"]):
        g = g[g["d"] <= 80].nsmallest(3, "d")
        if len(g):
            w = 1 / np.maximum(g["d"], 1) ** 2
            rows.append({"year": y, "month": mo, "eto_mm": (w * g["eto_mm"]).sum() / w.sum()})
    return pd.DataFrame(rows)


def kge_parts(sim, obs):
    r = np.corrcoef(sim, obs)[0, 1]
    alpha, beta = sim.std() / obs.std(), sim.mean() / obs.mean()
    return 1 - np.sqrt((r - 1) ** 2 + (alpha - 1) ** 2 + (beta - 1) ** 2), r, alpha, beta


def kge(sim, obs):
    return kge_parts(sim, obs)[0]


def metrics(g):
    sim, obs = g["et_mm"].values, g["tower_mm"].values
    diff = sim - obs
    k, r, alpha, beta = kge_parts(sim, obs)
    return {"months": len(g), "tower_mm": obs.sum(), "openet_mm": sim.sum(),
            "bias_pct": 100 * diff.sum() / obs.sum(), "mae_mm_month": np.abs(diff).mean(),
            "rmse_mm_month": np.sqrt((diff ** 2).mean()),
            "nrmse_pct": 100 * np.sqrt((diff ** 2).mean()) / obs.mean(),
            "r": r, "alpha": alpha, "beta": beta, "kge": k}


def season_year(y, m):
    """12-month year from May to April, labelled by its first calendar year."""
    return np.where(m >= 5, y, y - 1)


def compare(args):
    tw = tower_monthly()
    oe = pd.read_csv(PROC / "tower_openet_monthly.csv")
    eto = tower_eto()
    d = oe.merge(tw, on=["year", "month"]).merge(eto, on=["year", "month"], how="left")
    d["sy"] = season_year(d["year"].values, d["month"].values)
    d.to_csv(PROC / "tower_monthly.csv", index=False, float_format="%.2f")
    first = (d["year"] * 100 + d["month"]).between(200405, 200504)
    rows, by_year, by_month = [], [], []
    for model, g in d.groupby("model", sort=False):
        g = g.dropna(subset=["et_mm"])
        rows.append({"model": model, "window": "May 2004-Jul 2010", **metrics(g)})
        rows.append({"model": model, "window": "May 2004-Apr 2005", **metrics(g[first.loc[g.index]])})
        for sy, gy in g.groupby("sy"):
            if len(gy) == 12:
                by_year.append({"model": model, "year_may_apr": f"{sy}-{(sy + 1) % 100:02d}",
                                "tower_mm": gy["tower_mm"].sum(), "openet_mm": gy["et_mm"].sum(),
                                "bias_pct": 100 * (gy["et_mm"].sum() / gy["tower_mm"].sum() - 1)})
        for mo, gm in g.groupby("month"):
            by_month.append({"model": model, "month": mo, "years": len(gm),
                             "bias_pct": 100 * (gm["et_mm"].sum() / gm["tower_mm"].sum() - 1)})
    met, by_year, by_month = pd.DataFrame(rows), pd.DataFrame(by_year), pd.DataFrame(by_month)
    # Change between the first two and the last two complete May-April years, tower vs product.
    yrs = sorted(by_year["year_may_apr"].unique())
    a, b = yrs[:2], yrs[-2:]
    chg = []
    for model, g in by_year.groupby("model", sort=False):
        g = g.set_index("year_may_apr")
        t = 100 * np.log(g.loc[b, "tower_mm"].mean() / g.loc[a, "tower_mm"].mean())
        o = 100 * np.log(g.loc[b, "openet_mm"].mean() / g.loc[a, "openet_mm"].mean())
        slope = np.polyfit(np.arange(len(g)), g["bias_pct"].values, 1)[0]
        chg.append({"model": model, "years_a": "+".join(a), "years_b": "+".join(b),
                    "dln_tower": t, "dln_openet": o, "difference": o - t,
                    "bias_trend_pp_per_yr": slope, "bias_min": g["bias_pct"].min(),
                    "bias_max": g["bias_pct"].max()})
    chg = pd.DataFrame(chg)
    met.to_csv(PROC / "tower_metrics.csv", index=False, float_format="%.3f")
    by_year.to_csv(PROC / "tower_bias_by_year.csv", index=False, float_format="%.3f")
    by_month.to_csv(PROC / "tower_bias_by_month.csv", index=False, float_format="%.3f")
    chg.to_csv(PROC / "tower_change.csv", index=False, float_format="%.3f")
    pd.set_option("display.width", 220)
    e = d[d["model"] == "ensemble"].assign(
        kc_tower=lambda x: x["tower_mm"] / x["eto_mm"], kc_openet=lambda x: x["et_mm"] / x["eto_mm"])
    kc = e.groupby("sy")[["tower_mm", "et_mm", "eto_mm"]].sum()
    kc = kc.assign(kc_tower=kc["tower_mm"] / kc["eto_mm"], kc_openet=kc["et_mm"] / kc["eto_mm"])
    print("Ensemble vs tower by May-April year (mm) and annual Kc with the central ETo:")
    print(kc.round(3).to_string())
    print("\nMetrics per model:")
    print(met.round(3).to_string(index=False))
    print("\nBias of each May-April year (%):")
    print(by_year.pivot(index="model", columns="year_may_apr", values="bias_pct").round(1).to_string())
    print("\nBias by calendar month, all years (%):")
    print(by_month.pivot(index="model", columns="month", values="bias_pct").round(0).to_string())
    print("\nChange in ET between the first two and the last two May-April years (100 x dln):")
    print(chg.round(2).to_string(index=False))


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("step", choices=["fetch", "extract", "compare"])
    p.add_argument("--radius", type=float, default=300, help="footprint radius, m")
    args = p.parse_args()
    {"fetch": fetch, "extract": extract, "compare": compare}[args.step](args)


if __name__ == "__main__":
    main()
