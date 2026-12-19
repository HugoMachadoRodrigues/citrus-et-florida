"""Hurricane exposure: storm rainfall as a second exposure and a larger placebo set (first revision).

rain      gridMET daily precipitation summed over the days each storm of an event was within
          300 km of the citrus cells (plus the following day), per 1-km cell.
          Writes data/processed/hurricane_rain.csv (cell_id, event, rain_mm)
analysis  For each event, the change in relative Kc anomaly (script 08) regressed on peak wind
          and storm rainfall together (WLS, citrus-area weights, 20-km spatial block bootstrap),
          and the wind and rainfall slopes compared with placebo slopes from every calendar month
          of 2001-2020 whose window (-12 to +24 months) contains no event (148 candidate months in
          2001-2002, 2006-2015 and 2018-2020, including the nine Septembers of the main analysis;
          136 have enough data for the regression).
          Writes data/processed/hurricane_rain_wind.csv, hurricane_placebo_extended.csv

Steps:  EE_PROJECT=<project> python scripts/33_hurricane_revision.py rain
        python scripts/33_hurricane_revision.py analysis
"""

import importlib.util
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
HIT = {2004, 2005, 2006, 2017, 2018, 2022, 2023, 2024, 2025}


def load(name, file):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / file)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


s08 = load("s08", "08_hurricane_events.py")


def storm_days(cells):
    """Days on which each event's storms were within 300 km of any citrus cell, plus one day."""
    tracks = s08.read_hurdat(s08.HURDAT, {s for e in s08.EVENTS.values() for s in e["storms"]})
    lat_c, lon_c = np.radians(cells["lat"].values), np.radians(cells["lon"].values)
    out = {}
    for name, ev in s08.EVENTS.items():
        days = set()
        for sid in ev["storms"]:
            tr = s08.interpolate(tracks[sid])
            times = pd.to_datetime(tr.iloc[:, 0])
            for t, la, lo in zip(times, np.radians(tr["lat"].values), np.radians(tr["lon"].values)):
                a = (np.sin((lat_c - la) / 2) ** 2
                     + np.cos(la) * np.cos(lat_c) * np.sin((lon_c - lo) / 2) ** 2)
                if (6371 * 2 * np.arcsin(np.sqrt(a))).min() <= 300:
                    days.add(t.normalize())
        days |= {d + pd.Timedelta(days=1) for d in days}
        out[name] = sorted(days)
    return out


def rain(args=None):
    import ee
    s02 = load("s02", "02_extract_openet_series.py")
    ee.Initialize(project=os.environ["EE_PROJECT"])
    cells = pd.read_csv(PROC / "citrus_cells_1km.csv")
    days = storm_days(cells)
    fc = s02.cells_fc(cells)
    pr = ee.ImageCollection("IDAHO_EPSCOR/GRIDMET").select("pr")
    rows = []
    for name, dd in days.items():
        imgs = [pr.filterDate(d.strftime("%Y-%m-%d"), (d + pd.Timedelta(days=1)).strftime("%Y-%m-%d")).first()
                for d in dd]
        tot = ee.ImageCollection(imgs).sum().rename("rain")
        res = tot.reduceRegions(fc, ee.Reducer.mean(), scale=1000, crs=s02.ALBERS).getInfo()
        for f in res["features"]:
            rows.append({"cell_id": f["properties"]["cell_id"], "event": name,
                         "rain_mm": f["properties"].get("mean")})
        print(f"{name}: {len(dd)} days ({dd[0].date()} to {dd[-1].date()})", flush=True)
    d = pd.DataFrame(rows)
    d.to_csv(PROC / "hurricane_rain.csv", index=False, float_format="%.2f")
    print(d.groupby("event")["rain_mm"].describe().round(0).to_string())


def placebo_months():
    ev = [pd.Period(e["month"], "M") for e in s08.EVENTS.values()]
    out = []
    for p in pd.period_range("2001-01", "2023-12", freq="M"):
        if all(not (p - 12 <= e <= p + 24) for e in ev) and p + 24 <= pd.Period("2025-12", "M"):
            out.append(str(p))
    return out


def cell_change(w, win):
    lo, hi = s08.WINDOWS[win]
    pre = w[w["k"].between(-12, -1)].groupby("cell_id")["rel"].mean()
    post = w[w["k"].between(lo, hi)].groupby("cell_id")["rel"].mean()
    return (post - pre).dropna()


def fit(df, xs):
    X = np.column_stack([np.ones(len(df))] + [df[x].values for x in xs])
    W = df["citrus_ha"].values
    XtW = X.T * W
    return np.linalg.solve(XtW @ X, XtW @ df["y"].values)


def analysis(args=None):
    expo = pd.read_csv(PROC / "hurricane_exposure.csv").set_index("cell_id")
    rn = pd.read_csv(PROC / "hurricane_rain.csv").pivot(index="cell_id", columns="event", values="rain_mm")
    cl = pd.read_csv(PROC / "citrus_cells_1km.csv").set_index("cell_id")
    blocks = ((cl["x_albers"] // 20000).astype(int).astype(str) + "_"
              + (cl["y_albers"] // 20000).astype(int).astype(str))
    m = s08.monthly_kc("ensemble")
    pmonths = placebo_months()
    rng = np.random.default_rng(11)
    joint, plac = [], []
    # Placebo anomalies are computed once per placebo month and reused for every event.
    pw = {}
    for pm in pmonths:
        y = int(pm[:4])
        base_years = [b for b in range(y - 5, y) if b not in HIT][-3:]
        if len(base_years) < 2:
            continue
        pw[pm] = s08.anomalies(m, pm, base_years, 24)
    print(f"{len(pw)} placebo months", flush=True)
    for name, ev in s08.EVENTS.items():
        expo_e = pd.DataFrame({"wind10": expo[name] / 10, "rain100": rn[name] / 100,
                               "citrus_ha": expo["citrus_ha"]})
        w = s08.anomalies(m, ev["month"], ev["baseline"], ev["last"])
        r_wr = float(np.corrcoef(expo_e["wind10"], expo_e["rain100"])[0, 1])
        for win in ("0-6", "7-12", "13-24"):
            if w["k"].max() < s08.WINDOWS[win][1]:
                continue
            d = expo_e.join(cell_change(w, win).rename("y"), how="inner").dropna()
            blk = blocks.reindex(d.index).values
            ub = np.unique(blk)
            idx = {u: np.where(blk == u)[0] for u in ub}
            row = {"event": name, "window": win, "cells": len(d), "r_wind_rain": r_wr,
                   "rain_median_mm": float(rn[name].median()), "rain_p10": float(rn[name].quantile(0.1)),
                   "rain_p90": float(rn[name].quantile(0.9))}
            for lab, xs in (("wind", ["wind10"]), ("rain", ["rain100"]), ("both", ["wind10", "rain100"])):
                est = fit(d, xs)
                bs = np.array([fit(d.iloc[np.concatenate([idx[u] for u in rng.choice(ub, len(ub))])], xs)
                               for _ in range(1000)])
                lo, hi = np.percentile(bs, [2.5, 97.5], axis=0)
                for k, x in enumerate(xs):
                    row[f"{lab}_{x}"] = 100 * est[1 + k]
                    row[f"{lab}_{x}_lo"], row[f"{lab}_{x}_hi"] = 100 * lo[1 + k], 100 * hi[1 + k]
            # Placebo distributions of the single-exposure slopes, all months and Septembers only.
            ps = {"wind10": [], "rain100": []}
            sept = {"wind10": [], "rain100": []}
            for pm, p in pw.items():
                dp = expo_e.join(cell_change(p, win).rename("y"), how="inner").dropna()
                if len(dp) < 100:
                    continue
                for x in ("wind10", "rain100"):
                    b = 100 * fit(dp, [x])[1]
                    ps[x].append(b)
                    if pm.endswith("-09"):
                        sept[x].append(b)
                    plac.append({"event": name, "window": win, "placebo": pm, "exposure": x, "slope": b})
            for x, lab in (("wind10", "wind"), ("rain100", "rain")):
                real = row[f"{lab}_{x}"]
                arr, sp = np.array(ps[x]), np.array(sept[x])
                row[f"{lab}_placebos"] = len(arr)
                row[f"{lab}_placebo_p2_5"], row[f"{lab}_placebo_p97_5"] = np.percentile(arr, [2.5, 97.5])
                row[f"{lab}_share_placebos_below"] = float((arr < real).mean())
                row[f"{lab}_sept_placebos_below"] = int((sp < real).sum())
                row[f"{lab}_sept_placebos"] = len(sp)
            joint.append(row)
            print(name, win, {k: round(v, 2) for k, v in row.items() if isinstance(v, float)}, flush=True)
    pd.DataFrame(joint).to_csv(PROC / "hurricane_rain_wind.csv", index=False, float_format="%.4f")
    pd.DataFrame(plac).to_csv(PROC / "hurricane_placebo_extended.csv", index=False, float_format="%.4f")


if __name__ == "__main__":
    {"rain": rain, "analysis": analysis}[sys.argv[1]]()
