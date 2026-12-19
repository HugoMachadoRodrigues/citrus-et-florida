"""Sentinel-2 winter greenness of the persistent groves: trajectories, agreement with the NAIP
canopy index, effect of the NAIP acquisition dates, and Equation (6) with a canopy measure that
extends to 2025 (first revision).

Reads  data/processed/s2_ndvi_hist_cells.csv (script 27), naip_canopy_indices.csv (script 23),
       structure_soil_cells_naip.csv (script 23), citrus_cells_1km.csv, soils_cells_citrus.csv
Writes data/processed/s2_cells.csv            mean NDVI per cell and period
       data/processed/s2_trajectories.csv     area-weighted winter NDVI by region and year
       data/processed/s2_within_winter.csv    monthly NDVI by region, flight and non-flight winters
       data/processed/s2_naip_agreement.csv   NAIP index change vs S2 change at the flight months
       data/processed/s2_eq6.csv              Equation (6) with the S2 greenness change
"""

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
EDGES = np.linspace(-0.2, 1.0, 61)
MIDS = (EDGES[:-1] + EDGES[1:]) / 2
PRE, POST = range(2016, 2021), range(2021, 2026)  # winters (Dec of y-1 to Feb of y)


def load(name, file):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / file)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


s03 = load("s03", "03_summarize_series.py")
s23 = load("s23", "23_structure_soil.py")


def cell_ndvi():
    h = pd.read_csv(PROC / "s2_ndvi_hist_cells.csv")
    H = np.vstack(h["counts"].str.split(";").map(lambda x: np.array(x, float)).values)
    n = H.sum(1)
    out = h[["cell_id", "period", "kind"]].copy()
    out["px"] = n
    out["ndvi"] = np.where(n > 0, (H * MIDS).sum(1) / np.maximum(n, 1), np.nan)
    # Cells need at least half of their usual clear 10-m pixels in a composite.
    typical = out.groupby("cell_id")["px"].transform("median")
    out.loc[out["px"] < 0.5 * typical, "ndvi"] = np.nan
    out.to_csv(PROC / "s2_cells.csv", index=False, float_format="%.5f")
    return out


def wavg(g, col):
    g = g.dropna(subset=[col])
    return np.average(g[col], weights=g["citrus_ha"]) if len(g) else np.nan


def main():
    cl = pd.read_csv(PROC / "citrus_cells_1km.csv")
    cl["region"] = cl["county"].map(s03.region_of)
    cl["block"] = ((cl["x_albers"] // 20000).astype(int).astype(str) + "_"
                   + (cl["y_albers"] // 20000).astype(int).astype(str))
    s2 = cell_ndvi().merge(cl[["cell_id", "region", "citrus_ha", "block"]], on="cell_id")
    piv = s2.pivot_table(index="cell_id", columns="period", values="ndvi")

    # 1. Winter trajectories, area-weighted, with 95% spatial-block intervals.
    rng = np.random.default_rng(3)
    rows = []
    w = s2[s2["kind"] == "winter"].copy()
    w["year"] = w["period"].str[-4:].astype(int)
    for reg, g in [("All", w)] + list(w.groupby("region")):
        for y, gy in g.groupby("year"):
            gy = gy.dropna(subset=["ndvi"])
            ub = gy["block"].unique()
            idx = {u: np.where(gy["block"].values == u)[0] for u in ub}
            bs = []
            for _ in range(500):
                ii = np.concatenate([idx[u] for u in rng.choice(ub, len(ub))])
                bs.append(np.average(gy["ndvi"].values[ii], weights=gy["citrus_ha"].values[ii]))
            lo, hi = np.percentile(bs, [2.5, 97.5])
            rows.append({"region": reg, "winter": y, "ndvi": wavg(gy, "ndvi"), "lo": lo, "hi": hi,
                         "cells": len(gy)})
    traj = pd.DataFrame(rows)
    base = traj[traj["winter"].isin(PRE)].groupby("region")["ndvi"].mean()
    traj["dln_vs_2016_20"] = 100 * np.log(traj["ndvi"] / traj["region"].map(base))
    traj.to_csv(PROC / "s2_trajectories.csv", index=False, float_format="%.4f")

    # 2. Within-winter course: monthly NDVI by region in flight and non-flight winters.
    m = s2[s2["kind"] == "month"].copy()
    m["month"] = m["period"].str[6:]
    ww = []
    for reg, g in [("All", m)] + list(m.groupby("region")):
        for mon, gm in g.groupby("month"):
            ww.append({"region": reg, "month": mon, "ndvi": wavg(gm, "ndvi"),
                       "cells": int(gm["ndvi"].notna().sum())})
    ww = pd.DataFrame(ww)
    ww.to_csv(PROC / "s2_within_winter.csv", index=False, float_format="%.4f")

    # 3. NAIP flight dates: S2 NDVI in each cell's flight month, and its change between flights.
    nc = pd.read_csv(PROC / "naip_canopy_indices.csv")
    nc["date"] = pd.to_datetime(nc["year"].astype(str) + "-01-01") + pd.to_timedelta(nc["doy"] - 1, unit="D")
    have = {2017: ["2017-10", "2017-11"], 2019: ["2019-10", "2019-11", "2019-12", "2020-01"],
            2023: ["2022-11", "2022-12", "2023-01", "2023-02", "2023-03", "2023-04"]}

    def flight_month(r):
        mon = r["date"].strftime("%Y-%m")
        opts = have[r["year"]]
        if mon in opts:
            return mon
        # nearest available month (December 2017 flights -> November 2017)
        d = [abs((pd.Period(o) - pd.Period(mon)).n) for o in opts]
        return opts[int(np.argmin(d))]

    nc["s2_month"] = nc.apply(flight_month, axis=1)
    nc["s2_flight"] = [piv.at[c, f"month_{mo}"] if c in piv.index else np.nan
                       for c, mo in zip(nc["cell_id"], nc["s2_month"])]
    fl = nc.pivot_table(index="cell_id", columns="year", values=["canopy_cell", "s2_flight", "doy"])
    ag = pd.DataFrame({
        "dnaip": 100 * (fl[("canopy_cell", 2023)] - fl[[("canopy_cell", 2017), ("canopy_cell", 2019)]].mean(1)),
        "ds2_flight": 100 * (fl[("s2_flight", 2023)] - fl[[("s2_flight", 2017), ("s2_flight", 2019)]].mean(1)),
        # same comparison with a fixed calendar window, free of the flight dates
        "ds2_winter": 100 * (piv["winter_2023"] - piv[["winter_2018", "winter_2020"]].mean(1)),
        "doy2023": fl[("doy", 2023)]}).join(cl.set_index("cell_id")[["region", "citrus_ha", "block"]])
    ag["date_part"] = ag["ds2_flight"] - ag["ds2_winter"]
    arows = []
    for reg, g in [("All", ag)] + list(ag.groupby("region")):
        g = g.dropna()
        arows.append({
            "region": reg, "cells": len(g),
            "dnaip_pp": wavg(g, "dnaip"), "ds2_flight_x100": wavg(g, "ds2_flight"),
            "ds2_winter_x100": wavg(g, "ds2_winter"), "date_part_x100": wavg(g, "date_part"),
            "r_dnaip_ds2_flight": float(np.corrcoef(g["dnaip"], g["ds2_flight"])[0, 1]),
            "r_dnaip_ds2_winter": float(np.corrcoef(g["dnaip"], g["ds2_winter"])[0, 1]),
            "r_dnaip_date_part": float(np.corrcoef(g["dnaip"], g["date_part"])[0, 1]),
            "share_cells_dnaip_neg": float((g["dnaip"] < 0).mean()),
            "share_cells_ds2_winter_neg": float((g["ds2_winter"] < 0).mean())})
    agree = pd.DataFrame(arows)
    agree.to_csv(PROC / "s2_naip_agreement.csv", index=False, float_format="%.4f")
    ag.to_csv(PROC / "s2_naip_cells.csv", float_format="%.5f")

    # 4. Equation (6) with the S2 greenness change (winters 2016-2020 -> 2021-2025, and to 2026)
    # in place of the NAIP canopy change, and with both.
    c = pd.read_csv(PROC / "structure_soil_cells_naip.csv", index_col=0)
    pre = piv[[f"winter_{y}" for y in PRE]].mean(1)
    for lab, post in (("s2", POST), ("s2_to2026", range(2021, 2027)), ("s2_2023_25", range(2023, 2026))):
        c[f"d{lab}"] = 100 * (piv[[f"winter_{y}" for y in post]].mean(1) - pre).reindex(c.index)
    c["ds2_2023_naipwin"] = 100 * (piv[["winter_2024", "winter_2025"]].mean(1) - piv["winter_2023"]).reindex(c.index)
    out = []
    for reg, g in [("All", c)] + list(c.groupby("region")):
        for spec, xs in (("NAIP 2017/19->2023 (main)", ["dnaip"]),
                         ("S2 winters 2016-20 -> 2021-25", ["ds2"]),
                         ("S2 winters 2016-20 -> 2021-26", ["ds2_to2026"]),
                         ("S2 winters 2016-20 -> 2023-25", ["ds2_2023_25"]),
                         ("NAIP to 2023 + S2 change 2023 -> 2024/25", ["dnaip", "ds2_2023_naipwin"])):
            gg = g.dropna(subset=xs + ["aws0_100", "dln_et"])

            def fit(cc, xs=xs, mu=gg["aws0_100"].mean()):
                X = np.column_stack([np.ones(len(cc))] + [cc[x] for x in xs] + [cc["aws0_100"] - mu])
                return s23.wls(X, cc["dln_et"].values, cc["citrus_ha"].values)
            est = fit(gg)
            lo, hi = s23.boot(gg, fit)
            row = {"group": reg, "spec": spec, "n": len(gg), "intercept": est[0], "int_lo": lo[0], "int_hi": hi[0]}
            for k, x in enumerate(xs):
                row[f"b_{x}"], row[f"b_{x}_lo"], row[f"b_{x}_hi"] = est[1 + k], lo[1 + k], hi[1 + k]
                row[f"mean_{x}"] = wavg(gg, x)
            row["aws_per10mm"], row["aws_lo"], row["aws_hi"] = 10 * est[-1], 10 * lo[-1], 10 * hi[-1]
            out.append(row)
    eq = pd.DataFrame(out)
    eq.to_csv(PROC / "s2_eq6.csv", index=False, float_format="%.4f")

    pd.set_option("display.width", 250)
    print("Winter NDVI by region:")
    print(traj.pivot(index="winter", columns="region", values="ndvi").round(3).to_string())
    print(traj.pivot(index="winter", columns="region", values="dln_vs_2016_20").round(1).to_string())
    print("\nMonthly NDVI:")
    print(ww.pivot(index="month", columns="region", values="ndvi").round(3).to_string())
    print("\nNAIP vs S2 at flight months:")
    print(agree.round(3).T.to_string())
    print("\nEquation (6) variants:")
    cols = ["group", "spec", "n", "intercept", "int_lo", "int_hi", "aws_per10mm", "aws_lo", "aws_hi"]
    print(eq[cols + [x for x in eq.columns if x.startswith(("b_", "mean_"))]].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
