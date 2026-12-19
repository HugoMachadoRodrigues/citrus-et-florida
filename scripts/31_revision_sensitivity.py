"""Sensitivity analyses requested in the first round of review.

Every analysis reuses the constructions of scripts 03, 19 and 23, so the main estimates are
reproduced exactly and only the element named in each step changes. Main setting: OpenET
ensemble, wind-standardized FAWN ETo, contrast 2015-2019 -> 2021-2025 (and 2000-2005 ->
2019-2025), all changes 100 x dln of the ratio of period means.

  coverage      the coverage figures quoted in Sections 2.2-2.4 with their denominators
  missing       alternative treatments of missing ET months; seasonal distribution of missing
                and poorly observed cell-months by period; clear Landsat observations per period
  towerbias     ET corrected month by month with the ensemble bias at the Arcadia tower by
                calendar month (whole record, script 12); spread of the annual bias
  blocks        temporal block length (1-4 years) and spatial block size (10-80 km) of the
                bootstrap intervals; spatial correlogram of the Equation (6) residuals; effective
                number of independent spatial units; lag-1 autocorrelation of the annual series
  multiple      Bonferroni-adjusted intervals for the families of main contrasts
  share         cells with at least 40%, 50% and 75% persistent citrus instead of 25%
  eq6           Equation (6) with a quadratic canopy term, a canopy x AWS interaction, and other
                soil variables (root-zone AWS, drought vulnerability, wetland soils)
  models        consistency among OpenET products: sign of the main contrast, Ridge minus
                flatwoods difference, rank correlation of cell-level ET changes between products
  naipdate      gradient of the NAIP canopy change with the 2023 flight date within regions

Step:   python scripts/31_revision_sensitivity.py [step ...]   (no step: all)
Writes: data/processed/rev_*.csv
"""

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
RECENT = ((2015, 2019), (2021, 2025))
LONG = ((2000, 2005), (2019, 2025))
MODELS = ["ensemble", "disalexi", "eemetric", "geesebal", "ptjpl", "sims", "ssebop"]
RNG = np.random.default_rng(20261218)


def load(name, file):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / file)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


s03 = load("s03", "03_summarize_series.py")
s19 = load("s19", "19_trend_robustness.py")
s23 = load("s23", "23_structure_soil.py")


def cells_meta(block_km=20):
    cl = pd.read_csv(PROC / "citrus_cells_1km.csv")
    cl["region"] = cl["county"].map(s03.region_of)
    cl["block"] = ((cl["x_albers"] // (block_km * 1000)).astype(int).astype(str) + "_"
                   + (cl["y_albers"] // (block_km * 1000)).astype(int).astype(str))
    return cl


def contrasts(a, label, block_km=20, spatial=True):
    """Main contrasts for All and Ridge from a cell-year table with et_year, eto_year."""
    reg = s03.aggregate(a)
    cl = cells_meta(block_km)
    a = a.drop(columns=[c for c in ("block",) if c in a]).merge(cl[["cell_id", "block"]], on="cell_id")
    rows = []
    for region in ("All", "Ridge", "Southwest Flatwoods"):
        g = reg[reg["region"] == region].sort_values("year")
        for name, (pa, pb) in (("recent", RECENT), ("long", LONG)):
            c = s19.contrast(g, pa, pb)
            row = {"case": label, "region": region, "contrast": name, **c}
            if spatial and name == "recent":
                row.update(s19.spatial_ci(a, region, pa, pb))
            rows.append(row)
    return rows


# ------------------------------------------------------------------ coverage
def coverage():
    out = []
    n_cells, n_months = 1698, 26 * 12
    for sfx, lab in (("_windclim", "FAWN, wind-standardized"), ("", "FAWN")):
        e = pd.read_csv(PROC / "series" / f"fawn_eto_cells{sfx}.csv")
        out.append({"item": f"cell-months with interpolated ETo ({lab})", "numerator": int(e["eto_fawn_mm"].notna().sum()),
                    "denominator": len(e), "denominator_note": "1698 cells x 312 months (2000-2025)"})
    m = s03.load_et("ensemble")
    max_px = m.groupby("cell_id")["et_px"].transform("max")
    valid = (m["et_px"] >= 0.5 * max_px) & m["et_mm"].notna()
    out.append({"item": "cell-months passing the valid-pixel rule (ensemble ET)", "numerator": int(valid.sum()),
                "denominator": len(m), "denominator_note": "1698 cells x 312 months"})
    a = pd.read_csv(PROC / "annual_cells_fawn_windclim.csv")
    out.append({"item": "cell-years retained (ET and full-year ETo under all four scenarios)", "numerator": len(a),
                "denominator": n_cells * 26, "denominator_note": "1698 cells x 26 years"})
    out.append({"item": "retained cell-years with 12 valid ET months", "numerator": int(a["et_complete"].sum()),
                "denominator": len(a), "denominator_note": "retained cell-years"})
    out.append({"item": "retained cell-years with at least one gap-filled ETo month (any FAWN scenario)",
                "numerator": int((a["eto_filled"] > 0).sum()), "denominator": len(a),
                "denominator_note": "retained cell-years"})
    # Same share before the common-support rule, over all cell-years of the FAWN scenarios.
    for sfx, lab in (("_windclim", "FAWN, wind-standardized"), ("", "FAWN")):
        e = pd.read_csv(PROC / "series" / f"fawn_eto_cells{sfx}.csv")
        miss = e.groupby(["cell_id", "year"])["eto_fawn_mm"].apply(lambda x: x.isna().sum())
        out.append({"item": f"cell-years with 1-4 missing ETo months before filling ({lab})",
                    "numerator": int(miss.between(1, 4).sum()), "denominator": len(miss),
                    "denominator_note": "1698 cells x 26 years"})
        out.append({"item": f"cell-years with more than 4 missing ETo months ({lab})",
                    "numerator": int((miss > 4).sum()), "denominator": len(miss),
                    "denominator_note": "1698 cells x 26 years"})
    d = pd.DataFrame(out)
    d["share_pct"] = 100 * d["numerator"] / d["denominator"]
    d.to_csv(PROC / "rev_coverage.csv", index=False, float_format="%.3f")
    print(d.to_string(index=False))


# ------------------------------------------------------------------ missing
def annual_et_variant(m, mode):
    """Annual ET per cell-year with an alternative treatment of missing months."""
    m = m.copy()
    max_px = m.groupby("cell_id")["et_px"].transform("max")
    m["valid"] = (m["et_px"] >= 0.5 * max_px) & m["et_mm"].notna()
    v = m[m["valid"]]
    n = v.groupby(["cell_id", "year"]).size().rename("months")
    if mode == "complete":
        a = v.groupby(["cell_id", "year"])["et_mm"].sum().rename("et_year").to_frame().join(n)
        return a[a["months"] == 12]
    # Climatology from the same cell, calendar month and the 5 years centred on the year.
    piv = v.pivot_table(index=["cell_id", "month"], columns="year", values="et_mm")
    years = sorted(m["year"].unique())
    rows = []
    for y in years:
        win = [c for c in piv.columns if abs(c - y) <= 2]
        clim = piv[win].mean(axis=1).rename("clim").reset_index().assign(year=y)
        rows.append(clim)
    clim = pd.concat(rows)
    g = m.merge(clim, on=["cell_id", "month", "year"], how="left")
    g["et_fill"] = np.where(g["valid"], g["et_mm"], g["clim"] if mode == "monthfill" else np.nan)
    if mode == "monthfill":
        a = g.groupby(["cell_id", "year"]).agg(et_year=("et_fill", "sum"), nfill=("valid", lambda x: (~x).sum()),
                                               nclim=("clim", "count"))
        a = a.join(n)
        return a[(a["months"] >= s03.MIN_ET_MONTHS) & (a["nclim"] == 12)]
    # mode == "ratio5": ratio to the 5-year climatology of the same calendar months
    vv = g[g["valid"]]
    a = vv.groupby(["cell_id", "year"]).agg(et_valid=("et_mm", "sum"), clim_valid=("clim", "sum"))
    cy = g.groupby(["cell_id", "year"])["clim"].sum(min_count=12).rename("clim_year")
    a = a.join(cy).join(n)
    a["et_year"] = np.where(a["months"] == 12, a["et_valid"], a["et_valid"] * a["clim_year"] / a["clim_valid"])
    return a[a["months"] >= s03.MIN_ET_MONTHS]


def missing():
    base = pd.read_csv(PROC / "annual_cells_fawn_windclim.csv")
    m = s03.load_et("ensemble")
    rows = contrasts(base, "main (ratio to the cell's whole-record climatology)")
    for mode, lab in (("ratio5", "ratio to the 5-year climatology centred on the year"),
                      ("monthfill", "missing months filled with the 5-year calendar-month mean"),
                      ("complete", "complete years only (12 valid ET months)")):
        et = annual_et_variant(m, mode)[["et_year"]].reset_index()
        a = base.drop(columns=["et_year", "kc"]).merge(et, on=["cell_id", "year"], how="inner")
        rows += contrasts(a, lab)
    res = pd.DataFrame(rows)
    res.to_csv(PROC / "rev_missing_treatments.csv", index=False, float_format="%.3f")
    # Seasonal distribution of missing and poorly observed cell-months by period.
    cnt = pd.concat([pd.read_csv(f) for f in sorted((PROC / "series" / "extra").glob("count_cells_*.csv"))],
                    ignore_index=True).rename(columns={"value": "clear_obs"})
    max_px = m.groupby("cell_id")["et_px"].transform("max")
    m["invalid"] = ~((m["et_px"] >= 0.5 * max_px) & m["et_mm"].notna())
    m = m.merge(cnt[["cell_id", "year", "month", "clear_obs"]], on=["cell_id", "year", "month"], how="left")
    m["unobserved"] = m["clear_obs"] < 0.5
    season = {12: "DJF", 1: "DJF", 2: "DJF", 3: "MAM", 4: "MAM", 5: "MAM", 6: "JJA", 7: "JJA", 8: "JJA",
              9: "SON", 10: "SON", 11: "SON"}
    m["season"] = m["month"].map(season)
    per = {"2000-2005": (2000, 2005), "2015-2019": (2015, 2019), "2021-2025": (2021, 2025)}
    srows = []
    for lab, (y0, y1) in per.items():
        q = m[m["year"].between(y0, y1)]
        for s, g in [("year", q)] + list(q.groupby("season")):
            srows.append({"period": lab, "season": s, "invalid_pct": 100 * g["invalid"].mean(),
                          "unobserved_pct": 100 * g["unobserved"].mean(),
                          "mean_clear_obs": g["clear_obs"].mean()})
    sd = pd.DataFrame(srows)
    sd.to_csv(PROC / "rev_missing_by_season.csv", index=False, float_format="%.2f")
    pd.set_option("display.width", 220)
    print(res[["case", "region", "contrast", "dln_kc", "kc_lo", "kc_hi", "dln_et", "et_lo", "et_hi"]].round(2).to_string(index=False))
    print(sd.pivot(index="season", columns="period", values=["invalid_pct", "unobserved_pct", "mean_clear_obs"]).round(1).to_string())


# ------------------------------------------------------------------ tower bias
def towerbias():
    b = pd.read_csv(PROC / "tower_bias_by_month.csv")
    b = b[b["model"] == "ensemble"].set_index("month")["bias_pct"]
    m = s03.load_et("ensemble")
    m["et_mm"] = m["et_mm"] / (1 + m["month"].map(b) / 100)
    et, _ = s03.annual_et(m)
    base = pd.read_csv(PROC / "annual_cells_fawn_windclim.csv")
    a = base.drop(columns=["et_year", "kc"]).merge(et[["et_year"]].reset_index(), on=["cell_id", "year"])
    rows = contrasts(base, "main") + contrasts(a, "ET divided by the tower bias of its calendar month")
    res = pd.DataFrame(rows)
    yb = pd.read_csv(PROC / "tower_bias_by_year.csv")
    yb = yb[yb["model"] == "ensemble"]
    lb = 100 * np.log(1 + yb["bias_pct"] / 100)
    sd = float(lb.std(ddof=1))
    res = pd.concat([res, pd.DataFrame([{"case": "tower: SD of annual log-bias (May-April years)",
                                         "dln_kc": sd, "dln_et": sd * np.sqrt(2 / 5)}])])
    res.to_csv(PROC / "rev_tower_bias.csv", index=False, float_format="%.3f")
    print(res[["case", "region", "contrast", "dln_kc", "kc_lo", "kc_hi", "dln_et", "et_lo", "et_hi"]].round(2).to_string(index=False))
    print(f"Annual ensemble bias at the tower: SD {sd:.1f} log-%; implied SD of a 5-year vs 5-year "
          f"difference if annual errors were independent: {sd * np.sqrt(2 / 5):.1f}")


# ------------------------------------------------------------------ blocks
def corr_by_distance(c, col, bins=(0, 2, 5, 10, 20, 40, 80, 160)):
    x, y, v = c["x_albers"].values / 1000, c["y_albers"].values / 1000, c[col].values
    v = (v - v.mean()) / v.std()
    i, j = np.triu_indices(len(v), 1)
    d = np.hypot(x[i] - x[j], y[i] - y[j])
    out = []
    for lo, hi in zip(bins[:-1], bins[1:]):
        k = (d > lo) & (d <= hi)
        out.append({"dist_lo_km": lo, "dist_hi_km": hi, "pairs": int(k.sum()),
                    "corr": float(np.mean(v[i[k]] * v[j[k]])) if k.any() else np.nan})
    return out


def blocks():
    a = pd.read_csv(PROC / "annual_cells_fawn_windclim.csv")
    reg = s03.aggregate(a)
    rows = []
    for region in ("All", "Ridge"):
        g = reg[reg["region"] == region].sort_values("year")
        for blk in (1, 2, 3, 4):
            c = s19.contrast(g, *RECENT, block=blk)
            rows.append({"kind": "temporal", "region": region, "block": blk, "dln_kc": c["dln_kc"],
                         "kc_lo": c["kc_lo"], "kc_hi": c["kc_hi"], "dln_et": c["dln_et"],
                         "et_lo": c["et_lo"], "et_hi": c["et_hi"]})
        for km in (10, 20, 40, 80):
            cl = cells_meta(km)
            aa = a.merge(cl[["cell_id", "block"]], on="cell_id")
            sp = s19.spatial_ci(aa, region, *RECENT)
            nb = aa[aa["region"].eq(region) | (region == "All")]["block"].nunique()
            rows.append({"kind": "spatial", "region": region, "block": km, "n_blocks": nb,
                         "kc_lo": sp["kc_lo_spatial"], "kc_hi": sp["kc_hi_spatial"],
                         "et_lo": sp["et_lo_spatial"], "et_hi": sp["et_hi_spatial"]})
    # Lag-1 autocorrelation of the annual series around the Sen line.
    ac = []
    for region in ("All", "Ridge", "Southwest Flatwoods"):
        g = reg[reg["region"] == region].sort_values("year")
        for var in ("kc", "et_mm"):
            y = g[var].values
            t = g["year"].values
            r = y - (np.median(y - s19.sen(y, t) * t) + s19.sen(y, t) * t)
            ac.append({"region": region, "var": var, "lag1": float(np.corrcoef(r[:-1], r[1:])[0, 1]),
                       "lag2": float(np.corrcoef(r[:-2], r[2:])[0, 1])})
    # Equation (6) intercepts by spatial block size, correlogram and effective sample size.
    d, _, cells = s23.data()
    soil = pd.read_csv(PROC / "soils_cells_citrus.csv")
    nc, _ = s23.naip_indices(cells)
    c0 = s23.cell_changes(d, soil, "recent")
    dn, _ = s23.naip_changes(nc, "canopy_cell")
    c0 = c0.join(dn.rename("dnaip")).dropna(subset=["dnaip"])
    c0["dtcc"] = c0["dnaip"]
    c0 = c0.join(cells.set_index("cell_id")[["x_albers", "y_albers"]])
    eq, corr, neff = [], [], []
    for km in (10, 20, 40, 80):
        cc = c0.copy()
        cc["block"] = ((cc["x_albers"] // (km * 1000)).astype(int).astype(str) + "_"
                       + (cc["y_albers"] // (km * 1000)).astype(int).astype(str))
        for grp in ("Ridge", "Southwest Flatwoods"):
            g = cc[cc["region"] == grp]
            r = s23.regression(g, "dln_et")
            eq.append({"block_km": km, "group": grp, "n_blocks": g["block"].nunique(), **r})
    for grp in ("All", "Ridge", "Southwest Flatwoods", "Indian River"):
        g = c0 if grp == "All" else c0[c0["region"] == grp]
        X = np.column_stack([np.ones(len(g)), g["dtcc"], g["aws0_100"] - g["aws0_100"].mean()])
        beta = s23.wls(X, g["dln_et"].values, g["citrus_ha"].values)
        g = g.assign(resid=g["dln_et"].values - X @ beta)
        for row in corr_by_distance(g, "resid"):
            corr.append({"group": grp, **row})
        # Design effect of the weighted mean ET change: spatial-block vs independent cells.
        w = g["citrus_ha"].values
        val = g["dln_et"].values
        iid = [np.average(val[ii], weights=w[ii]) for ii in
               (RNG.integers(0, len(g), len(g)) for _ in range(1000))]
        blk = ((g["x_albers"] // 20000).astype(int).astype(str) + "_" + (g["y_albers"] // 20000).astype(int).astype(str)).values
        ub = np.unique(blk)
        idx = {u: np.where(blk == u)[0] for u in ub}
        bb = []
        for _ in range(1000):
            ii = np.concatenate([idx[u] for u in RNG.choice(ub, len(ub))])
            bb.append(np.average(val[ii], weights=w[ii]))
        neff.append({"group": grp, "cells": len(g), "blocks_20km": len(ub),
                     "var_iid": np.var(iid), "var_block": np.var(bb),
                     "n_eff": len(g) * np.var(iid) / np.var(bb)})
    pd.DataFrame(rows).to_csv(PROC / "rev_block_sizes.csv", index=False, float_format="%.3f")
    pd.DataFrame(ac).to_csv(PROC / "rev_autocorrelation.csv", index=False, float_format="%.3f")
    pd.DataFrame(eq).to_csv(PROC / "rev_eq6_block_sizes.csv", index=False, float_format="%.3f")
    pd.DataFrame(corr).to_csv(PROC / "rev_spatial_correlogram.csv", index=False, float_format="%.3f")
    pd.DataFrame(neff).to_csv(PROC / "rev_effective_n.csv", index=False, float_format="%.3f")
    pd.set_option("display.width", 220)
    print(pd.DataFrame(rows).round(2).to_string(index=False))
    print(pd.DataFrame(ac).round(2).to_string(index=False))
    print(pd.DataFrame(eq)[["block_km", "group", "n_blocks", "intercept", "int_lo", "int_hi"]].round(2).to_string(index=False))
    print(pd.DataFrame(corr).pivot(index=["dist_lo_km", "dist_hi_km"], columns="group", values="corr").round(2).to_string())
    print(pd.DataFrame(neff).round(1).to_string(index=False))


# ------------------------------------------------------------------ multiple comparisons
def boot_contrast(g, pa, pb, q, block=2, n=4000):
    A = g[g["year"].between(*pa)][["et_mm", "eto_mm"]].values
    B = g[g["year"].between(*pb)][["et_mm", "eto_mm"]].values
    bs = np.array([s19.dln_ratio(*A[s19.mb_index(len(A), block, True)].T, *B[s19.mb_index(len(B), block, True)].T)
                   for _ in range(n)])
    return np.percentile(bs[:, 2], [100 * q / 2, 100 * (1 - q / 2)]), np.percentile(bs[:, 0], [100 * q / 2, 100 * (1 - q / 2)])


def multiple():
    rows = []
    # Family 1: four ETo scenarios x (All, Ridge), recent contrast: 8 tests.
    fam = [(lab, sfx, reg) for lab, sfx in s19.SCENARIOS.items() for reg in ("All", "Ridge")]
    q = 0.05 / len(fam)
    for lab, sfx, region in fam:
        g = pd.read_csv(PROC / f"annual_region{sfx}.csv")
        g = g[g["region"] == region].sort_values("year")
        (lo, hi), _ = boot_contrast(g, *RECENT, q)
        c = s19.dln_ratio(g[g["year"].between(*RECENT[0])]["et_mm"], g[g["year"].between(*RECENT[0])]["eto_mm"],
                          g[g["year"].between(*RECENT[1])]["et_mm"], g[g["year"].between(*RECENT[1])]["eto_mm"])
        rows.append({"family": "ETo scenarios x region (8)", "case": f"{lab} / {region}", "level_pct": 100 * (1 - q),
                     "estimate": c[2], "lo": lo, "hi": hi})
    # Family 2: seven OpenET products, common cell-years, all cells and Ridge: 14 tests.
    cells = {m: pd.read_csv(PROC / f"annual_cells_fawn_windclim{'' if m == 'ensemble' else '_' + m}.csv")
             for m in MODELS}
    key = None
    for m, a in cells.items():
        k = set(zip(a["cell_id"], a["year"]))
        key = k if key is None else key & k
    q = 0.05 / 14
    for m, a in cells.items():
        a = a[[k in key for k in zip(a["cell_id"], a["year"])]]
        reg = s03.aggregate(a)
        for region in ("All", "Ridge"):
            g = reg[reg["region"] == region].sort_values("year")
            (lo, hi), (elo, ehi) = boot_contrast(g, *RECENT, q)
            c = s19.contrast(g, *RECENT)
            rows.append({"family": "OpenET products x region (14)", "case": f"{m} / {region}",
                         "level_pct": 100 * (1 - q), "estimate": c["dln_kc"], "lo": lo, "hi": hi,
                         "et_estimate": c["dln_et"], "et_lo": elo, "et_hi": ehi})
    res = pd.DataFrame(rows)
    res.to_csv(PROC / "rev_multiple_comparisons.csv", index=False, float_format="%.3f")
    pd.set_option("display.width", 220)
    print(res.round(2).to_string(index=False))


# ------------------------------------------------------------------ share threshold
def share():
    a = pd.read_csv(PROC / "annual_cells_fawn_windclim.csv")
    cl = cells_meta()
    rows = []
    d, _, cells = s23.data()
    soil = pd.read_csv(PROC / "soils_cells_citrus.csv")
    nc, _ = s23.naip_indices(cells)
    c0 = s23.cell_changes(d, soil, "recent")
    dn, _ = s23.naip_changes(nc, "canopy_cell")
    c0 = c0.join(dn.rename("dnaip")).dropna(subset=["dnaip"])
    c0["dtcc"] = c0["dnaip"]
    frac = cl.set_index("cell_id")["citrus_frac"]
    for thr in (0.25, 0.40, 0.50, 0.75):
        keep = frac[frac >= thr].index
        aa = a[a["cell_id"].isin(keep)]
        rr = contrasts(aa, f">= {int(thr * 100)}% persistent citrus", spatial=True)
        for r in rr:
            sub = cl[cl["cell_id"].isin(keep) & ((r["region"] == "All") | (cl["region"] == r["region"]))]
            r["cells"], r["citrus_ha"] = len(sub), sub["citrus_ha"].sum()
        rows += rr
        for grp in ("Ridge", "Southwest Flatwoods"):
            g = c0[(c0["region"] == grp) & c0.index.isin(keep)]
            if len(g) < 30:
                continue
            r = s23.regression(g, "dln_et")
            rows.append({"case": f">= {int(thr * 100)}% persistent citrus", "region": grp, "contrast": "eq6 intercept",
                         "dln_et": r["intercept"], "et_lo": r["int_lo"], "et_hi": r["int_hi"], "cells": r["n"]})
    res = pd.DataFrame(rows)
    res.to_csv(PROC / "rev_share_threshold.csv", index=False, float_format="%.3f")
    pd.set_option("display.width", 220)
    print(res[["case", "region", "contrast", "cells", "dln_kc", "kc_lo", "kc_hi", "dln_et", "et_lo", "et_hi"]].round(2).to_string(index=False))


# ------------------------------------------------------------------ Equation (6) variants
def eq6():
    d, _, cells = s23.data()
    soil = pd.read_csv(PROC / "soils_cells_citrus.csv")
    nc, _ = s23.naip_indices(cells)
    c0 = s23.cell_changes(d, soil, "recent")
    dn, base = s23.naip_changes(nc, "canopy_cell")
    c = c0.join(dn.rename("dnaip")).join(base.rename("naip0")).dropna(subset=["dnaip"])
    c["dtcc"] = c["dnaip"]
    rows = []

    def fit_variant(g, terms, y="dln_et"):
        means = {t: g[t].mean() for t in ("aws0_100", "rootznaws", "droughty", "pwsl1pomu", "naip0")}

        def design(gg):
            cols = [np.ones(len(gg)), gg["dtcc"]]
            for t in terms:
                if t == "dtcc2":
                    cols.append(gg["dtcc"] ** 2)
                elif t == "dtcc_x_aws":
                    cols.append(gg["dtcc"] * (gg["aws0_100"] - means["aws0_100"]))
                else:
                    cols.append(gg[t] - means[t])
            return np.column_stack(cols)

        def fit(gg):
            return s23.wls(design(gg), gg[y].values, gg["citrus_ha"].values)
        est = fit(g)
        lo, hi = s23.boot(g, fit)
        names = ["intercept", "dtcc"] + terms
        return {f"{n}{s}": v for n, e, l, h in zip(names, est, lo, hi)
                for s, v in (("", e), ("_lo", l), ("_hi", h))}

    variants = {"main (Equation 6)": ["aws0_100"],
                "+ quadratic canopy term": ["aws0_100", "dtcc2"],
                "+ canopy x AWS interaction": ["aws0_100", "dtcc_x_aws"],
                "+ initial canopy index": ["aws0_100", "naip0"],
                "root-zone AWS instead of AWS 0-100 cm": ["rootznaws"],
                "+ drought vulnerability": ["aws0_100", "droughty"],
                "+ share of wetland soils": ["aws0_100", "pwsl1pomu"]}
    for grp in ("All", "Ridge", "Southwest Flatwoods", "Indian River"):
        g = c if grp == "All" else c[c["region"] == grp]
        for lab, terms in variants.items():
            gg = g.dropna(subset=[t for t in terms if t in g.columns])
            rows.append({"group": grp, "variant": lab, "n": len(gg), **fit_variant(gg, terms)})
    res = pd.DataFrame(rows)
    res.to_csv(PROC / "rev_eq6_variants.csv", index=False, float_format="%.4f")
    pd.set_option("display.width", 260)
    cols = [x for x in res.columns if x.startswith(("group", "variant", "n", "intercept", "dtcc"))]
    print(res[cols].round(3).to_string(index=False))
    print(c.groupby("region")[["aws0_100", "rootznaws", "droughty", "pwsl1pomu"]].median().round(2).to_string())


# ------------------------------------------------------------------ models
def models():
    cells = {m: pd.read_csv(PROC / f"annual_cells_fawn_windclim{'' if m == 'ensemble' else '_' + m}.csv")
             for m in MODELS}
    key = None
    for m, a in cells.items():
        k = set(zip(a["cell_id"], a["year"]))
        key = k if key is None else key & k
    ch, rows = {}, []
    for m, a in cells.items():
        a = a[[k in key for k in zip(a["cell_id"], a["year"])]]
        reg = s03.aggregate(a)
        r = {"model": m}
        for region in ("All", "Ridge", "Southwest Flatwoods", "Indian River"):
            g = reg[reg["region"] == region].sort_values("year")
            c = s19.contrast(g, *RECENT)
            r[f"{region}_dln_et"], r[f"{region}_dln_kc"] = c["dln_et"], c["dln_kc"]
        r["ridge_minus_swf_et"] = r["Ridge_dln_et"] - r["Southwest Flatwoods_dln_et"]
        rows.append(r)
        p0 = a[a["year"].between(*RECENT[0])].groupby("cell_id")["et_year"].mean()
        p1 = a[a["year"].between(*RECENT[1])].groupby("cell_id")["et_year"].mean()
        ch[m] = 100 * np.log(p1 / p0)
    res = pd.DataFrame(rows)
    cc = pd.DataFrame(ch).dropna().rank().corr()
    res.to_csv(PROC / "rev_model_consistency.csv", index=False, float_format="%.3f")
    cc.to_csv(PROC / "rev_model_cell_rank_corr.csv", float_format="%.3f")
    pd.set_option("display.width", 220)
    print(res.round(2).to_string(index=False))
    print(cc.round(2).to_string())
    off = cc.values[np.triu_indices(len(cc), 1)]
    print(f"Pairwise Spearman correlation of cell-level ET change: median {np.median(off):.2f}, "
          f"range {off.min():.2f}-{off.max():.2f}")


# ------------------------------------------------------------------ NAIP flight date
def naipdate():
    cl = cells_meta()
    nc, _ = s23.naip_indices(cl)
    dn, base = s23.naip_changes(nc, "canopy_cell")
    doy = nc[nc["year"] == 2023].set_index("cell_id")["doy"]
    c = pd.DataFrame({"dnaip": dn, "doy2023": doy}).join(cl.set_index("cell_id")[["region", "citrus_ha", "block"]]).dropna()
    rows = []
    for grp, g in [("All (region effects)", c)] + list(c.groupby("region")):
        if grp.startswith("All"):
            X = np.column_stack([np.ones(len(g)), g["doy2023"] - g["doy2023"].mean()] +
                                [(g["region"] == r).astype(float) for r in sorted(g["region"].unique())[1:]])
        else:
            X = np.column_stack([np.ones(len(g)), g["doy2023"] - g["doy2023"].mean()])
        def fit(gg, X_cols=X.shape[1], grp=grp):
            if grp.startswith("All"):
                XX = np.column_stack([np.ones(len(gg)), gg["doy2023"] - g["doy2023"].mean()] +
                                     [(gg["region"] == r).astype(float) for r in sorted(g["region"].unique())[1:]])
            else:
                XX = np.column_stack([np.ones(len(gg)), gg["doy2023"] - g["doy2023"].mean()])
            return s23.wls(XX, gg["dnaip"].values, gg["citrus_ha"].values)
        est = fit(g)
        lo, hi = s23.boot(g, fit)
        rows.append({"group": grp, "cells": len(g), "doy_p10": g["doy2023"].quantile(0.1),
                     "doy_p90": g["doy2023"].quantile(0.9), "pp_per_10_days": 10 * est[1],
                     "lo": 10 * lo[1], "hi": 10 * hi[1]})
    res = pd.DataFrame(rows)
    res.to_csv(PROC / "rev_naip_flight_date.csv", index=False, float_format="%.3f")
    print(res.round(2).to_string(index=False))


STEPS = {"coverage": coverage, "missing": missing, "towerbias": towerbias, "blocks": blocks,
         "multiple": multiple, "share": share, "eq6": eq6, "models": models, "naipdate": naipdate}

if __name__ == "__main__":
    for step in (sys.argv[1:] or list(STEPS)):
        print(f"\n==== {step} ====", flush=True)
        STEPS[step]()
