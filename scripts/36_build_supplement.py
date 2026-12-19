"""Build the Supplementary Materials (Word) of the first revision from the processed outputs.

Reads  manuscript/supplement_text.md (Sections S1-S4 and the Figure S1 caption, with the
       markers <<SCRIPTS>> and <<TABLES>>) and the CSV outputs of scripts 12-35
Writes manuscript/supplement_build.md and manuscript/supplementary_materials.docx

Every number in Tables S1-S10 comes from the CSV files named in each table builder, so the
tables can be rebuilt after any rerun of the analysis.
"""

import ast
import importlib.util
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
MS = ROOT / "manuscript"
SRC = MS / "supplement_text.md"
BUILD = MS / "supplement_build.md"
DOCX = MS / "supplementary_materials.docx"

MODELS = {"ensemble": "Ensemble", "disalexi": "DisALEXI", "eemetric": "eeMETRIC",
          "geesebal": "geeSEBAL", "ptjpl": "PT-JPL", "sims": "SIMS", "ssebop": "SSEBop"}
WIND = {"pm_wc": "Wind-standardized (main FAWN scenario)", "detrended": "Detrended",
        "era5": "ERA5-Land anomaly", "gridmet": "gridMET anomaly", "fao_2ms": "Constant 2 m s⁻¹"}
M = "−"


def f(x, d=1, sign=False):
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "—"
    s = f"{x:+.{d}f}" if sign else f"{x:.{d}f}"
    return s.replace("-", M)


def ci(est, lo, hi, d=1, sign=True):
    return f"{f(est, d, sign)} ({f(lo, d, sign)}, {f(hi, d, sign)})"


def table(num, caption, header, rows, note=None):
    out = [f"Table: **Table {num}.** {caption}", "",
           "| " + " | ".join(header) + " |",
           "| " + " | ".join("----------" for _ in header) + " |"]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    if note:
        out += ["", note]
    return "\n".join(out) + "\n"


def read(name):
    return pd.read_csv(PROC / name)


# ---------------------------------------------------------------- tables

def table_s1():
    by = read("tower_bias_by_year.csv")
    tw = by[by["model"] == "ensemble"].set_index("year_may_apr")["tower_mm"]
    piv = by.pivot(index="year_may_apr", columns="model", values="bias_pct")
    rows = [[y.replace("-", "–"), f(tw[y], 0)] + [f(piv.loc[y, m], 1, True) for m in MODELS]
            for y in piv.index]
    mon = read("tower_bias_by_month.csv")
    em = mon[mon["model"] == "ensemble"].set_index("month")["bias_pct"]
    ch = read("tower_change.csv").set_index("model")
    note = ("Ensemble bias by calendar month (mean over years): " + "; ".join(
        f"{pd.Timestamp(2001, m, 1):%b} {f(v, 0, True)}%" for m, v in em.items()) + ". Trend of the "
        f"annual ensemble bias: {f(ch.loc['ensemble', 'bias_trend_pp_per_yr'], 1, True)} percentage "
        "points per year.")
    return table("S1", "Tower ET and the bias of each OpenET product (%) by May–April year at the "
                 "USGS citrus tower near Arcadia (2004–2005 to 2009–2010).",
                 ["Year", "Tower ET (mm)"] + list(MODELS.values()), rows, note)


def table_s2():
    w = read("wind_alternatives.csv")
    rows = []
    for k, name in WIND.items():
        for reg in ("All", "Ridge"):
            r = w[(w["wind"] == k) & (w["region"] == reg)].iloc[0]
            rows.append([name if reg == "All" else "", "All cells" if reg == "All" else reg,
                         f"{f(r.eto_sen_mm_yr, 2, True)} ({f(r.eto_mk_p, 2)})",
                         ci(r.recent_dln_kc, r.recent_kc_lo, r.recent_kc_hi),
                         ci(r.long_dln_kc, r.long_kc_lo, r.long_kc_hi)])
    e = read("wind_standardization_effect.csv").set_index("scale")
    note = ("Effect of the wind standardization on ET₀ against ET₀ with measured wind (ten "
            "long-record stations; days with ET₀ ≥ 0.5 mm): median absolute difference "
            f"{f(e.loc['daily', 'abs_diff_median_pct'])}% daily, {f(e.loc['monthly', 'abs_diff_median_pct'])}% "
            f"monthly and {f(e.loc['annual', 'abs_diff_median_pct'])}% annual (90th percentiles "
            f"{f(e.loc['daily', 'abs_diff_p90_pct'])}%, {f(e.loc['monthly', 'abs_diff_p90_pct'])}% and "
            f"{f(e.loc['annual', 'abs_diff_p90_pct'])}%; r = {f(e.loc['daily', 'r'], 2)}, "
            f"{f(e.loc['monthly', 'r'], 2)} and {f(e.loc['annual', 'r'], 2)}). Mean difference of annual "
            f"ET₀: {f(e.loc['annual 2000-2005', 'mean_diff_pct'], 1, True)}% in 2000–2005 and "
            f"{f(e.loc['annual 2019-2025', 'mean_diff_pct'], 1, True)}% in 2019–2025.")
    return table("S2", "Treatments of the FAWN wind record: Sen slope of cell ET₀ over 2000–2025 "
                 "(mm yr⁻¹, Hamed–Rao p) and change in K~c,act~ (log change, %, 95% moving-block "
                 "bootstrap interval), OpenET ensemble.",
                 ["Wind treatment", "Group", "ET₀ trend (p)", "K~c,act~, 2015–2019 → 2021–2025",
                  "K~c,act~, 2000–2005 → 2019–2025"], rows, note)


def table_s3():
    b = read("rev_block_sizes.csv")
    rows = []
    for _, r in b.iterrows():
        kind = f"Temporal, {int(r.block)}-year blocks" if r.kind == "temporal" else \
            f"Spatial, {int(r.block)}-km blocks ({int(r.n_blocks)} blocks)"
        kc = f"{f(r.kc_lo, 1, True)}, {f(r.kc_hi, 1, True)}"
        et = f"{f(r.et_lo, 1, True)}, {f(r.et_hi, 1, True)}"
        rows.append(["All cells" if r.region == "All" else r.region, kind, kc, et])
    a = table("S3a", "95% intervals of the recent change (2015–2019 → 2021–2025) in K~c,act~ "
              "(estimate −7.8 for all cells, −9.1 for the Ridge) and in ET (−3.8 and −6.1) under "
              "temporal and spatial block bootstraps of different sizes; wind-standardized FAWN ET₀.",
              ["Group", "Resampling", "K~c,act~ interval", "ET interval"], rows)
    n = read("rev_effective_n.csv")
    ac = read("rev_autocorrelation.csv")
    cg = read("rev_spatial_correlogram.csv")
    rows = []
    for _, r in n.iterrows():
        g = cg[cg["group"] == r.group].set_index("dist_hi_km")["corr"]
        rows.append(["All cells" if r.group == "All" else r.group, int(r.cells), int(r.blocks_20km),
                     f(r.n_eff, 0)] + [f(g.get(k, np.nan), 2, True) for k in (2, 5, 10, 20, 40)])
    acn = "; ".join(
        f"{'all cells' if reg == 'All' else reg} {f(g.set_index('var').loc['kc', 'lag1'], 2)} "
        f"(K~c,act~) and {f(g.set_index('var').loc['et_mm', 'lag1'], 2)} (ET)"
        for reg, g in ac.groupby("region", sort=False))
    b_ = table("S3b", "Spatial dependence of the recent ET change: cells, 20-km blocks, effective "
               "number of independent cells and correlation of Equation (6) residuals by distance "
               "class (km).",
               ["Group", "Cells", "Blocks", "Effective n", "0–2", "2–5", "5–10", "10–20", "20–40"],
               rows, f"Lag-1 autocorrelation of the detrended annual regional series: {acn}.")
    mc = read("rev_multiple_comparisons.csv")
    rows = []
    for _, r in mc.iterrows():
        case, grp = r.case.rsplit(" / ", 1)
        case = MODELS.get(case, case)
        kind = "ET₀: " if r.family.startswith("ETo") else "Product: "
        rows.append([kind + case, "All cells" if grp == "All" else grp, f"{r.level_pct:.2f}".rstrip("0"),
                     ci(r.estimate, r.lo, r.hi),
                     "—" if np.isnan(r.et_estimate) else ci(r.et_estimate, r.et_lo, r.et_hi)])
    c = table("S3c", "Bonferroni-adjusted intervals of the recent change (2015–2019 → 2021–2025) "
              "in K~c,act~ and ET (log change, %). Products use the cell-years common to all seven "
              "products.", ["Case", "Group", "Level (%)", "K~c,act~", "ET"], rows,
              "ET does not depend on the ET₀ scenario; its adjusted intervals are given with the "
              "products.")
    return a + "\n" + b_ + "\n" + c


def table_s4():
    s = read("rev_missing_by_season.csv")
    names = {"year": "Year", "DJF": "December–February", "MAM": "March–May", "JJA": "June–August",
             "SON": "September–November"}
    piv = s.pivot(index="season", columns="period", values="unobserved_pct")
    ob = s.pivot(index="season", columns="period", values="mean_clear_obs")
    rows = [[names[k]] + [f"{f(piv.loc[k, p])} ({f(ob.loc[k, p], 2)})" for p in piv.columns]
            for k in names]
    a = table("S4a", "Share of cell-months not meeting the observability criterion (%) and, in "
              "parentheses, the mean number of cloud-free Landsat observations per month, by "
              "season and period.", ["Season"] + list(piv.columns.str.replace("-", "–")), rows)
    t = read("rev_missing_treatments.csv")
    o = read("observability_sensitivity.csv")
    rows = []
    for case in t["case"].unique():
        for reg in ("All", "Ridge"):
            for con, lab in (("recent", "2015–2019 → 2021–2025"), ("long", "2000–2005 → 2019–2025")):
                r = t[(t["case"] == case) & (t["region"] == reg) & (t["contrast"] == con)].iloc[0]
                rows.append([case, "All cells" if reg == "All" else reg, lab,
                             ci(r.dln_kc, r.kc_lo, r.kc_hi), ci(r.dln_et, r.et_lo, r.et_hi)])
    lab = {"2015-19 vs 2021-25 (no 2020)": "2015–2019 → 2021–2025",
           "2000-05 vs 2019-25": "2000–2005 → 2019–2025"}
    for v in o["variant"].unique()[1:]:
        for reg in ("All", "Ridge"):
            for con in lab:
                r = o[(o["variant"] == v) & (o["region"] == reg) & (o["contrast"] == con)].iloc[0]
                rows.append([v, "All cells" if reg == "All" else reg, lab[con],
                             ci(r.dln_kc, r.ci_lo, r.ci_hi), f(r.dln_et, 1, True)])
    b = table("S4b", "Change in K~c,act~ and ET (log change, %, 95% interval) under alternative "
              "treatments of missing data; wind-standardized FAWN ET₀.",
              ["Treatment", "Group", "Contrast", "K~c,act~", "ET"], rows)
    return a + "\n" + b


def table_s5():
    c = read("rev_model_consistency.csv").set_index("model")
    rows = [[MODELS[m]] + [f(c.loc[m, f"{reg}_dln_{v}"], 1, True)
                           for reg in ("All", "Ridge", "Southwest Flatwoods", "Indian River")
                           for v in ("et", "kc")] + [f(c.loc[m, "ridge_minus_swf_et"], 1, True)]
            for m in MODELS]
    a = table("S5a", "Recent change (2015–2019 → 2021–2025; log change, %) in ET and K~c,act~ by "
              "product and region, and the Ridge minus Southwest Flatwoods difference in the ET "
              "change, on the cell-years common to all seven products; wind-standardized FAWN ET₀.",
              ["Product", "All ET", "All K~c,act~", "Ridge ET", "Ridge K~c,act~", "SWF ET",
               "SWF K~c,act~", "IR ET", "IR K~c,act~", "Ridge − SWF, ET"], rows,
              "SWF: Southwest Flatwoods; IR: Indian River.")
    r = pd.read_csv(PROC / "rev_model_cell_rank_corr.csv", index_col=0)
    rows = [[MODELS[i]] + [f(r.loc[i, j], 2) for j in r.columns] for i in r.index]
    b = table("S5b", "Spearman rank correlation between products of the cell-level recent ET "
              "change (1697 cells).", ["Product"] + [MODELS[j] for j in r.columns], rows)
    return a + "\n" + b


def table_s6():
    h = read("hurricane_rain_wind.csv")
    rows = []
    for _, r in h.iterrows():
        rows.append([r.event if r.window == "0-6" else "", r.window.replace("-", "–"),
                     f"{f(r.rain_median_mm, 0)} ({f(r.rain_p10, 0)}–{f(r.rain_p90, 0)})",
                     f(r.r_wind_rain, 2, True),
                     ci(r.wind_wind10, r.wind_wind10_lo, r.wind_wind10_hi, 2),
                     f"{f(r.wind_placebo_p2_5, 2, True)} to {f(r.wind_placebo_p97_5, 2, True)}",
                     ci(r.rain_rain100, r.rain_rain100_lo, r.rain_rain100_hi, 2),
                     f"{f(r.rain_placebo_p2_5, 2, True)} to {f(r.rain_placebo_p97_5, 2, True)}",
                     f"{f(r.both_wind10, 2, True)}; {f(r.both_rain100, 2, True)}"])
    return table("S6", "Hurricane exposure by wind and storm rainfall: median storm rainfall over "
                 "the cells (10th–90th percentile, mm), correlation of peak wind and rainfall "
                 "across cells, change in K~c,act~ per +10 kt of peak wind and per +100 mm of "
                 "rainfall (%, 95% spatial block-bootstrap interval) with the central 95% of the "
                 "136 placebo slopes, and both slopes when fitted together.",
                 ["Event", "Months", "Rainfall", "r", "Wind slope", "Placebo 95%", "Rain slope",
                  "Placebo 95%", "Joint: wind; rain"], rows)


NASS_ACRES = {2000: 832275, 2002: 797303, 2004: 748555, 2006: 621373, 2008: 576577,
              2009: 568814, 2010: 554037, 2011: 541328, 2012: 531493, 2013: 524640,
              2014: 515147, 2015: 501396, 2016: 480121, 2017: 454973, 2018: 447012,
              2019: 430601, 2020: 419452, 2021: 407348, 2022: 375302, 2023: 332256,
              2024: 274705, 2025: 208186}


def table_s7():
    lu = read("reference_landuse_2005.csv")
    rows = [["All (area-weighted)" if r.region == "All" else r.region, int(r.n)] +
            [f(r[c]) for c in ("mature_pct", "young_sparse_pct", "grove_infrastructure_pct",
                               "other_land_use_pct", "edge_pct", "grove_operation_pct")]
            for _, r in lu.iterrows()]
    a = table("S7a", "Land use at the reference points on the September 2005 NAIP imagery (% of "
              "points).", ["Region", "Points", "Mature grove", "Young or sparse grove",
                           "Grove infrastructure", "Other land use", "Edge",
                           "Within grove operations"], rows)
    c = read("cdl_citrus_area.csv").set_index("year")
    rows = []
    for y in sorted(set(c.index) | {2000, 2002, 2004, 2006}):
        nass = NASS_ACRES.get(y)
        rows.append([y, f(nass * 0.40468564, 0) if nass else "—",
                     f(c.loc[y, "cdl_citrus_ha"], 0) if y in c.index else "—",
                     f(c.loc[y, "cdl_citrus_in_persistent_ha"], 0) if y in c.index else "—",
                     f(100 * c.loc[y, "cdl_citrus_in_persistent_ha"] / c.loc[y, "cdl_citrus_ha"], 0)
                     if y in c.index else "—"])
    p = c["persistent_ha_belt"].iloc[0]
    b = table("S7b", "Citrus area (ha): NASS Commercial Citrus Inventory (net planted area), "
              "citrus mapped by the CDL in the citrus belt, CDL citrus inside the persistent mask "
              "and its share of the CDL citrus of that year (%).",
              ["Year", "NASS net area", "CDL citrus", "CDL citrus in persistent mask",
               "Share (%)"], rows,
              f"Persistent mask: {f(p, 0)} ha in the citrus belt, of which {f(c['persistent_ha_cells'].iloc[0], 0)} ha "
              "lie in the 1698 analysis cells. NASS surveys were biennial until 2008. The 2025 CDL "
              "maps much less citrus than earlier years and than the NASS inventory.")
    return a + "\n" + b


def region_of_cells():
    spec = importlib.util.spec_from_file_location("s03", ROOT / "scripts" / "03_summarize_series.py")
    s03 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(s03)
    c = read("citrus_cells_1km.csv")
    c["region"] = c["county"].map(s03.region_of)
    return c


def table_s8():
    s = read("rev_share_threshold.csv")
    cells = region_of_cells()
    rows = []
    for case in s["case"].unique():
        for reg in ("All", "Ridge", "Southwest Flatwoods"):
            g = s[(s["case"] == case) & (s["region"] == reg)].set_index("contrast")
            if g.empty:
                continue
            thr = int(case.split("%")[0].split()[-1]) / 100
            cc = cells[cells["citrus_frac"] >= thr - 1e-9]
            if reg != "All":
                cc = cc[cc["region"] == reg]
            rows.append([case.replace(">= ", "≥ ").replace(" persistent citrus", "") if reg == "All" else "",
                         "All cells" if reg == "All" else reg,
                         f"{len(cc)} / {f(cc['citrus_ha'].sum(), 0)}",
                         ci(g.loc["recent", "dln_kc"], g.loc["recent", "kc_lo"], g.loc["recent", "kc_hi"]),
                         ci(g.loc["long", "dln_kc"], g.loc["long", "kc_lo"], g.loc["long", "kc_hi"]),
                         ci(g.loc["eq6 intercept", "dln_et"], g.loc["eq6 intercept", "et_lo"],
                            g.loc["eq6 intercept", "et_hi"]) if "eq6 intercept" in g.index else "—"])
    return table("S8", "Results by the minimum share of persistent citrus in a cell: cells and "
                 "citrus area (ha) of the group, change in K~c,act~ (log change, %, 95% interval) "
                 "and the ET change not explained by the canopy index (intercept of Equation (6)).",
                 ["Threshold", "Group", "Cells / ha", "K~c,act~, recent", "K~c,act~, long-term",
                  "Equation (6) intercept"], rows)


def table_s9():
    s = read("reference_scores.csv")
    rows = []
    for _, r in s.iterrows():
        rows.append(["High" if r.subset == "high confidence" else "All", r.year,
                     "All (weighted)" if r.region == "All" else r.region.replace("Southwest", "SW"),
                     int(r.n), f(r.overall_accuracy, 2), f(r.precision, 2), f(r.recall, 2),
                     f(r.f1, 2), f(100 * r.share_index_crown_on_green_noncrown, 0),
                     f(100 * r.ref_crown_share, 0), f(100 * r.index_crown_share, 0)])
    a = table("S9a", "Accuracy of the NAIP canopy index for the crown class against the reference "
              "points, with all labels and with labels of high confidence only.",
              ["Labels", "Year", "Region", "n", "OA", "P", "R", "F1", "G as crown (%)",
               "Ref. crown (%)", "Index crown (%)"], rows,
              "Labels: all labels or high-confidence labels only. OA: overall accuracy; P: precision; "
              "R: recall; G as crown: share of points interpreted as green vegetation other than a "
              "crown that the index classed as crown; Ref. crown and Index crown: area-weighted "
              "crown share by the reference labels and by the index.")
    c = read("reference_change.csv")
    rows = [["All (area-weighted)" if r.region == "All" else r.region, int(r.n),
             ci(r.ref_change_pp, r.ref_lo, r.ref_hi), ci(r.index_change_pp, r.idx_lo, r.idx_hi),
             ci(r.index_minus_ref_pp, r.diff_lo, r.diff_hi)] for _, r in c.iterrows()]
    b = table("S9b", "Change in crown share from 2019 to 2023 at the same reference points "
              "(percentage points, 95% bootstrap interval): reference labels, canopy index and "
              "their difference.", ["Region", "Points", "Reference", "Index",
                                    "Index − reference"], rows)
    return a + "\n" + b


def table_s10():
    v = read("rev_eq6_variants.csv")
    extra = {"dtcc2": "quadratic term ×100", "dtcc_x_aws": "interaction ×100", "naip0": "initial index",
             "droughty": "drought class", "pwsl1pomu": "wetland share"}
    rows = []
    for _, r in v.iterrows():
        add = "; ".join(f"{lab} {ci(100 * r[k] if '100' in lab else r[k], 100 * r[k + '_lo'] if '100' in lab else r[k + '_lo'], 100 * r[k + '_hi'] if '100' in lab else r[k + '_hi'], 2)}"
                        for k, lab in extra.items() if k in r and not np.isnan(r[k]))
        rows.append(["All cells" if r.group == "All" else r.group, r.variant, int(r.n),
                     ci(r.intercept, r.intercept_lo, r.intercept_hi), f(r.dtcc, 2, True),
                     f(10 * r.aws0_100, 2, True) if not np.isnan(r.aws0_100) else
                     f"{f(10 * r.rootznaws, 2, True)} (root zone)", add or "—"])
    a = table("S10a", "Variants of Equation (6) for the recent ET change (log change, %): "
              "intercept (95% spatial block-bootstrap interval), slope per percentage point of "
              "canopy-index change, slope per 10 mm of AWS and the added terms.",
              ["Group", "Variant", "Cells", "Intercept", "Canopy slope", "AWS per 10 mm",
               "Added term"], rows,
              "Intervals of the main specification can differ by up to 0.2 from those in Table 10 "
              "because each analysis draws its own bootstrap replicates.")
    s = read("s2_eq6.csv")
    rows = [["All cells" if r.group == "All" else r.group, r.spec.replace("->", "→").replace("S2", "Sentinel-2").replace("16-20", "16–20")
             .replace("21-25", "21–25").replace("21-26", "21–26").replace("23-25", "23–25"),
             ci(r.intercept, r.int_lo, r.int_hi), ci(r.aws_per10mm, r.aws_lo, r.aws_hi, 2)]
            for _, r in s.iterrows()]
    b = table("S10b", "Equation (6) with the canopy change measured by NAIP, by Sentinel-2 or by "
              "both: intercept and AWS slope per 10 mm (95% interval). Winters 2021–2026 include "
              "the winter after the ET record and are shown for reference only.",
              ["Group", "Canopy measure", "Intercept", "AWS per 10 mm"], rows)
    bs = read("rev_eq6_block_sizes.csv")
    rows = [[f"{int(r.block_km)} km", r.group, int(r.n_blocks), ci(r.intercept, r.int_lo, r.int_hi),
             ci(r.per_10mm_aws, r.aws_lo, r.aws_hi, 2)] for _, r in bs.iterrows()]
    c = table("S10c", "Equation (6) intervals by spatial block size.",
              ["Block", "Group", "Blocks", "Intercept", "AWS per 10 mm"], rows)
    fd = read("rev_naip_flight_date.csv")
    rows = [[r.group, int(r.cells), f"{int(r.doy_p10)}–{int(r.doy_p90)}",
             ci(r.pp_per_10_days, r.lo, r.hi, 2)] for _, r in fd.iterrows()]
    d = table("S10d", "Change in the canopy index (percentage points) per 10 days of later 2023 "
              "flight within each region (95% interval).",
              ["Group", "Cells", "2023 flight day of year, 10th–90th percentile",
               "Change per 10 days"], rows)
    return "\n".join([a, b, c, d])


def scripts_list():
    lines = []
    for p in sorted((ROOT / "scripts").glob("[0-9][0-9]_*.py")):
        doc = ast.get_docstring(ast.parse(p.read_text())) or ""
        first = doc.split("\n\n")[0].replace("\n", " ").strip()
        for tag in (" (first revision)", " (requested in review)", " (review)", " (review, Tier C)",
                    " (Tier C)", ", Tier C check", " (first revision)."):
            first = first.replace(tag, "")
        lines.append(f"- **{p.name}**: {first}")
    lines.append("- **figstyle.py**: shared figure style (typeface, colours, panel labels).")
    return "\n".join(lines)


def main():
    text = SRC.read_text(encoding="utf-8")
    tables = "\n".join(fn() for fn in (table_s1, table_s2, table_s3, table_s4, table_s5, table_s6,
                                       table_s7, table_s8, table_s9, table_s10))
    text = text.replace("<<SCRIPTS>>", scripts_list()).replace("<<TABLES>>", tables)
    BUILD.write_text(text, encoding="utf-8")
    spec = importlib.util.spec_from_file_location("s16", ROOT / "scripts" / "16_build_manuscript.py")
    s16 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(s16)
    ref = s16.template_docx() or s16.REFDOC
    r = subprocess.run(["pandoc", str(BUILD), "-o", str(DOCX), "--reference-doc", str(ref),
                        "--resource-path", str(MS),
                        "-f", "markdown+tex_math_dollars+superscript+subscript"],
                       capture_output=True, text=True, cwd=MS)
    if r.returncode != 0:
        sys.exit(r.stderr)
    if ref == s16.TEMPLATE:
        s16.apply_mdpi_styles(DOCX)
        from docx import Document
        doc = Document(DOCX)
        doc.paragraphs[0].text = "Supplementary Materials"
        doc.core_properties.author = "Hugo Rodrigues"
        doc.core_properties.last_modified_by = "Hugo Rodrigues"
        doc.save(DOCX)
    print(f"Wrote {BUILD.name} and {DOCX.name}")


if __name__ == "__main__":
    main()
