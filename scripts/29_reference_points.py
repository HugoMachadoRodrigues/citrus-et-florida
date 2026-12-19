"""Reference points for the NAIP canopy index and for land use before the CDL (first revision).

Sample. 80 cells per region are drawn with probability proportional to their persistent-citrus
area (without replacement), and in each cell one point is placed at random inside a randomly
chosen persistent-citrus 30-m pixel. Each point is located on the 2-m grid used by the canopy
index (EPSG:5070), and the NAIP NDVI of that 2-m pixel and the Otsu threshold of its cell and
year (script 23, naip_canopy_indices.csv) give the class assigned by the index.

Interpretation sheets. For each point, image chips are cut from NAIP natural-colour imagery and
arranged in numbered sheets in random order, without the index class, so that interpretation
is blind to the index:
  * 2005 (September 2005, 2 m; the NAIP acquisition closest to the 2000-2005 baseline, before
    the CDL record), 120 m x 120 m: is the point in a grove, and of what kind?
        M  grove with mature trees (large crowns, rows closed or nearly closed)
        Y  young or sparse grove (small crowns, many gaps or resets)
        N  not a grove (pasture, field crop, bare or cleared land, built, water, woods)
        U  unclear
  * 2019 (November-December 2019) and 2023 (January-March 2023), 0.6 m, 30 m x 30 m: the 2-m
    pixel at the centre (red square) is
        C  citrus crown (the square lies mostly on a tree crown)
        G  green vegetation that is not a crown (row middle grass or weeds, cover crop)
        B  bare sand, soil, litter, shadow, road or dead material
        U  unclear

Score. With the interpreted labels (data/processed/reference_labels.csv; columns point_id,
year, label), the index class is compared with the reference (crown = C; not crown = G or B;
U excluded): overall accuracy, precision, recall and F1 of the crown class by year and
region, the commission due to green non-crown vegetation, and the change in crown share
between 2019 and 2023 from the labels and from the index at the same points (paired; 95%
intervals by bootstrap over points). For 2005, the share of points in groves with mature
trees, young or sparse groves and other land uses, by region.

Steps:
    EE_PROJECT=<project> python scripts/29_reference_points.py sample
    EE_PROJECT=<project> python scripts/29_reference_points.py resheet   # sheets only
    python scripts/29_reference_points.py score
Writes: data/processed/reference_points.csv, data/processed/reference_sheets/*.png,
        data/processed/reference_scores.csv, reference_landuse_2005.csv
"""

import importlib.util
import io
import os
import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
SHEETS = PROC / "reference_sheets"
PER_REGION = 80
SEED = 20261218
YEARS = {2005: (120, 240), 2019: (30, 240), 2023: (30, 240)}  # window (m), chip size (px)
COLS, ROWS = 6, 5


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def draw_sample(cells):
    rng = np.random.default_rng(SEED)
    out = []
    for region, g in cells.groupby("region"):
        p = g["citrus_ha"] / g["citrus_ha"].sum()
        pick = rng.choice(g.index, size=PER_REGION, replace=False, p=p)
        out.append(cells.loc[pick])
    return pd.concat(out).reset_index(drop=True)


def sample(args):
    import ee
    from PIL import Image, ImageDraw, ImageFont
    s02 = load("s02", ROOT / "scripts" / "02_extract_openet_series.py")
    s03 = load("s03", ROOT / "scripts" / "03_summarize_series.py")
    ee.Initialize(project=os.environ["EE_PROJECT"])
    cells = pd.read_csv(s02.CELLS_CSV)
    cells["region"] = cells["county"].map(s03.region_of)
    sel = draw_sample(cells)
    mask = s02.persistent_citrus(0.85)
    rng = np.random.default_rng(SEED + 1)
    # One random persistent-citrus 30-m pixel per sampled cell, then a random offset inside it.
    pts = []
    for r in sel.itertuples():
        x0, y0 = r.x_albers - 500, r.y_albers - 500
        geom = ee.Geometry.Rectangle([x0, y0, x0 + 1000, y0 + 1000], proj=s02.ALBERS, geodesic=False)
        s = mask.sample(region=geom, scale=30, projection=s02.ALBERS, geometries=True,
                        numPixels=400, seed=int(r.cell_id) % 100000, dropNulls=True)
        coords = s.geometry().transform(s02.ALBERS, 1).coordinates().getInfo()
        coords = coords if isinstance(coords[0], list) else [coords]
        cx, cy = coords[rng.integers(len(coords))]
        # Snap the 30-m pixel centre, then a random point inside the pixel, then the 2-m cell.
        px = np.floor(cx / 30) * 30 + rng.uniform(0, 30)
        py = np.floor(cy / 30) * 30 + rng.uniform(0, 30)
        px, py = np.floor(px / 2) * 2 + 1, np.floor(py / 2) * 2 + 1
        pts.append({"cell_id": r.cell_id, "region": r.region, "x_albers": px, "y_albers": py})
    pts = pd.DataFrame(pts)
    pts.insert(0, "point_id", np.arange(1, len(pts) + 1))
    # NAIP NDVI of the 2-m pixel in 2019 and 2023 (same grid as the canopy index).
    feats = ee.FeatureCollection([ee.Feature(ee.Geometry.Point([r.x_albers, r.y_albers], s02.ALBERS),
                                             {"point_id": int(r.point_id)}) for r in pts.itertuples()])
    naip = ee.ImageCollection("USDA/NAIP/DOQQ")
    for y in (2017, 2019, 2023):
        nd = naip.filterDate(f"{y}-01-01", f"{y + 1}-01-01").mosaic().normalizedDifference(["N", "R"])
        st = nd.rename("nd").reduceRegions(collection=feats, reducer=ee.Reducer.first(),
                                           crs=s02.ALBERS, scale=2).getInfo()
        v = {f["properties"]["point_id"]: f["properties"].get("first") for f in st["features"]}
        pts[f"ndvi_{y}"] = pts["point_id"].map(v)
    ll = ee.FeatureCollection(feats).map(lambda f: f.set(
        "lon", f.geometry().transform("EPSG:4326", 0.01).coordinates().get(0),
        "lat", f.geometry().transform("EPSG:4326", 0.01).coordinates().get(1))).getInfo()
    lonlat = {f["properties"]["point_id"]: (f["properties"]["lon"], f["properties"]["lat"])
              for f in ll["features"]}
    pts["lon"] = pts["point_id"].map(lambda i: lonlat[i][0])
    pts["lat"] = pts["point_id"].map(lambda i: lonlat[i][1])
    thr = pd.read_csv(PROC / "naip_canopy_indices.csv")
    for y in (2017, 2019, 2023):
        t = thr[thr["year"] == y].set_index("cell_id")
        pts[f"thr_{y}"] = pts["cell_id"].map(t["thr_cell"])
        pts[f"index_crown_{y}"] = (pts[f"ndvi_{y}"] >= pts[f"thr_{y}"]).astype(int)
        pts[f"cell_index_{y}"] = pts["cell_id"].map(t["canopy_cell"])
    pts.to_csv(PROC / "reference_points.csv", index=False, float_format="%.4f")
    print(pts.groupby("region")[["index_crown_2019", "index_crown_2023"]].mean().round(3))

    # Chips and sheets.
    make_sheets(pts, naip, s02)


def make_sheets(pts, naip=None, s02=None):
    """Cut (or reuse cached) chips and lay them out in numbered sheets in random order.
    The 2-m pixel is marked by its four corners so that its content stays visible. Where
    the 2005 mosaic has no data at a point, the 2006 acquisition (April-May, 2 m) is used."""
    import ee
    from PIL import Image, ImageDraw, ImageFont, ImageStat
    SHEETS.mkdir(parents=True, exist_ok=True)
    CHIPS = SHEETS / "chips"
    CHIPS.mkdir(exist_ok=True)
    vis = {2005: {"bands": ["R", "G", "B"], "min": 15, "max": 150},
           2006: {"bands": ["R", "G", "B"], "min": 15, "max": 170},
           2019: {"bands": ["R", "G", "B"], "min": 0, "max": 255},
           2023: {"bands": ["R", "G", "B"], "min": 0, "max": 255}}

    def fetch(r, year, win, size):
        x, y = r.x_albers, r.y_albers
        geom = ee.Geometry.Rectangle([x - win / 2, y - win / 2, x + win / 2, y + win / 2],
                                     proj=s02.ALBERS, geodesic=False)
        img = naip.filterDate(f"{year}-01-01", f"{year + 1}-01-01").filterBounds(geom).mosaic()
        url = img.visualize(**vis[year]).getThumbURL({"region": geom, "dimensions": size,
                                                      "crs": s02.ALBERS, "format": "png"})
        for attempt in range(4):
            try:
                return Image.open(io.BytesIO(urllib.request.urlopen(url, timeout=120).read())).convert("RGB")
            except Exception:
                if attempt == 3:
                    return Image.new("RGB", (size, size), (0, 0, 0))

    def chip(args_):
        r, year, win, size = args_
        path = CHIPS / f"{year}_{int(r.point_id):03d}.png"
        if path.exists():
            im = Image.open(path).convert("RGB")
            src = 2006 if (CHIPS / f"{year}_{int(r.point_id):03d}.from2006").exists() else year
            return im, src
        im, src = fetch(r, year, win, size), year
        if year == 2005 and ImageStat.Stat(im).mean[0] < 8:
            im, src = fetch(r, 2006, win, size), 2006
            (CHIPS / f"{year}_{int(r.point_id):03d}.from2006").write_text("")
        im.save(path)
        return im, src

    order_rng = np.random.default_rng(SEED + 2)
    sheet_rows = []
    font = ImageFont.load_default()
    for year, (win, size) in YEARS.items():
        order = order_rng.permutation(len(pts))
        with ThreadPoolExecutor(8) as ex:
            chips = list(ex.map(chip, [(pts.iloc[i], year, win, size) for i in order]))
        per = COLS * ROWS
        for s in range(0, len(order), per):
            sheet = Image.new("RGB", (COLS * (size + 8) + 8, ROWS * (size + 26) + 8), "white")
            d = ImageDraw.Draw(sheet)
            for k, (i, (im, src)) in enumerate(zip(order[s:s + per], chips[s:s + per])):
                cx, cy = 8 + (k % COLS) * (size + 8), 8 + (k // COLS) * (size + 26)
                im = im.resize((size, size)).copy()
                dd = ImageDraw.Draw(im)
                c = size / 2
                red = (255, 0, 0)
                if year == 2005:
                    dd.ellipse([c - 7, c - 7, c + 7, c + 7], outline=red, width=2)
                else:
                    h = size / win  # px per metre; the 2-m pixel spans c-h .. c+h
                    a, b, L = c - h, c + h, 0.6 * h
                    for (x0, y0, sx, sy) in ((a, a, 1, 1), (b, a, -1, 1), (a, b, 1, -1), (b, b, -1, -1)):
                        dd.line([x0, y0, x0 + sx * L, y0], fill=red, width=2)
                        dd.line([x0, y0, x0, y0 + sy * L], fill=red, width=2)
                    for (x0, y0, x1, y1) in ((c, c - 6 * h, c, c - 3 * h), (c, c + 3 * h, c, c + 6 * h),
                                             (c - 6 * h, c, c - 3 * h, c), (c + 3 * h, c, c + 6 * h, c)):
                        dd.line([x0, y0, x1, y1], fill=red, width=1)
                sheet.paste(im, (cx, cy))
                pid = int(pts.iloc[i]["point_id"])
                tag = f"{year}-{s // per + 1}-{k + 1}  (pt {pid})" + ("  [2006]" if src == 2006 else "")
                d.text((cx + 2, cy + size + 4), tag, fill=(0, 0, 0), font=font)
                sheet_rows.append({"year": year, "sheet": s // per + 1, "slot": k + 1, "point_id": pid,
                                   "image_year": src})
            sheet.save(SHEETS / f"sheet_{year}_{s // per + 1:02d}.png")
        print(f"{year}: sheets written", flush=True)
    pd.DataFrame(sheet_rows).to_csv(PROC / "reference_sheet_index.csv", index=False)


def resheet(args):
    import ee
    s02 = load("s02", ROOT / "scripts" / "02_extract_openet_series.py")
    ee.Initialize(project=os.environ["EE_PROJECT"])
    make_sheets(pd.read_csv(PROC / "reference_points.csv"), ee.ImageCollection("USDA/NAIP/DOQQ"), s02)


def boot_ci(x, fn, n=2000, seed=5):
    rng = np.random.default_rng(seed)
    v = [fn(x.iloc[rng.integers(0, len(x), len(x))]) for _ in range(n)]
    return np.percentile(v, [2.5, 97.5])


def prf(g, ref, pred, w=None):
    """Weighted confusion counts and scores. Points are drawn with probability proportional to
    citrus area within each region (80 per region), so within a region every point stands for
    the same grove area; across regions, w rescales each point to its region's citrus area."""
    w = np.ones(len(g)) if w is None else np.asarray(w, float)
    r, q = g[ref].values == 1, g[pred].values == 1
    tp, fp, fn, tn = (w * (r & q)).sum(), (w * (~r & q)).sum(), (w * (r & ~q)).sum(), (w * (~r & ~q)).sum()
    prec = tp / (tp + fp) if tp + fp else np.nan
    rec = tp / (tp + fn) if tp + fn else np.nan
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else np.nan
    tot = w.sum()
    return {"n": len(g), "overall_accuracy": (tp + tn) / tot, "precision": prec, "recall": rec, "f1": f1,
            "tp_share": tp / tot, "fp_share": fp / tot, "fn_share": fn / tot, "tn_share": tn / tot}


def region_weights(g):
    cells = pd.read_csv(PROC / "citrus_cells_1km.csv")
    s03 = load("s03", ROOT / "scripts" / "03_summarize_series.py")
    area = cells.groupby(cells["county"].map(s03.region_of))["citrus_ha"].sum()
    n = g["region"].value_counts()
    return g["region"].map(area / area.sum() / (n / n.sum())).values


def score(args):
    pts = pd.read_csv(PROC / "reference_points.csv")
    lab = pd.read_csv(PROC / "reference_labels.csv")
    rng = np.random.default_rng(9)
    rows = []
    for subset in ("all labels", "high confidence"):
        for year in (2019, 2023):
            ly = lab[(lab["year"] == year) & ((subset == "all labels") | (lab["confidence"] == "H"))]
            g = pts.merge(ly[["point_id", "label"]], on="point_id")
            g = g[g["label"].isin(["C", "G", "B"])].copy()
            g["ref"] = (g["label"] == "C").astype(int)
            g["pred"] = g[f"index_crown_{year}"]
            for region, gg in [("All", g)] + list(g.groupby("region")):
                w = region_weights(gg) if region == "All" else None
                res = prf(gg, "ref", "pred", w)
                bs = []
                for _ in range(1000):
                    ii = rng.integers(0, len(gg), len(gg))
                    b = prf(gg.iloc[ii], "ref", "pred", None if w is None else w[ii])
                    bs.append([b["overall_accuracy"], b["f1"]])
                lo, hi = np.nanpercentile(np.array(bs), [2.5, 97.5], axis=0)
                ww = np.ones(len(gg)) if w is None else w
                res.update({"oa_lo": lo[0], "oa_hi": hi[0], "f1_lo": lo[1], "f1_hi": hi[1],
                            "share_index_crown_on_green_noncrown": float(gg.loc[gg["label"] == "G", "pred"].mean()),
                            "share_index_crown_on_bare": float(gg.loc[gg["label"] == "B", "pred"].mean()),
                            "ref_crown_share": np.average(gg["ref"], weights=ww),
                            "index_crown_share": np.average(gg["pred"], weights=ww),
                            "n_green_noncrown": int((gg["label"] == "G").sum())})
                rows.append({"subset": subset, "year": year, "region": region, **res})
    sc = pd.DataFrame(rows)
    # Paired change 2019 -> 2023 at the points labelled C, G or B in both years.
    l19 = lab[lab["year"] == 2019].set_index("point_id")["label"]
    l23 = lab[lab["year"] == 2023].set_index("point_id")["label"]
    p = pts.assign(l19=pts["point_id"].map(l19), l23=pts["point_id"].map(l23))
    p = p[p["l19"].isin(["C", "G", "B"]) & p["l23"].isin(["C", "G", "B"])].copy()
    p["ref_ch"] = 100 * ((p["l23"] == "C").astype(int) - (p["l19"] == "C").astype(int))
    p["idx_ch"] = 100 * (p["index_crown_2023"] - p["index_crown_2019"])
    p["cell_idx_ch"] = 100 * (p["cell_index_2023"] - p["cell_index_2019"])
    ch = []
    for region, g in [("All", p)] + list(p.groupby("region")):
        w = region_weights(g) if region == "All" else np.ones(len(g))
        g = g.assign(_w=w)
        f = lambda col: (lambda x: np.average(x[col], weights=x["_w"]))
        r_lo, r_hi = boot_ci(g, f("ref_ch"))
        i_lo, i_hi = boot_ci(g, f("idx_ch"))
        g = g.assign(diff=g["idx_ch"] - g["ref_ch"])
        d_lo, d_hi = boot_ci(g, f("diff"))
        ch.append({"region": region, "n": len(g), "ref_change_pp": f("ref_ch")(g), "ref_lo": r_lo,
                   "ref_hi": r_hi, "index_change_pp": f("idx_ch")(g), "idx_lo": i_lo, "idx_hi": i_hi,
                   "index_minus_ref_pp": f("diff")(g), "diff_lo": d_lo, "diff_hi": d_hi,
                   "cell_index_change_pp": f("cell_idx_ch")(g),
                   "transitions": dict(pd.crosstab(g["l19"], g["l23"]).stack())})
    ch = pd.DataFrame(ch)
    # Land use in 2005 (2006 where the 2005 mosaic had no data). N and U points carry n_type:
    # infrastructure (grove roads, ditches, headlands, strips between blocks), other (pasture,
    # forest, cleared or bedded land without trees, buildings) or edge.
    l05 = lab[lab["year"] == 2005].set_index("point_id")
    q = pts.merge(l05[["label", "n_type"]].rename(columns={"label": "l05"}), left_on="point_id",
                  right_index=True)
    q["cls"] = np.where(q["l05"].isin(["M", "Y"]), q["l05"], q["n_type"].fillna("unclear"))
    lu = []
    for region, g in [("All", q)] + list(q.groupby("region")):
        w = region_weights(g) if region == "All" else np.ones(len(g))
        row = {"region": region, "n": len(g)}
        for k, name in (("M", "mature"), ("Y", "young_sparse"), ("infrastructure", "grove_infrastructure"),
                        ("other", "other_land_use"), ("edge", "edge")):
            row[f"{name}_pct"] = 100 * w[(g["cls"] == k).values].sum() / w.sum()
        row["grove_operation_pct"] = row["mature_pct"] + row["young_sparse_pct"] + row["grove_infrastructure_pct"]
        lu.append(row)
    lu = pd.DataFrame(lu)
    sc.to_csv(PROC / "reference_scores.csv", index=False, float_format="%.4f")
    ch.to_csv(PROC / "reference_change.csv", index=False, float_format="%.3f")
    lu.to_csv(PROC / "reference_landuse_2005.csv", index=False, float_format="%.2f")
    pd.set_option("display.width", 250)
    print(sc.round(3).to_string(index=False))
    print(ch.round(2).to_string(index=False))
    print(lu.round(1).to_string(index=False))


if __name__ == "__main__":
    step = sys.argv[1] if len(sys.argv) > 1 else "sample"
    {"sample": sample, "score": score, "resheet": resheet}[step](None)
