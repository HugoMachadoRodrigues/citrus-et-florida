"""Winter greenness of the persistent groves from Sentinel-2, 2016-2026 (first revision).

The NAIP canopy index (script 25) ends with the January-March 2023 flights, while much of the
ET decline occurred in 2024-2025. Sentinel-2 surface reflectance (COPERNICUS/S2_SR_HARMONIZED,
10 m) is independent of the Landsat inputs of OpenET, keeps one sensor design and one
processing chain through the record, and can be composited over the same calendar window
every year, so it extends the canopy record past 2023 without the radiometric and seasonal
differences between NAIP acquisitions.

Composites (median of cloud-free observations; Scene Classification classes 4 vegetation and
5 not-vegetated kept, and cloud probability below 40%):
  * winter y: 1 December of y-1 to the end of February of y, for y = 2016-2026, when grass in
    the row middles is mostly dormant (the season of the NAIP flights used);
  * single months around the NAIP flights (October 2017-November 2017, October 2019-January
    2020, November 2022-April 2023), and January-March of 2018, 2021 and 2022, to measure how
    much grove NDVI changes within a winter in years with and without a flight.

For each cell, the NDVI histogram of the persistent-citrus pixels at 10 m is saved
(fixedHistogram, -0.2 to 1.0, 60 bins), from which the mean NDVI and the share of pixels
above any fixed NDVI value are computed offline.

Step:   EE_PROJECT=<project> python scripts/27_sentinel2_greenness.py
Writes: data/processed/s2_ndvi_hist_cells.csv (cell_id, period, kind, counts)
"""

import importlib.util
import os
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import ee
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
OUT = PROC / "s2_ndvi_hist_cells.csv"
LO, HI, NBINS = -0.2, 1.0, 60
CHUNK = 120
WORKERS = 3
WINTERS = list(range(2016, 2027))
MONTHS = (["2017-10", "2017-11"] + ["2019-10", "2019-11", "2019-12", "2020-01"]
          + ["2022-11", "2022-12", "2023-01", "2023-02", "2023-03", "2023-04"]
          # the same calendar months in years without a NAIP flight, to separate the usual
          # winter course of grove NDVI from the change between acquisitions
          + ["2018-01", "2018-02", "2018-03", "2021-01", "2021-02", "2021-03",
             "2022-01", "2022-02", "2022-03"])


def load_s02():
    spec = importlib.util.spec_from_file_location("s02", ROOT / "scripts" / "02_extract_openet_series.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def s2_ndvi(start, end, box):
    sr = (ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED")
          .filterDate(start, end).filterBounds(box))
    prob = (ee.ImageCollection("COPERNICUS/S2_CLOUD_PROBABILITY")
            .filterDate(start, end).filterBounds(box))
    joined = ee.Join.saveFirst("cp").apply(sr, prob, ee.Filter.equals(
        leftField="system:index", rightField="system:index"))

    def clean(im):
        im = ee.Image(im)
        scl = im.select("SCL")
        ok = scl.eq(4).Or(scl.eq(5))
        cp = ee.Image(im.get("cp")).select("probability")
        ok = ok.And(cp.lt(40))
        return im.normalizedDifference(["B8", "B4"]).rename("nd").updateMask(ok)

    return ee.ImageCollection(joined.map(clean)).median()


def periods():
    out = [(f"winter_{y}", "winter", f"{y - 1}-12-01", f"{y}-03-01") for y in WINTERS]
    for m in MONTHS:
        s = pd.Period(m, "M")
        out.append((f"month_{m}", "month", s.start_time.strftime("%Y-%m-%d"),
                    (s + 1).start_time.strftime("%Y-%m-%d")))
    return out


def run_chunk(s02, mask, box, cells, label, kind, start, end, i):
    nd = s2_ndvi(start, end, box).updateMask(mask)
    fc = s02.cells_fc(cells.iloc[i:i + CHUNK])
    st = nd.reduceRegions(collection=fc, reducer=ee.Reducer.fixedHistogram(LO, HI, NBINS),
                          crs=s02.ALBERS, scale=10, tileScale=16)
    for attempt in range(4):
        try:
            feats = st.map(lambda f: ee.Feature(None, {"cell_id": f.get("cell_id"),
                                                       "hist": f.get("histogram")})).getInfo()
            break
        except Exception as exc:  # transient Earth Engine errors
            if attempt == 3:
                raise
            time.sleep(20 * (attempt + 1))
    recs = []
    for f in feats["features"]:
        p = f["properties"]
        h = p.get("hist")
        if not h:
            continue
        recs.append({"cell_id": int(p["cell_id"]), "period": label, "kind": kind,
                     "counts": ";".join(str(int(round(b[1]))) for b in h)})
    return recs


def main():
    s02 = load_s02()
    ee.Initialize(project=os.environ["EE_PROJECT"])
    cells = pd.read_csv(s02.CELLS_CSV)
    mask = s02.persistent_citrus(0.85)
    box = ee.Geometry.Rectangle(s02.CITRUS_BELT_BOX)
    done = pd.read_csv(OUT) if OUT.exists() else pd.DataFrame(columns=["cell_id", "period", "kind", "counts"])
    jobs = []
    for label, kind, start, end in periods():
        have = set(done.loc[done["period"] == label, "cell_id"])
        todo = cells[~cells["cell_id"].isin(have)].reset_index(drop=True)
        for i in range(0, len(todo), CHUNK):
            jobs.append((todo, label, kind, start, end, i))
    print(f"{len(jobs)} chunks to run", flush=True)
    rows = [done]
    with ThreadPoolExecutor(WORKERS) as ex:
        futs = {ex.submit(run_chunk, s02, mask, box, *j): j for j in jobs}
        for n, fut in enumerate(as_completed(futs), 1):
            j = futs[fut]
            try:
                rows.append(pd.DataFrame(fut.result()))
            except Exception as exc:
                print(f"failed {j[1]} chunk {j[5]}: {exc}", flush=True)
                continue
            if n % 10 == 0 or n == len(jobs):
                pd.concat(rows, ignore_index=True).to_csv(OUT, index=False)
                print(f"{n}/{len(jobs)} chunks ({j[1]})", flush=True)
    d = pd.concat(rows, ignore_index=True)
    d.to_csv(OUT, index=False)
    edges = np.linspace(LO, HI, NBINS + 1)
    mids = (edges[:-1] + edges[1:]) / 2
    H = np.vstack(d["counts"].str.split(";").map(lambda x: np.array(x, float)).values)
    d["mean_ndvi"] = (H * mids).sum(1) / H.sum(1)
    print(d.groupby("period")["mean_ndvi"].describe().round(3).to_string())


if __name__ == "__main__":
    main()
