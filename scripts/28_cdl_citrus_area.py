"""How much of Florida's mapped citrus does the persistent-grove population represent? (first revision)

For every CDL year (2008-2025), the area labelled Citrus (72) or Oranges (212) in Florida is
summed on the 30-m analysis grid over the citrus belt (the box of script 02 within Florida) (the 10-m layers of 2024 and 2025 are sampled at 30 m, as for
the grove mask), together with the
area of the persistent-citrus mask (script 02) statewide and inside the 1698 analysis cells,
and the area of each year's citrus that lies outside the persistent mask (groves that were
not persistent: planted late, removed, abandoned or misclassified).

Step:   EE_PROJECT=<project> python scripts/28_cdl_citrus_area.py
Writes: data/processed/cdl_citrus_area.csv
"""

import importlib.util
import os
from pathlib import Path

import ee
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"


def load_s02():
    spec = importlib.util.spec_from_file_location("s02", ROOT / "scripts" / "02_extract_openet_series.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main():
    """One multi-band sum per tile of 0.4 degrees, in parallel: band c<y> is the area labelled
    citrus in year y, band i<y> the part of it inside the persistent mask, band p the persistent
    mask itself. Small tiles keep every request well inside the interactive time limit."""
    import time
    from concurrent.futures import ThreadPoolExecutor
    s02 = load_s02()
    ee.Initialize(project=os.environ["EE_PROJECT"])
    fl = s02.florida().geometry()
    cells = pd.read_csv(s02.CELLS_CSV)
    persist = s02.persistent_citrus(0.85).unmask(0).eq(1)
    pa = ee.Image.pixelArea().divide(1e4)
    bands = [pa.updateMask(persist).rename("p")]
    years = list(range(2008, 2026))
    for y in years:
        cit = ee.Image(f"USDA/NASS/CDL/{y}").select("cropland").remap([72, 212], [1, 1], 0).eq(1)
        bands += [pa.updateMask(cit).rename(f"c{y}"), pa.updateMask(cit.And(persist)).rename(f"i{y}")]
    img = ee.Image.cat(bands)
    x0, y0, x1, y1 = s02.CITRUS_BELT_BOX
    step = 0.4
    tiles = [(x, y) for x in np.arange(x0, x1, step) for y in np.arange(y0, y1, step)]

    def one(t):
        geom = ee.Geometry.Rectangle([t[0], t[1], min(t[0] + step, x1), min(t[1] + step, y1)]).intersection(fl, 100)
        for k in range(5):
            try:
                return img.reduceRegion(ee.Reducer.sum(), geom, 30, crs=s02.ALBERS,
                                        maxPixels=1e10, tileScale=4).getInfo()
            except Exception as exc:
                if "empty" in str(exc).lower() or k == 4:
                    print("tile", t, "failed:", str(exc)[:120], flush=True)
                    return {}
                time.sleep(20 * (k + 1))

    with ThreadPoolExecutor(6) as ex:
        res = list(ex.map(one, tiles))
    tot = pd.DataFrame([r for r in res if r]).fillna(0).sum()
    print(f"{sum(1 for r in res if r)} of {len(tiles)} tiles; persistent mask in the belt {tot['p']:,.0f} ha", flush=True)
    rows = [{"year": y, "cdl_citrus_ha": tot[f"c{y}"], "cdl_citrus_in_persistent_ha": tot[f"i{y}"],
             "persistent_ha_belt": tot["p"], "persistent_ha_cells": float(cells["citrus_ha"].sum())}
            for y in years]
    d = pd.DataFrame(rows)
    d["share_of_year_citrus_persistent"] = d["cdl_citrus_in_persistent_ha"] / d["cdl_citrus_ha"]
    d["cells_share_of_year_citrus"] = d["persistent_ha_cells"] / d["cdl_citrus_ha"]
    d.to_csv(PROC / "cdl_citrus_area.csv", index=False, float_format="%.1f")
    print(d.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
