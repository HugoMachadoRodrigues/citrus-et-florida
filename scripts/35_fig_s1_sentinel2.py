"""Figure S1: Sentinel-2 winter NDVI of the persistent groves.

(a) Mean December-February NDVI by winter (2016-2026) and region, with 95% bootstrap bands.
    The winter of 2026 (December 2025 - February 2026) lies after the end of the ET record.
(b) Monthly NDVI through the winters of the three NAIP flights (all cells), showing the decline from October-November to January-April.

Reads  data/processed/s2_trajectories.csv, s2_within_winter.csv (script 32)
Writes figures/fig_s1_sentinel2.png and .pdf
"""

import matplotlib.pyplot as plt
import pandas as pd

import figstyle as fs

# Winters of the three NAIP acquisitions (late October 2017; November-December 2019;
# January-March 2023).
WINTERS = {"2017–18 (NAIP Oct 2017)": ["2017-10", "2017-11", "2018-01", "2018-02", "2018-03"],
           "2019–20 (NAIP Nov–Dec 2019)": ["2019-10", "2019-11", "2019-12", "2020-01"],
           "2022–23 (NAIP Jan–Mar 2023)": ["2022-11", "2022-12", "2023-01", "2023-02", "2023-03",
                                           "2023-04"]}
MONTH_POS = {10: 0, 11: 1, 12: 2, 1: 3, 2: 4, 3: 5, 4: 6}


def main():
    fs.setup()
    t = pd.read_csv(fs.PROC / "s2_trajectories.csv")
    w = pd.read_csv(fs.PROC / "s2_within_winter.csv")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(fs.FULL, 2.9),
                                   gridspec_kw=dict(width_ratios=[1.35, 1], wspace=0.62))

    # (a) Winter trajectories.
    ax1.axvspan(2025.5, 2026.5, color=fs.WASH, lw=0, zorder=0)
    ax1.text(2026, 0.735, "after the\nET record", fontsize=7, color=fs.MUTED, ha="center",
             va="top")
    items = []
    for reg, col in [("All", fs.INK)] + list(fs.REGION.items()):
        g = t[t["region"] == reg].sort_values("winter")
        ax1.fill_between(g["winter"], g["lo"], g["hi"], color=col, alpha=0.12, lw=0)
        ax1.plot(g["winter"], g["ndvi"], color=col, lw=1.9 if reg == "All" else 1.3,
                 marker="o", ms=3)
        last = g.iloc[-1]
        items.append((last["ndvi"], "All cells" if reg == "All" else fs.REGION_SHORT[reg], col))
    fs.label_ends(ax1, items, 2026, min_gap=0.024, dx=0.55)
    ax1.set_xlim(2015.6, 2026.4)
    ax1.set_xticks(range(2016, 2027, 2))
    ax1.set_ylim(0.30, 0.76)
    ax1.set_ylabel("Winter NDVI (December–February)")
    ax1.set_xlabel("Winter (year of January)")
    fs.panel(ax1, "a", "Winter greenness", "Median composites, persistent-citrus pixels")

    # (b) Within-winter course, all cells.
    a = w[w["region"] == "All"].set_index("month")["ndvi"]
    for (name, months), col in zip(WINTERS.items(), fs.ORDINAL):
        x = [MONTH_POS[int(m[5:])] for m in months]
        y = [a[m] for m in months]
        ax2.plot(x, y, color=col, lw=1.6, marker="o", ms=3.5, label=name)
    ax2.legend(loc="lower left", fontsize=7.2, handlelength=1.4)
    ax2.set_xticks(range(7))
    ax2.set_xticklabels(["Oct", "Nov", "Dec", "Jan", "Feb", "Mar", "Apr"])
    ax2.set_xlim(-0.3, 6.3)
    ax2.set_ylim(0.44, 0.66)
    ax2.set_ylabel("Monthly NDVI, all cells")
    fs.panel(ax2, "b", "Within-winter course", "All cells, winters of the NAIP flights")
    fs.save(fig, "fig_s1_sentinel2")


if __name__ == "__main__":
    main()
