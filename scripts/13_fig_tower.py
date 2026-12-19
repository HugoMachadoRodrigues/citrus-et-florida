"""Figure 3: OpenET against the USGS citrus ET tower near Arcadia (May 2004 - July 2010).

(a) Monthly ET: tower, OpenET ensemble, the six models (thin) and their range.
(b) Monthly OpenET against tower ET with the 1:1 line (ensemble and models).
(c) Bias of each May-April year, ensemble and models.
(d) Change in annual ET from 2004-2006 to 2008-2010 (two May-April years each), tower and
    each product.

Reads  data/processed/tower_monthly.csv, tower_metrics.csv, tower_bias_by_year.csv,
       tower_change.csv (script 12)
Writes figures/fig_tower_validation.png and .pdf
"""

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import figstyle as fs

NAMES = {"ensemble": "Ensemble", "disalexi": "DisALEXI", "eemetric": "eeMETRIC",
         "geesebal": "geeSEBAL", "ptjpl": "PT-JPL", "sims": "SIMS", "ssebop": "SSEBop"}
OPENET, BAND, MODEL = "#2a78d6", "#dbe8f8", "#9ec5f4"
FULL_WINDOW = "May 2004-Jul 2010"


def main():
    fs.setup()
    d = pd.read_csv(fs.PROC / "tower_monthly.csv")
    met = pd.read_csv(fs.PROC / "tower_metrics.csv")
    met = met[met["window"] == FULL_WINDOW].set_index("model")
    by = pd.read_csv(fs.PROC / "tower_bias_by_year.csv")
    ch = pd.read_csv(fs.PROC / "tower_change.csv").set_index("model")
    d["t"] = pd.to_datetime(dict(year=d["year"], month=d["month"], day=15))
    ens = d[d["model"] == "ensemble"].sort_values("t")
    mods = d[d["model"] != "ensemble"]
    rng = mods.groupby("t")["et_mm"].agg(["min", "max"])

    fig = plt.figure(figsize=(fs.FULL, 5.0))
    gs = fig.add_gridspec(2, 3, height_ratios=[1.05, 1], hspace=0.55, wspace=0.48)
    ax1 = fig.add_subplot(gs[0, :])
    ax2, ax3, ax4 = (fig.add_subplot(gs[1, i]) for i in range(3))

    # (a) Time series.
    ax1.axvspan(pd.Timestamp("2004-08-13"), pd.Timestamp("2004-09-27"), color=fs.WASH, lw=0)
    ax1.axvspan(pd.Timestamp("2005-10-20"), pd.Timestamp("2005-10-31"), color=fs.WASH, lw=0)
    ax1.text(pd.Timestamp("2004-09-05"), 236, "2004\nhurricanes", fontsize=7, color=fs.MUTED,
             ha="center", va="top")
    ax1.axvline(pd.Timestamp("2005-08-15"), color=fs.MUTED, lw=0.8, ls=(0, (2, 2)))
    ax1.text(pd.Timestamp("2005-08-25"), 236, "HLB confirmed\nin Florida", fontsize=7,
             color=fs.MUTED, ha="left", va="top")
    ax1.fill_between(rng.index, rng["min"], rng["max"], color=BAND, lw=0, zorder=1)
    for m, g in mods.groupby("model"):
        g = g.sort_values("t")
        ax1.plot(g["t"], g["et_mm"], color=MODEL, lw=0.5, zorder=2)
    ax1.plot(ens["t"], ens["et_mm"], color=OPENET, lw=1.6, zorder=4)
    ax1.plot(ens["t"], ens["tower_mm"], color=fs.INK, lw=1.6, zorder=5)
    last = ens.iloc[-1]
    ax1.text(last["t"] + pd.Timedelta(days=25), last["et_mm"] + 8, "OpenET ensemble",
             fontsize=7.5, color=OPENET, va="center")
    ax1.text(last["t"] + pd.Timedelta(days=25), last["tower_mm"] - 10, "Tower", fontsize=7.5,
             color=fs.INK, va="center")
    ax1.text(last["t"] + pd.Timedelta(days=25), 62, "band: range\nof the six\nmodels", fontsize=7,
             color=fs.MUTED, va="center")
    ax1.set_xlim(pd.Timestamp("2004-04-01"), pd.Timestamp("2011-05-01"))
    ax1.spines["bottom"].set_bounds(mdates.date2num(pd.Timestamp("2004-04-01")),
                                    mdates.date2num(pd.Timestamp("2010-08-31")))
    ax1.set_ylim(15, 240)
    ax1.set_xticks([pd.Timestamp(f"{y}-01-01") for y in range(2005, 2011)])
    ax1.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax1.set_ylabel("ET (mm month$^{-1}$)")
    e = met.loc["ensemble"]
    fs.panel(ax1, "a", "Monthly ET, flatwoods orange grove",
             f"ensemble, {int(e.months)} months: bias {e.bias_pct:+.1f}%, MAE {e.mae_mm_month:.1f} and "
             f"RMSE {e.rmse_mm_month:.1f} mm month$^{{-1}}$, r = {e.r:.2f}, KGE = {e.kge:.2f}")

    # (b) Scatter against the 1:1 line.
    lim = (15, 240)
    ax2.plot(lim, lim, color=fs.AXIS, lw=0.9, zorder=1)
    ax2.text(225, 205, "1:1", fontsize=7, color=fs.MUTED, ha="center", va="top")
    ax2.scatter(mods["tower_mm"], mods["et_mm"], s=5, color=MODEL, lw=0, zorder=2)
    ax2.scatter(ens["tower_mm"], ens["et_mm"], s=12, color=OPENET, ec="white", lw=0.4, zorder=3)
    ax2.text(0.04, 0.97, f"ensemble\nα = {e.alpha:.2f} (variability)\nβ = {e.beta:.2f} (mean)",
             transform=ax2.transAxes, fontsize=7, color=fs.INK, va="top")
    ax2.set_xlim(lim)
    ax2.set_ylim(lim)
    ax2.grid(axis="x", color=fs.GRID, lw=0.6)
    ax2.set_xlabel("Tower ET (mm month$^{-1}$)")
    ax2.set_ylabel("OpenET ET (mm month$^{-1}$)")
    fs.panel(ax2, "b", "Agreement by month")

    # (c) Bias by May-April year.
    by["x"] = by["year_may_apr"].str[:4].astype(int)
    mb = by[by["model"] != "ensemble"].groupby("x")["bias_pct"].agg(["min", "max"])
    ax3.fill_between(mb.index, mb["min"], mb["max"], color=BAND, lw=0)
    eb = by[by["model"] == "ensemble"].sort_values("x")
    ax3.plot(eb["x"], eb["bias_pct"], color=OPENET, lw=1.6, marker="o", ms=3.5, mec="white", mew=0.5)
    ax3.axhline(0, color=fs.AXIS, lw=0.8)
    ax3.set_xticks(eb["x"])
    ax3.set_xticklabels([f"{x}–{str(x + 1)[2:]}" for x in eb["x"]], rotation=45, ha="right")
    ax3.set_ylabel("Bias of annual total (%)")
    fs.panel(ax3, "c", "Bias by May–April year")

    # (d) Change from 2004-06 to 2008-10.
    order = ["tower"] + ch.sort_values("dln_openet").index.tolist()
    ys = np.arange(len(order))[::-1]
    ax4.axvline(ch["dln_tower"].iloc[0], color=fs.INK, lw=0.9, ls=(0, (2, 2)))
    ax4.axvline(0, color=fs.AXIS, lw=0.8)
    for y, m in zip(ys, order):
        if m == "tower":
            ax4.scatter(ch["dln_tower"].iloc[0], y, s=30, marker="s", color=fs.INK, zorder=3)
            continue
        ax4.scatter(ch.loc[m, "dln_openet"], y, s=30 if m == "ensemble" else 20,
                    color=OPENET if m == "ensemble" else MODEL, ec=fs.INK if m == "ensemble" else "white",
                    lw=0.6, zorder=3)
    ax4.set_yticks(ys)
    ax4.set_yticklabels(["Tower"] + [NAMES[m] for m in order[1:]])
    ax4.grid(axis="x", color=fs.GRID, lw=0.6)
    ax4.grid(axis="y", visible=False)
    ax4.set_xlabel("Change in annual ET (100 × Δln)")
    fs.panel(ax4, "d", "2004–06 to 2008–10")
    fs.save(fig, "fig_tower_validation")


if __name__ == "__main__":
    main()
