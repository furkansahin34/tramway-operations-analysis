from math import cos, radians
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parent
PROC = ROOT / "data" / "processed"
FIG = ROOT / "figures"
OUT = ROOT / "outputs"
YEARS = [2021, 2022, 2023, 2024, 2025]

# station codes in line order, Topkapı -> Mescid-i Selam (matches sorting by latitude)
LINE_ORDER = ["TPI-HBL", "FKP-FKP", "VAT-HBL", "EDK-EDK", "SHT-SHT", "DMR-DMR", "TPC-TPC",
              "RMI-RMI", "BRC-BRC", "SML-SML", "CKR-CKR", "ALF-ALF", "TSH-TSH", "KRM-KRM",
              "MRS-MRS", "CMH-CMH", "BTB-BTB", "HCS-HCS", "YNM-YNM", "SCF-SCF", "CBC-CBC",
              "MSL-MSL"]

BLUE, ORANGE = "#2a78d6", "#eb6834"
INK, INK2, GRID, SURFACE, MUTED = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb", "#a3a29c"

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.edgecolor": GRID, "axes.labelcolor": INK2, "axes.titlecolor": INK,
    "axes.titlesize": 11, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "xtick.color": INK2, "ytick.color": INK2, "font.size": 9,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "axes.axisbelow": True, "grid.color": GRID, "grid.linewidth": 0.8,
})


def thousands(x, _=None):
    if abs(x) < 1e3:
        return f"{x:,.0f}"
    return f"{x / 1e3:,.0f}k" if abs(x) >= 1e4 or x % 1000 == 0 else f"{x / 1e3:,.1f}k"


def load():
    s = pd.read_csv(PROC / "t4_station_monthly.csv").dropna(subset=["station_number"])
    names = s.groupby("station_number").station_name.first()
    coords = s.dropna(subset=["longitude"]).groupby("station_number")[["longitude", "latitude"]].first()
    days = pd.read_csv(PROC / "t4_daily.csv", parse_dates=["date"]).date.dt.year.value_counts()
    return s, names, coords, days


def station_yearly(s, names, coords, days):
    y = s.groupby(["station_number", "year"]).passage_cnt.sum().unstack()[YEARS]
    per_day = y.div(days.reindex(YEARS), axis=1)
    t = pd.DataFrame(index=pd.Index(LINE_ORDER, name="station_number"))
    t["order"] = range(1, len(LINE_ORDER) + 1)
    t["station_name"] = names
    t = t.join(coords)
    for yr in YEARS:
        t[f"riders_per_day_{yr}"] = per_day[yr].round(0)
    t["share_2025_pct"] = 100 * per_day[2025] / per_day[2025].sum()
    t["chg_2022_2025_pct"] = 100 * (per_day[2025] / per_day[2022] - 1)
    t["chg_2024_2025_pct"] = 100 * (per_day[2025] / per_day[2024] - 1)
    t["chg_2024_2025_riders_per_day"] = per_day[2025] - per_day[2024]
    total_drop = t.chg_2024_2025_riders_per_day.sum()
    t["share_of_2025_decline_pct"] = 100 * t.chg_2024_2025_riders_per_day / total_drop
    return t


def fig_profile(t):
    fig, ax = plt.subplots(figsize=(8, 6.4))
    y = range(len(t))
    ax.barh(y, t.riders_per_day_2025, height=0.62, color=BLUE, label="2025")
    ax.scatter(t.riders_per_day_2022, y, s=36, color=INK, zorder=3, label="2022",
               edgecolor=SURFACE, linewidth=1.5)
    for i, v in enumerate(t.riders_per_day_2025):
        ax.annotate(thousands(v), (max(v, t.riders_per_day_2022.iloc[i]), i), xytext=(6, 0),
                    textcoords="offset points", va="center", fontsize=8, color=INK)
    ax.set_yticks(list(y), t.station_name)
    ax.invert_yaxis()
    ax.xaxis.set_major_locator(plt.MultipleLocator(5000))
    ax.xaxis.set_major_formatter(thousands)
    ax.grid(axis="y", visible=False)
    ax.set_xlim(0, t[["riders_per_day_2022", "riders_per_day_2025"]].max().max() * 1.15)
    ax.set_title("Boardings per day at each T4 station, in line order")
    ax.set_xlabel("Card taps per day (boardings only — exits are not recorded)")
    ax.legend(frameon=False, loc="lower right")
    fig.tight_layout()
    fig.savefig(FIG / "09_station_profile.png", dpi=160)
    plt.close(fig)


def fig_change(t):
    d = t.sort_values("chg_2024_2025_riders_per_day")
    total = t.chg_2024_2025_riders_per_day.sum()
    fig, ax = plt.subplots(figsize=(8, 6.4))
    y = range(len(d))
    ax.barh(y, d.chg_2024_2025_riders_per_day, height=0.62, color=BLUE)
    for i, (v, p) in enumerate(zip(d.chg_2024_2025_riders_per_day, d.chg_2024_2025_pct)):
        ax.annotate(f"{v:+,.0f}  ({p:+.0f}%)", (v, i), xytext=(-5 if v < 0 else 5, 0),
                    textcoords="offset points", va="center",
                    ha="right" if v < 0 else "left", fontsize=8, color=INK)
    ax.set_yticks(list(y), d.station_name)
    ax.invert_yaxis()
    ax.axvline(0, color=INK2, lw=0.8)
    ax.grid(axis="y", visible=False)
    lo = d.chg_2024_2025_riders_per_day.min()
    ax.set_xlim(lo * 1.45, max(d.chg_2024_2025_riders_per_day.max(), 0) + abs(lo) * 0.15)
    ax.xaxis.set_major_formatter(lambda x, _=None: f"{x:+,.0f}" if x else "0")
    ax.set_title(f"Change in boardings per day, 2024 → 2025  (whole line: {total:+,.0f})")
    ax.set_xlabel("Boardings per day")
    fig.tight_layout()
    fig.savefig(FIG / "10_station_change_2024_2025.png", dpi=160)
    plt.close(fig)


def fig_map(t):
    fig, ax = plt.subplots(figsize=(6.4, 8))
    ax.plot(t.longitude, t.latitude, color=MUTED, lw=2, zorder=1)
    size = 900 * t.riders_per_day_2025 / t.riders_per_day_2025.max()
    ax.scatter(t.longitude, t.latitude, s=size, color=BLUE, alpha=0.85,
               edgecolor=SURFACE, linewidth=1.5, zorder=2)
    nudge = {"SML-SML": 5, "BRC-BRC": -5, "TPI-HBL": -6, "FKP-FKP": 12}  # points, avoids overlaps
    left = {"FKP-FKP"}  # labelled on the left: no room between Vatan and Topkapı
    for code, r in t.iterrows():
        ax.annotate(f"{r.station_name}  {thousands(r.riders_per_day_2025)}",
                    (r.longitude, r.latitude), xytext=(-12 if code in left else 14, nudge.get(code, 0)),
                    ha="right" if code in left else "left", textcoords="offset points",
                    va="center", fontsize=7.5, color=INK)
    ax.set_aspect(1 / cos(radians(t.latitude.mean())))  # keep real-world proportions
    ax.set_xlim(t.longitude.min() - 0.006, t.longitude.max() + 0.03)
    ax.grid(False)
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.set_title("T4 stations, circle size = boardings per day in 2025")
    fig.tight_layout()
    fig.savefig(FIG / "11_station_map.png", dpi=160)
    plt.close(fig)


def fig_bastabya(s, names):
    d = s[s.station_number.isin(["BTB-BTB", "CMH-CMH"]) & s.year.between(2022, 2024)].copy()
    d["t"] = pd.to_datetime(dict(year=d.year, month=d.month, day=1))
    d["per_day"] = d.passage_cnt / d.t.dt.days_in_month
    fig, ax = plt.subplots(figsize=(9, 3.6))
    for code, color in [("BTB-BTB", BLUE), ("CMH-CMH", ORANGE)]:
        g = d[d.station_number == code].set_index("t").per_day
        g = g.reindex(pd.date_range("2022-01-01", "2024-12-01", freq="MS"), fill_value=0)
        ax.plot(g.index, g.values, color=color, lw=2, marker="o", ms=3, label=names[code])
    ax.axvspan(pd.Timestamp("2023-03-01"), pd.Timestamp("2023-06-30"), color=GRID, alpha=0.6, lw=0)
    ax.yaxis.set_major_formatter(thousands)
    ax.set_title("Baştabya closed in spring 2023 — part of its riders boarded at Cumhuriyet, the next stop")
    ax.set_ylabel("Boardings per day")
    ax.legend(frameon=False, loc="center right", ncol=2)
    fig.tight_layout()
    fig.savefig(FIG / "12_bastabya_closure_2023.png", dpi=160)
    plt.close(fig)


def main():
    FIG.mkdir(exist_ok=True)
    OUT.mkdir(exist_ok=True)
    s, names, coords, days = load()
    t = station_yearly(s, names, coords, days)
    t.round(2).to_csv(OUT / "station_yearly.csv")

    fig_profile(t)
    fig_change(t)
    fig_map(t)
    fig_bastabya(s, names)

    pd.set_option("display.width", 160)
    cols = ["station_name", "riders_per_day_2022", "riders_per_day_2025", "share_2025_pct",
            "chg_2022_2025_pct", "chg_2024_2025_pct", "share_of_2025_decline_pct"]
    print(t[cols].round(1).to_string())
    top5 = t.share_2025_pct.nlargest(5)
    print(f"\nTop 5 stations = {top5.sum():.1f}% of boardings: "
          + ", ".join(t.loc[top5.index, "station_name"]))
    half = len(t) // 2
    south, north = t.iloc[:half], t.iloc[half:]
    for label, part in [("Topkapı half", south), ("Mescid-i Selam half", north)]:
        a, b = part.riders_per_day_2022.sum(), part.riders_per_day_2025.sum()
        print(f"{label}: {a:,.0f} -> {b:,.0f} per day ({100 * (b / a - 1):+.1f}%)")


if __name__ == "__main__":
    main()
