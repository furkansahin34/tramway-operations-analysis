from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

ROOT = Path(__file__).resolve().parent
PROC = ROOT / "data" / "processed"
FIG = ROOT / "figures"
OUT = ROOT / "outputs"
YEARS = [2022, 2023, 2024, 2025]

# reference palette: categorical slots 1-4 in fixed order (one per year), blue sequential ramp
YEAR_COLORS = dict(zip(YEARS, ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]))
BLUE_RAMP = ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]
BLUE = "#2a78d6"
INK, INK2, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
WEEKDAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]

# Turkish public holidays (full days). Religious holidays move ~11 days earlier each year.
FIXED = {"01-01": "New Year", "04-23": "23 Nisan", "05-01": "1 Mayıs", "05-19": "19 Mayıs",
         "07-15": "15 Temmuz", "08-30": "30 Ağustos", "10-29": "29 Ekim"}
RELIGIOUS = {
    "Ramazan Bayramı": {2022: ("05-02", 3), 2023: ("04-21", 3), 2024: ("04-10", 3), 2025: ("03-30", 3)},
    "Kurban Bayramı": {2022: ("07-09", 4), 2023: ("06-28", 4), 2024: ("06-16", 4), 2025: ("06-06", 4)},
}

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.edgecolor": GRID, "axes.labelcolor": INK2, "axes.titlecolor": INK,
    "axes.titlesize": 11, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "xtick.color": INK2, "ytick.color": INK2, "font.size": 9,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "axes.grid.axis": "y", "axes.axisbelow": True,
    "grid.color": GRID, "grid.linewidth": 0.8,
})


def thousands(x, _=None):
    return f"{x / 1e3:,.0f}k"


def holiday_calendar():
    rows = []
    for year in YEARS:
        for md, name in FIXED.items():
            rows.append((pd.Timestamp(f"{year}-{md}"), name))
        for name, by_year in RELIGIOUS.items():
            start, n = by_year[year]
            for i in range(n):
                rows.append((pd.Timestamp(f"{year}-{start}") + pd.Timedelta(days=i), name))
    cal = pd.DataFrame(rows, columns=["date", "holiday"])
    # a fixed holiday falling inside a bayram counts as the bayram
    return cal.drop_duplicates("date", keep="last").sort_values("date").reset_index(drop=True)


def load():
    daily = pd.read_csv(PROC / "t4_daily.csv", parse_dates=["date"])
    daily = daily[daily.date.dt.year.isin(YEARS)].copy()
    daily["year"], daily["month"] = daily.date.dt.year, daily.date.dt.month
    daily = daily.merge(holiday_calendar(), on="date", how="left")
    trips = pd.read_csv(PROC / "trips_yearly.csv").query("line_code == 'T4'")
    days_in_year = daily.groupby("year").date.nunique()
    trips_per_day = trips.set_index("year").trips / days_in_year
    return daily, trips_per_day.dropna()


def monthly_profile(daily, trips_per_day):
    m = daily.groupby(["year", "month"]).agg(riders_per_day=("passage_cnt", "mean")).reset_index()
    m["seasonal_index"] = 100 * m.riders_per_day / m.groupby("year").riders_per_day.transform("mean")
    m["trips_per_day_yearly_avg"] = m.year.map(trips_per_day)
    m["est_riders_per_trip"] = m.riders_per_day / m.trips_per_day_yearly_avg
    return m


def weekday_profile(daily):
    normal = daily[daily.holiday.isna()]
    w = normal.groupby(["year", "weekday"]).passage_cnt.mean().unstack()[WEEKDAYS]
    return w


def holiday_effect(daily):
    """Each holiday day vs. the median of the same weekday in the 4 weeks before and after."""
    normal = daily[daily.holiday.isna()].set_index("date").passage_cnt
    rows = []
    for _, h in daily[daily.holiday.notna()].iterrows():
        same_wd = [h.date + pd.Timedelta(weeks=k) for k in range(-4, 5) if k]
        base = normal.reindex(same_wd).median()
        rows.append({"date": h.date.date(), "weekday": h.weekday, "holiday": h.holiday,
                     "riders": h.passage_cnt, "normal_same_weekday": round(base),
                     "pct_vs_normal": round(100 * (h.passage_cnt / base - 1), 1)})
    return pd.DataFrame(rows)


def fig_seasonal(m):
    fig, ax = plt.subplots(figsize=(9, 4))
    for year in YEARS:
        d = m[m.year == year]
        ax.plot(d.month, d.riders_per_day, color=YEAR_COLORS[year], lw=2, marker="o", ms=4,
                label=str(year))
    ax.set_xticks(range(1, 13), MONTHS)
    ax.yaxis.set_major_formatter(thousands)
    ax.set_ylim(bottom=100_000)
    ax.axvspan(6.5, 8.5, color=GRID, alpha=0.5, lw=0, zorder=0)
    ax.annotate("school holidays", (7.5, ax.get_ylim()[1]), xytext=(0, -12),
                textcoords="offset points", ha="center", fontsize=8, color=INK2)
    ax.set_title("T4 riders per day, by month")
    ax.set_ylabel("Riders per day (card taps)")
    ax.legend(frameon=False, ncol=4, loc="lower left")
    fig.tight_layout()
    fig.savefig(FIG / "05_seasonal_profile.png", dpi=160)
    plt.close(fig)


def fig_weekday(w):
    avg = w.mean()
    fig, ax = plt.subplots(figsize=(8, 3.6))
    bars = ax.bar(range(7), avg.values, width=0.62, color=BLUE)
    for b in bars[5:]:
        b.set_alpha(0.55)
    weekday_mean = avg.iloc[:5].mean()
    for i, v in enumerate(avg.values):
        ax.annotate(f"{v / 1e3:,.0f}k\n{100 * v / weekday_mean:.0f}%", (i, v), xytext=(0, 3),
                    textcoords="offset points", ha="center", fontsize=8, color=INK)
    ax.set_xticks(range(7), [d[:3] for d in WEEKDAYS])
    ax.yaxis.set_major_formatter(thousands)
    ax.set_ylim(0, avg.max() * 1.22)
    ax.set_title("T4 riders per day by weekday, 2022–2025 average (holidays excluded)")
    ax.set_xlabel("% = share of an average Mon–Fri day")
    fig.tight_layout()
    fig.savefig(FIG / "06_weekday_profile.png", dpi=160)
    plt.close(fig)


def fig_heatmap(m):
    grid = m.pivot(index="year", columns="month", values="est_riders_per_trip")
    cmap = LinearSegmentedColormap.from_list("blue", BLUE_RAMP)
    fig, ax = plt.subplots(figsize=(10, 3.2))
    im = ax.imshow(grid.values, cmap=cmap, aspect="auto")
    lo, hi = grid.values.min(), grid.values.max()
    for (r, c), v in pd.DataFrame(grid.values).stack().items():
        dark = (v - lo) / (hi - lo) > 0.55
        ax.text(c, r, f"{v:.0f}", ha="center", va="center", fontsize=8,
                color="#ffffff" if dark else INK)
    ax.set_xticks(range(12), MONTHS)
    ax.set_yticks(range(len(grid)), grid.index)
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.tick_params(length=0)
    # thin surface-colored gaps between cells
    ax.set_xticks([x - 0.5 for x in range(1, 12)], minor=True)
    ax.set_yticks([y - 0.5 for y in range(1, len(grid))], minor=True)
    ax.grid(which="minor", color=SURFACE, linewidth=2)
    ax.tick_params(which="minor", length=0)
    cb = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.01)
    cb.outline.set_visible(False)
    cb.ax.tick_params(labelsize=8, colors=INK2)
    ax.set_title("Estimated T4 riders per trip (assumes the same number of trips every day)")
    fig.tight_layout()
    fig.savefig(FIG / "07_riders_per_trip_heatmap.png", dpi=160)
    plt.close(fig)


def fig_holidays(h):
    by = (h.groupby("holiday").pct_vs_normal.agg(["mean", "count"])
          .sort_values("mean"))
    fig, ax = plt.subplots(figsize=(8, 3.8))
    ax.barh(range(len(by)), by["mean"], height=0.6, color=BLUE)
    for i, (v, n) in enumerate(zip(by["mean"], by["count"])):
        ax.annotate(f"{v:+.0f}%", (v, i), xytext=(-4 if v < 0 else 4, 0),
                    textcoords="offset points", va="center",
                    ha="right" if v < 0 else "left", fontsize=8, color=INK)
    ax.set_yticks(range(len(by)), [f"{name}  ({n} days)" for name, n in zip(by.index, by["count"])])
    ax.axvline(0, color=INK2, lw=0.8)
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", visible=True)
    ax.set_xlim(by["mean"].min() * 1.25, max(by["mean"].max(), 0) * 1.25)
    ax.xaxis.set_major_formatter(lambda x, _=None: f"{x:+.0f}%" if x else "0")
    ax.set_title("Holiday ridership vs. a normal day of the same weekday, 2022–2025")
    fig.tight_layout()
    fig.savefig(FIG / "08_holiday_effect.png", dpi=160)
    plt.close(fig)
    return by


def main():
    FIG.mkdir(exist_ok=True)
    OUT.mkdir(exist_ok=True)
    daily, trips_per_day = load()

    m = monthly_profile(daily, trips_per_day)
    w = weekday_profile(daily)
    h = holiday_effect(daily)
    m.round(2).to_csv(OUT / "monthly_profile.csv", index=False)
    w.round(0).to_csv(OUT / "weekday_profile.csv")
    h.to_csv(OUT / "holiday_effect.csv", index=False)

    fig_seasonal(m)
    fig_weekday(w)
    fig_heatmap(m)
    by = fig_holidays(h)

    pd.set_option("display.width", 160)
    print("Seasonal index (year average = 100):")
    print(m.pivot(index="year", columns="month", values="seasonal_index").round(0).to_string())
    print("\nEstimated riders per trip:")
    print(m.pivot(index="year", columns="month", values="est_riders_per_trip").round(0).to_string())
    print("\nWeekday riders/day (holidays excluded):")
    print(w.round(-2).to_string())
    print("\nHoliday effect (% vs normal same weekday):")
    print(by.round(1).to_string())


if __name__ == "__main__":
    main()
