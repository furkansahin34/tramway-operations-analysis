from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parent
PROC = ROOT / "data" / "processed"
FIG = ROOT / "figures"
OUT = ROOT / "outputs"

# reference palette, fixed slot order: one color per line, never reassigned
COLORS = {"T4": "#2a78d6", "T1": "#eb6834", "M1": "#1baf7a", "T5": "#eda100"}
INK, INK2, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
LINE_ORDER = ["T4", "T1", "M1", "T5"]
# T5 opened in 2021 and is still growing (riders per trip x3 since 2022), so it would
# swamp the comparison charts; it stays in the CSV and printed tables only.
CHART_LINES = ["T4", "T1", "M1"]
BASE_YEAR = 2022  # 2021 is COVID-hit, so it is not used as the base

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.edgecolor": GRID, "axes.labelcolor": INK2, "axes.titlecolor": INK,
    "axes.titlesize": 11, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "xtick.color": INK2, "ytick.color": INK2, "font.size": 9,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "axes.axisbelow": True, "axes.grid.axis": "y", "grid.color": GRID, "grid.linewidth": 0.8,
})


def thousands(x, _=None):
    return f"{x / 1e3:,.0f}k" if abs(x) >= 1e3 else f"{x:,.0f}"


def yearly_table():
    lines = pd.read_csv(PROC / "lines_yearly.csv")
    lines["riders_per_day"] = lines.passage_cnt / lines.days
    lines["trips_per_day"] = lines.trips / lines.days
    lines["riders_per_trip"] = lines.passage_cnt / lines.trips
    lines["passengers_per_trip"] = lines.passenger_cnt / lines.trips
    base = lines[lines.year == BASE_YEAR].set_index("line_code")
    for col in ["passage_cnt", "trips", "riders_per_trip"]:
        lines[f"{col}_idx"] = 100 * lines[col] / lines.line_code.map(base[col])
    return lines


def fig_tap_fix():
    m = pd.read_csv(PROC / "t4_monthly.csv")
    m["t"] = pd.to_datetime(dict(year=m.year, month=m.month, day=1))
    fig, ax = plt.subplots(figsize=(9, 3.6))
    ax.plot(m.t, m.passage_cnt_raw / m.days, color="#a3a29c", lw=1.5, ls="--",
            label="Taps as published")
    ax.plot(m.t, m.passage_cnt / m.days, color=COLORS["T4"], lw=2, label="Taps after fix")
    ax.yaxis.set_major_formatter(thousands)
    ax.set_title("T4 card taps per day, by month — the 2022 error and the fix")
    ax.set_ylabel("Taps per day")
    ax.legend(frameon=False, loc="upper right")
    fig.tight_layout()
    fig.savefig(FIG / "01_t4_monthly_taps_fix.png", dpi=160)
    plt.close(fig)


def fig_t4_panels(t4):
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.4), sharex=True)
    panels = [("riders_per_day", "Riders per day", thousands),
              ("trips_per_day", "Trips per day", lambda x, _=None: f"{x:,.0f}"),
              ("riders_per_trip", "Riders per trip", lambda x, _=None: f"{x:,.0f}")]
    for ax, (col, title, fmt) in zip(axes, panels):
        bars = ax.bar(t4.year, t4[col], width=0.6, color=COLORS["T4"])
        bars[0].set_alpha(0.45)  # 2021 = COVID year
        ax.set_title(title)
        ax.yaxis.set_major_formatter(fmt)
        for x, y in zip(t4.year, t4[col]):
            ax.annotate(fmt(y), (x, y), xytext=(0, 3), textcoords="offset points",
                        ha="center", fontsize=8, color=INK)
        ax.set_ylim(0, t4[col].max() * 1.15)
        ax.set_xticks(t4.year)
    fig.suptitle("T4 Topkapı – Mescid-i Selam, yearly (2021 lighter: COVID year)",
                 x=0.01, ha="left", fontsize=12, fontweight="bold", color=INK)
    fig.tight_layout()
    fig.savefig(FIG / "02_t4_yearly_panels.png", dpi=160)
    plt.close(fig)


def fig_lines_index(lines):
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.axhline(100, color=INK2, lw=0.8)
    ends = []
    for code in CHART_LINES:
        d = lines[lines.line_code == code]
        lw = 2.5 if code == "T4" else 1.6
        ax.plot(d.year, d.riders_per_trip_idx, color=COLORS[code], lw=lw, marker="o",
                ms=5, label=code, zorder=3 if code == "T4" else 2)
        ends.append((d.riders_per_trip_idx.iloc[-1], code, d.year.iloc[-1]))
    # end labels, nudged apart so they never overlap
    ends.sort()
    placed = []
    for val, code, year in ends:
        y = max(val, placed[-1] + 2.2) if placed else val
        placed.append(y)
        ax.annotate(f"{code}  {val:.0f}", (year, val), xytext=(year + 0.08, y),
                    textcoords="data", va="center", fontsize=8, color=INK)
    ax.set_xticks(sorted(lines.year.unique()))
    ax.set_xlim(right=lines.year.max() + 0.5)
    ax.set_title(f"Riders per trip, indexed to {BASE_YEAR} = 100  (T5 left out: new, fast-growing line)")
    ax.set_ylabel("Index")
    ax.legend(frameon=False, ncol=4, loc="upper left")
    fig.tight_layout()
    fig.savefig(FIG / "03_lines_riders_per_trip.png", dpi=160)
    plt.close(fig)


def fig_change(lines, start=BASE_YEAR, end=2025):
    a = lines[lines.year == start].set_index("line_code")
    b = lines[lines.year == end].set_index("line_code")
    chg = pd.DataFrame({
        "Ridership": 100 * (b.passage_cnt / a.passage_cnt - 1),
        "Trips": 100 * (b.trips / a.trips - 1),
    }).loc[CHART_LINES]
    fig, ax = plt.subplots(figsize=(8, 3))
    y = range(len(chg))
    h = 0.36
    ax.barh([i - h / 2 - 0.01 for i in y], chg.Ridership, height=h, color=INK, label="Ridership")
    ax.barh([i + h / 2 + 0.01 for i in y], chg.Trips, height=h, color="#a3a29c", label="Trips")
    for i, (r, t) in enumerate(zip(chg.Ridership, chg.Trips)):
        for val, off in [(r, -h / 2), (t, h / 2)]:
            ax.annotate(f"{val:+.0f}%", (val, i + off), xytext=(4 if val >= 0 else -4, 0),
                        textcoords="offset points", va="center",
                        ha="left" if val >= 0 else "right", fontsize=8, color=INK)
    ax.set_yticks(list(y), chg.index)
    ax.invert_yaxis()
    ax.axvline(0, color=INK2, lw=0.8)
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", visible=True)
    lo, hi = min(chg.min().min(), 0), max(chg.max().max(), 0)
    pad = (hi - lo) * 0.15
    ax.set_xlim(lo - pad, hi + pad)
    ax.xaxis.set_major_formatter(lambda x, _=None: f"{x:+.0f}%" if x else "0")
    ax.set_title(f"Change {start} → {end}: ridership vs. trips  (T5 left out: new line)")
    ax.xaxis.set_major_locator(plt.MultipleLocator(5))
    ax.legend(frameon=False, loc="upper left")
    fig.tight_layout()
    fig.savefig(FIG / "04_change_2022_2025.png", dpi=160)
    plt.close(fig)
    return chg


def main():
    FIG.mkdir(exist_ok=True)
    OUT.mkdir(exist_ok=True)
    lines = yearly_table()
    cols = ["line_code", "year", "days", "passage_cnt", "passenger_cnt", "trips",
            "riders_per_day", "trips_per_day", "riders_per_trip", "passengers_per_trip",
            "passage_cnt_idx", "trips_idx", "riders_per_trip_idx"]
    lines[cols].round(2).to_csv(OUT / "yearly_ratios.csv", index=False)

    t4 = lines[lines.line_code == "T4"].reset_index(drop=True)
    fig_tap_fix()
    fig_t4_panels(t4)
    fig_lines_index(lines)
    fig_change(lines)
    a, b = (lines[lines.year == y].set_index("line_code") for y in (BASE_YEAR, 2025))
    chg = pd.DataFrame({"Ridership": 100 * (b.passage_cnt / a.passage_cnt - 1),
                        "Trips": 100 * (b.trips / a.trips - 1)}).loc[LINE_ORDER]

    pd.set_option("display.width", 140)
    print(t4[["year", "riders_per_day", "trips_per_day", "riders_per_trip",
              "passengers_per_trip"]].round(1).to_string(index=False))
    print("\nChange 2022 -> 2025 (%):")
    print(chg.round(1).to_string())
    print("\nRiders per trip, 2022 = 100:")
    print(lines.pivot(index="year", columns="line_code", values="riders_per_trip_idx")[LINE_ORDER]
          .round(1).to_string())


if __name__ == "__main__":
    main()
