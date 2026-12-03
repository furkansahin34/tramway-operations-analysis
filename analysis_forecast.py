import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from statsmodels.tsa.exponential_smoothing.ets import ETSModel
from statsmodels.tsa.statespace.sarimax import SARIMAX

warnings.filterwarnings("ignore")  # statsmodels convergence chatter on short series

ROOT = Path(__file__).resolve().parent
PROC = ROOT / "data" / "processed"
FIG = ROOT / "figures"
OUT = ROOT / "outputs"

FIT_START = "2022-01-01"
FORECAST_YEARS = [2026, 2027, 2028]
N_PATHS = 2000
RNG = np.random.default_rng(42)

MODEL_COLORS = {"Seasonal naive": "#2a78d6", "Seasonal naive + drift": "#eb6834",
                "ETS": "#1baf7a", "SARIMA": "#eda100"}
BLUE, BAND80, BAND95 = "#2a78d6", "#9ec5f4", "#cde2fb"
INK, INK2, GRID, SURFACE, MUTED = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb", "#a3a29c"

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


# ---------------------------------------------------------------- data

def weekday_weights(daily):
    """Sat/Sun as a fraction of an average Mon–Fri day (2022–2025)."""
    d = daily[daily.date.dt.year >= 2022]
    by_dow = d.groupby(d.date.dt.dayofweek).passage_cnt.mean()
    return (by_dow / by_dow.loc[0:4].mean()).clip(upper=1.0).where(by_dow.index >= 5, 1.0)


def equivalent_days(months, weights):
    """Weekday-equivalent days in each month (index = month start)."""
    days = pd.date_range(months.min(), months.max() + pd.offsets.MonthEnd(0), freq="D")
    w = pd.Series(weights.reindex(days.dayofweek).values, index=days)
    return w.groupby(days.to_period("M").to_timestamp()).sum().reindex(months)


def bastabya_adjustment():
    """Boardings lost to the 2023 Baştabya closure, net of what Cumhuriyet picked up."""
    s = pd.read_csv(PROC / "t4_station_monthly.csv")
    pair = (s[s.station_number.isin(["BTB-BTB", "CMH-CMH"])]
            .groupby(["year", "month"]).passage_cnt.sum())
    adj = {}
    for m in range(3, 7):
        expected = (pair.get((2022, m), 0) + pair.get((2024, m), 0)) / 2
        adj[pd.Timestamp(2023, m, 1)] = max(expected - pair.get((2023, m), 0), 0)
    return pd.Series(adj)


def load_series():
    daily = pd.read_csv(PROC / "t4_daily.csv", parse_dates=["date"])
    monthly = daily.set_index("date").passage_cnt.resample("MS").sum()
    adj = bastabya_adjustment()
    monthly_adj = monthly.add(adj, fill_value=0)
    weights = weekday_weights(daily)
    eq = equivalent_days(monthly.index, weights)
    return monthly, monthly_adj, eq, weights


# ---------------------------------------------------------------- models
# every model takes a log series (riders per equivalent day) and returns simulated paths
# of shape (h, N_PATHS) on the log scale

def snaive_paths(y, h, drift=False):
    seasonal_diff = (y - y.shift(12)).dropna()
    sigma = seasonal_diff.std(ddof=1)
    growth = seasonal_diff.iloc[-12:].mean() if drift else 0.0
    last_year = y.iloc[-12:].values
    paths = np.empty((h, N_PATHS))
    shocks = RNG.normal(0, sigma, size=(int(np.ceil(h / 12)), N_PATHS)).cumsum(axis=0)
    for i in range(h):
        k = i // 12
        paths[i] = last_year[i % 12] + growth * (k + 1) + shocks[k]
    return paths


def ets_paths(y, h):
    model = ETSModel(y, error="add", trend="add", damped_trend=True, seasonal="add",
                     seasonal_periods=12)
    res = model.fit(disp=False)
    return np.asarray(res.simulate(nsimulations=h, repetitions=N_PATHS, anchor="end",
                                    random_state=42))


def sarima_paths(y, h):
    model = SARIMAX(y, order=(0, 1, 1), seasonal_order=(0, 1, 1, 12))
    res = model.fit(disp=False)
    sim = res.simulate(nsimulations=h, repetitions=N_PATHS, anchor="end", random_state=42)
    return np.asarray(sim).reshape(h, -1)


MODELS = {
    "Seasonal naive": lambda y, h: snaive_paths(y, h),
    "Seasonal naive + drift": lambda y, h: snaive_paths(y, h, drift=True),
    "ETS": ets_paths,
    "SARIMA": sarima_paths,
}


def to_riders(paths_log, future_eq):
    """log riders/equivalent day -> riders per month."""
    return np.exp(paths_log) * future_eq.values[:, None]


# ---------------------------------------------------------------- backtest

def backtest(monthly_adj, eq):
    y_all = np.log(monthly_adj / eq)
    rows, preds = [], []
    for test_year in [2024, 2025]:
        train = y_all[FIT_START:f"{test_year - 1}-12-01"]
        train.index.freq = "MS"
        test_idx = pd.date_range(f"{test_year}-01-01", periods=12, freq="MS")
        actual = monthly_adj[test_idx]
        for name, fn in MODELS.items():
            try:
                paths = fn(train, 12)
            except Exception as e:  # too little data for this model at this origin
                print(f"  {name} could not be fit for {test_year}: {e}")
                continue
            riders = to_riders(paths, eq[test_idx])
            point = np.median(riders, axis=1)
            lo, hi = np.percentile(riders, [10, 90], axis=1)
            ape = np.abs(point / actual.values - 1)
            rows.append({"model": name, "test_year": test_year, "train_months": len(train),
                         "mape_monthly_pct": 100 * ape.mean(),
                         "worst_month_pct": 100 * ape.max(),
                         "year_total_error_pct": 100 * (point.sum() / actual.sum() - 1),
                         "inside_80pct_range": int(((actual.values >= lo) & (actual.values <= hi)).sum())})
            preds.append(pd.DataFrame({"model": name, "month": test_idx,
                                       "forecast": point, "actual": actual.values}))
    return pd.DataFrame(rows), pd.concat(preds, ignore_index=True)


# ---------------------------------------------------------------- forecast

def final_forecast(model_name, monthly_adj, eq, weights):
    y = np.log(monthly_adj / eq)[FIT_START:]
    y.index.freq = "MS"
    future_idx = pd.date_range(f"{FORECAST_YEARS[0]}-01-01", periods=12 * len(FORECAST_YEARS), freq="MS")
    future_eq = equivalent_days(future_idx, weights)
    riders = to_riders(MODELS[model_name](y, len(future_idx)), future_eq)
    days = future_idx.days_in_month.values[:, None]
    per_day = riders / days
    monthly = pd.DataFrame({
        "month": future_idx,
        "riders_per_day": np.median(per_day, axis=1),
        "lo95": np.percentile(per_day, 2.5, axis=1), "lo80": np.percentile(per_day, 10, axis=1),
        "hi80": np.percentile(per_day, 90, axis=1), "hi95": np.percentile(per_day, 97.5, axis=1),
        "riders_month": np.median(riders, axis=1),
    })
    yearly_paths = pd.DataFrame(riders, index=future_idx).groupby(future_idx.year).sum()
    return monthly, yearly_paths


def trips_table(yearly_paths):
    hist = pd.read_csv(PROC / "lines_yearly.csv").query("line_code == 'T4'").set_index("year")
    rpt = hist.passage_cnt / hist.trips
    rpt_2025, rpt_2022, trips_2025 = rpt[2025], rpt[2022], hist.trips[2025]
    rows = []
    for year in hist.index:
        rows.append({"year": year, "kind": "actual", "riders": hist.passage_cnt[year],
                     "trips_actual": hist.trips[year], "riders_per_trip_actual": rpt[year]})
    for year, paths in yearly_paths.iterrows():
        p = paths.values
        mid, lo, hi = np.median(p), np.percentile(p, 10), np.percentile(p, 90)
        rows.append({
            "year": year, "kind": "forecast", "riders": mid, "riders_lo80": lo, "riders_hi80": hi,
            "trips_keep_2025_crowding": mid / rpt_2025,
            "trips_keep_2025_crowding_lo80": lo / rpt_2025,
            "trips_keep_2025_crowding_hi80": hi / rpt_2025,
            "trips_back_to_2022_crowding": mid / rpt_2022,
            "riders_per_trip_if_trips_stay_2025": mid / trips_2025,
            "riders_per_trip_if_trips_stay_2025_lo80": lo / trips_2025,
            "riders_per_trip_if_trips_stay_2025_hi80": hi / trips_2025,
        })
    return pd.DataFrame(rows), rpt_2025, rpt_2022, trips_2025


# ---------------------------------------------------------------- charts

def fig_backtest(preds, monthly_adj, winner):
    fig, ax = plt.subplots(figsize=(10, 4))
    actual = monthly_adj["2023-01-01":"2025-12-01"]
    ax.plot(actual.index, actual / actual.index.days_in_month, color=INK, lw=2.2,
            label="Actual", zorder=4)
    for name, color in MODEL_COLORS.items():
        for _, g in preds[preds.model == name].groupby(preds.month.dt.year):
            ax.plot(g.month, g.forecast / g.month.dt.days_in_month, color=color,
                    lw=2.4 if name == winner else 1.4, ls="-" if name == winner else "--",
                    label=name if g.month.iloc[0].year == 2024 else None, zorder=3)
    for yr in [2024, 2025]:
        ax.axvline(pd.Timestamp(yr, 1, 1), color=MUTED, lw=0.8, ls=":")
    ax.annotate("trained to 2023 → forecast 2024", (pd.Timestamp(2024, 1, 15), 0.02),
                xycoords=("data", "axes fraction"), fontsize=8, color=INK2)
    ax.annotate("trained to 2024 → forecast 2025", (pd.Timestamp(2025, 1, 15), 0.02),
                xycoords=("data", "axes fraction"), fontsize=8, color=INK2)
    ax.yaxis.set_major_formatter(thousands)
    ax.set_title(f"Backtest: each model forecasting a year it had not seen  (winner: {winner})")
    ax.set_ylabel("Riders per day")
    ax.legend(frameon=False, ncol=5, loc="upper left", fontsize=8)
    ax.set_ylim(top=ax.get_ylim()[1] * 1.06)
    fig.tight_layout()
    fig.savefig(FIG / "13_forecast_backtest.png", dpi=160)
    plt.close(fig)


def fig_forecast(monthly, fc, winner):
    fig, ax = plt.subplots(figsize=(10, 4.2))
    per_day = monthly / monthly.index.days_in_month
    ax.plot(per_day[:"2021-12-01"].index, per_day[:"2021-12-01"], color=MUTED, lw=1.6,
            label="2021 (COVID, not used)")
    ax.plot(per_day["2021-12-01":].index, per_day["2021-12-01":], color=INK, lw=2, label="Actual")
    ax.fill_between(fc.month, fc.lo95, fc.hi95, color=BAND95, lw=0, label="95% range")
    ax.fill_between(fc.month, fc.lo80, fc.hi80, color=BAND80, lw=0, label="80% range")
    ax.plot(fc.month, fc.riders_per_day, color=BLUE, lw=2.2, label=f"Forecast ({winner})")
    ax.axvline(pd.Timestamp(2026, 1, 1), color=MUTED, lw=0.8, ls=":")
    ax.yaxis.set_major_formatter(thousands)
    ax.set_title("T4 riders per day: history and 2026–2028 forecast")
    ax.set_ylabel("Riders per day (card taps)")
    ax.legend(frameon=False, ncol=5, loc="lower left", fontsize=8)
    ax.set_ylim(bottom=0)
    fig.tight_layout()
    fig.savefig(FIG / "14_forecast_monthly.png", dpi=160)
    plt.close(fig)


def fig_trips(tbl, rpt_2025, trips_2025):
    act, fc = tbl[tbl.kind == "actual"], tbl[tbl.kind == "forecast"]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 3.8))

    a1.bar(act.year, act.riders / 1e6, width=0.6, color=INK, label="Actual")
    a1.bar(fc.year, fc.riders / 1e6, width=0.6, color=BLUE, label="Forecast")
    a1.errorbar(fc.year, fc.riders / 1e6,
                yerr=[(fc.riders - fc.riders_lo80) / 1e6, (fc.riders_hi80 - fc.riders) / 1e6],
                fmt="none", ecolor=INK2, capsize=4, lw=1.2)
    tops = pd.concat([act.riders, fc.riders_hi80]) / 1e6  # label above the error bar
    for x, v, top in zip(tbl.year, tbl.riders / 1e6, tops):
        a1.annotate(f"{v:.1f}M", (x, top), xytext=(0, 4), textcoords="offset points",
                    ha="center", fontsize=8, color=INK)
    a1.set_title("Riders per year (forecast: 80% range)")
    a1.set_ylabel("Million riders (card taps)")
    a1.set_xticks(tbl.year)
    a1.set_ylim(0, tops.max() * 1.15)

    a2.bar(act.year, act.trips_actual / 1e3, width=0.6, color=INK, label="Actual trips")
    a2.bar(fc.year, fc.trips_keep_2025_crowding / 1e3, width=0.6, color=BLUE,
           label=f"Needed to keep {rpt_2025:.0f} riders/trip")
    a2.errorbar(fc.year, fc.trips_keep_2025_crowding / 1e3,
                yerr=[(fc.trips_keep_2025_crowding - fc.trips_keep_2025_crowding_lo80) / 1e3,
                      (fc.trips_keep_2025_crowding_hi80 - fc.trips_keep_2025_crowding) / 1e3],
                fmt="none", ecolor=INK2, capsize=4, lw=1.2)
    a2.axhline(trips_2025 / 1e3, color=MUTED, lw=1, ls="--")
    vals = pd.concat([act.trips_actual, fc.trips_keep_2025_crowding]) / 1e3
    tops = pd.concat([act.trips_actual, fc.trips_keep_2025_crowding_hi80]) / 1e3
    for x, v, top in zip(tbl.year, vals, tops):
        a2.annotate(f"{v:.0f}k", (x, top), xytext=(0, 4), textcoords="offset points",
                    ha="center", fontsize=8, color=INK)
    a2.annotate("2025\nlevel", (tbl.year.max() + 0.42, trips_2025 / 1e3), xytext=(3, 0),
                textcoords="offset points", va="center", fontsize=7.5, color=INK2)
    a2.set_xlim(right=tbl.year.max() + 0.95)
    a2.set_title("Trips per year")
    a2.set_ylabel("Thousand trips")
    a2.set_xticks(tbl.year)
    a2.set_ylim(0, tops.max() * 1.4)
    a2.legend(frameon=False, loc="upper left", ncol=2, fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "15_trips_needed.png", dpi=160)
    plt.close(fig)


# ---------------------------------------------------------------- main

def main():
    FIG.mkdir(exist_ok=True)
    OUT.mkdir(exist_ok=True)
    monthly, monthly_adj, eq, weights = load_series()
    print("Weekday weights (Mon=0):", weights.round(2).to_dict())
    print("Baştabya closure added back:", f"{bastabya_adjustment().sum():,.0f} boardings")

    scores, preds = backtest(monthly_adj, eq)
    scores.round(2).to_csv(OUT / "forecast_backtest.csv", index=False)
    summary = scores.groupby("model")[["mape_monthly_pct", "year_total_error_pct"]].agg(
        lambda s: s.abs().mean()).sort_values("mape_monthly_pct")
    winner = summary.index[0]

    fc, yearly_paths = final_forecast(winner, monthly_adj, eq, weights)
    fc.round(0).to_csv(OUT / "forecast_monthly.csv", index=False)
    tbl, rpt_2025, rpt_2022, trips_2025 = trips_table(yearly_paths)
    tbl.round(1).to_csv(OUT / "forecast_yearly.csv", index=False)

    fig_backtest(preds, monthly_adj, winner)
    fig_forecast(monthly, fc, winner)
    fig_trips(tbl, rpt_2025, trips_2025)

    pd.set_option("display.width", 180)
    print("\nBacktest:")
    print(scores.round(1).to_string(index=False))
    print("\nAverage |error| over both test years:")
    print(summary.round(2).to_string())
    print(f"\nWinner: {winner}")
    cols = ["year", "riders", "riders_lo80", "riders_hi80", "trips_keep_2025_crowding",
            "trips_back_to_2022_crowding", "riders_per_trip_if_trips_stay_2025",
            "riders_per_trip_if_trips_stay_2025_lo80", "riders_per_trip_if_trips_stay_2025_hi80"]
    print(f"\n2025: riders/trip {rpt_2025:.0f}, 2022: {rpt_2022:.0f}, trips 2025: {trips_2025:,}")
    print(tbl[tbl.kind == "forecast"][cols].round(0).to_string(index=False))
    print("\nRiders/day forecast, yearly average:")
    print(fc.groupby(fc.month.dt.year)[["riders_per_day", "lo80", "hi80"]].mean().round(-2).to_string())


if __name__ == "__main__":
    main()
