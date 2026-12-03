from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent
MERGED = ROOT / "data" / "rayli_sistemler_istasyon_yolcu_2021_2025.csv"
TRIPS_XLSX = ROOT / "data" / "raw" / "rayl-sistemler-gunluk-aylkyllk-hat-bazl-sefer-saylar.xlsx"
OUT_DIR = ROOT / "data" / "processed"

LINES = ["T4", "T1", "T5", "M1"]  # T4 + comparison lines
STATION_CODE_FIX = {"MRS-KRM": "KRM-KRM", "MRS-MR2": "MRS-MRS"}
BAD_START, BAD_END = "2022-03-28", "2022-11-07"


def load_ridership():
    cols = ["date", "year", "month", "line_code", "station_name", "station_number",
            "town", "longitude", "latitude", "passage_cnt", "passenger_cnt"]
    df = pd.read_csv(MERGED, usecols=cols)
    df = df[df.line_code.isin(LINES)].copy()
    df["date"] = pd.to_datetime(df["date"])

    df["station_number"] = df["station_number"].replace(STATION_CODE_FIX)
    # one name/town/coordinate per station code (the most common one)
    for col in ["station_name", "town", "longitude", "latitude"]:
        df[col] = df.groupby("station_number")[col].transform(
            lambda s: s.mode().iat[0] if s.notna().any() else s)

    # rows that only differed by terminal (or old station code) -> one row per station per day
    keys = ["date", "year", "month", "line_code", "station_number",
            "station_name", "town", "longitude", "latitude"]
    return df.groupby(keys, as_index=False, dropna=False)[["passage_cnt", "passenger_cnt"]].sum()


def fix_2022_passage(df):
    df = df.copy()
    df["passage_cnt_raw"] = df["passage_cnt"]
    bad = df["date"].between(BAD_START, BAD_END)
    clean_2022 = (df["year"] == 2022) & ~bad & (df["passenger_cnt"] > 0)

    clean = df[clean_2022]
    ratio = (clean.passage_cnt / clean.passenger_cnt).groupby(clean.station_number).median()
    sums = clean.groupby("line_code")[["passage_cnt", "passenger_cnt"]].sum()
    line_ratio = sums.passage_cnt / sums.passenger_cnt
    r = df["station_number"].map(ratio).fillna(df["line_code"].map(line_ratio))

    df.loc[bad, "passage_cnt"] = (df.loc[bad, "passenger_cnt"] * r[bad]).round().astype(int)
    df["passage_fixed"] = bad
    return df


def load_trips():
    x = pd.read_excel(TRIPS_XLSX)
    yearly = x[x["Periyot"] == "Yıllık"].copy()
    # second "2024" block is a copy of 2025 -> keep the first occurrence of each year
    yearly = yearly.drop_duplicates(subset="Yıl", keep="first")
    tidy = (yearly.drop(columns="Periyot")
            .melt(id_vars="Yıl", var_name="line_code", value_name="trips")
            .rename(columns={"Yıl": "year"})
            .dropna())
    tidy["trips"] = tidy["trips"].astype(int)
    return tidy.sort_values(["line_code", "year"]).reset_index(drop=True)


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df = fix_2022_passage(load_ridership())
    trips = load_trips()
    trips.to_csv(OUT_DIR / "trips_yearly.csv", index=False)

    counts = ["passage_cnt", "passage_cnt_raw", "passenger_cnt"]
    t4 = df[df.line_code == "T4"]

    daily = t4.groupby("date", as_index=False)[counts].sum()
    daily["weekday"] = daily["date"].dt.day_name()
    daily["is_weekend"] = daily["date"].dt.dayofweek >= 5
    daily["passage_fixed"] = daily["date"].between(BAD_START, BAD_END)
    daily.to_csv(OUT_DIR / "t4_daily.csv", index=False)

    monthly = t4.groupby(["year", "month"], as_index=False).agg(
        days=("date", "nunique"), **{c: (c, "sum") for c in counts})
    monthly.to_csv(OUT_DIR / "t4_monthly.csv", index=False)

    station = t4.groupby(["year", "month", "station_number", "station_name", "town",
                          "longitude", "latitude"], as_index=False, dropna=False)[counts].sum()
    station.to_csv(OUT_DIR / "t4_station_monthly.csv", index=False)

    lines = df.groupby(["line_code", "year"], as_index=False).agg(
        days=("date", "nunique"), **{c: (c, "sum") for c in counts})
    lines = lines.merge(trips, on=["line_code", "year"], how="left")
    lines.to_csv(OUT_DIR / "lines_yearly.csv", index=False)

    print(f"T4: {len(daily)} days, {t4.station_number.nunique()} stations")
    print(f"2022 passage rebuilt on {daily.passage_fixed.sum()} days")
    print(f"written to {OUT_DIR.relative_to(ROOT)}/")


if __name__ == "__main__":
    main()
