"""İBB "Raylı Sistemler İstasyon Bazlı Yolcu ve Yolculuk Sayıları" yıllık CSV'lerini
tek, temiz bir CSV'de birleştirir.

Giderilen uyumsuzluklar:
- Kodlama: 2022/2023 cp1254, diğerleri UTF-8 (BOM'lu) -> hepsi UTF-8
- Ayraç: 2023/2025 ';', diğerleri ',' -> ','
- Sütun sırası yıllara göre farklı -> tek şema; 'passanger_cnt' -> 'passenger_cnt'
- 2023/2025 koordinatları noktalı bozuk ('289.335.555.555.556') -> 28.9335555555556;
  Excel'in tarihe çevirdiği koordinatlar ('29.Eyl') boş sayılıp aşağıdaki gibi doldurulur
- Boş koordinat/ilçe: aynı station_number'ın diğer satırlarından doldurulur
- İstasyon adı yazımı yıllara göre farklı (AKSARAY/Aksaray, '15.Tem' gibi Excel
  bozulmaları) -> her station_number için en sık görülen ad
- terminal_number sadece 2021/2024'te var (turnike düzeyi); diğer yıllarda boş

Kullanım:
    python scripts/rayli_sistem_birlestir.py
"""
import csv
import re
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = ROOT / "data" / "raw"
OUT = ROOT / "data" / "raw_data" / "rayli_sistemler_istasyon_yolcu_2021_2025.csv"

COLUMNS = [
    "date", "year", "month", "day", "line_code", "line", "station_name",
    "station_number", "terminal_number", "town", "longitude", "latitude",
    "passage_cnt", "passenger_cnt",
]


def read_rows(path):
    raw = path.read_bytes()
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = raw.decode("cp1254")
    header = text.split("\n", 1)[0]
    delimiter = ";" if header.count(";") > header.count(",") else ","
    return list(csv.DictReader(text.splitlines(), delimiter=delimiter))


def parse_coord(value):
    value = (value or "").strip()
    if not value:
        return None
    if value.count(".") > 1:
        # '289.335.555.555.556' / '28.814.089': noktaları at, ilk 2 haneden sonra ondalık
        digits = value.replace(".", "")
        value = digits[:2] + "." + digits[2:]
    try:
        coord = float(value)
    except ValueError:  # Excel'in tarihe çevirdiği değerler ('29.Eyl')
        return None
    return coord if 25 < coord < 45 else None


def clean_text(value):
    return re.sub(r"\s+", " ", (value or "").strip())


def line_code(line):
    m = re.match(r"(TF\d|[MTF]\d+)\b", line)
    return m.group(1) if m else ""


def main():
    rows = []
    for path in sorted(SRC_DIR.glob("*.csv")):
        for r in read_rows(path):
            year, month, day = int(r["transaction_year"]), int(r["transaction_month"]), int(r["transaction_day"])
            line = clean_text(r["line"])
            rows.append({
                "date": f"{year:04d}-{month:02d}-{day:02d}",
                "year": year, "month": month, "day": day,
                "line_code": line_code(line),
                "line": line,
                "station_name": clean_text(r["station_name"]),
                "station_number": clean_text(r["station_number"]),
                "terminal_number": clean_text(r.get("terminal_number")),
                "town": clean_text(r["town"]),
                "longitude": parse_coord(r["longitude"]),
                "latitude": parse_coord(r["latitude"]),
                "passage_cnt": int(r["passage_cnt"] or 0),
                "passenger_cnt": int(r["passanger_cnt"] or 0),
            })
        print(f"{path.name}: okundu")

    # station_number başına tek ad, ilçe ve koordinat
    names, towns, coords = defaultdict(Counter), defaultdict(Counter), defaultdict(Counter)
    for r in rows:
        key = r["station_number"]
        if not key:
            continue
        if r["station_name"] and not re.fullmatch(r"\d+\.\w{3}", r["station_name"]):
            names[key][r["station_name"]] += 1
        if r["town"]:
            towns[key][r["town"]] += 1
        if r["longitude"] and r["latitude"]:
            coords[key][(round(r["longitude"], 6), round(r["latitude"], 6))] += 1

    for r in rows:
        key = r["station_number"]
        if names[key]:
            r["station_name"] = names[key].most_common(1)[0][0]
        if towns[key]:
            r["town"] = towns[key].most_common(1)[0][0]
        if coords[key]:
            r["longitude"], r["latitude"] = coords[key].most_common(1)[0][0]

    rows.sort(key=lambda r: (r["date"], r["line"], r["station_number"], r["terminal_number"]))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    print(f"{len(rows)} satır -> {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
