"""Cut regional fire history down to the Greater Yellowstone box (``analysis/plan_blowups.md``).

    uv run python -I fit/prepare_fire_history.py   # -> configs/validation/fire_history_*.csv

Needs these files under ``cache/downloads/fire_history`` (not committed; docs/fire_history.md has
the links and checksums):

* ``fpa_fod/Data/FPA_FOD_20221014.gpkg``: FPA-FOD 6th edition, every reported US wildfire
  1992-2020 with its point of origin and final size. Read with sqlite3, read-only; only the
  attribute columns are used (latitude and longitude are columns, so no geometry is decoded).
* ``mtbs/mtbs_perims_DD.dbf``: the attribute table of MTBS burned-area boundaries, 1984 onward
  (fires over about 400 ha in the West). Only the table is read; the outlines stay zipped.
* ``fired/fired_conus_ak_to_January_2022_gpkg_shp/conus_ak_to2022001_events.dbf``: the attribute
  table of FIRED fire events (MODIS burned area, November 2000 to January 2022), downloaded by hand
  because the site refuses scripts. One row per fire with its ignition point, total area and
  biggest single day of growth. Points are in the MODIS sinusoidal projection and are converted to
  latitude and longitude here; the outlines are not read.

Writes one CSV per source with the fires whose point of origin (FPA-FOD) or centre (MTBS) is in the
box. Downloaded files are treated as data only: nothing in them is executed.
"""

from __future__ import annotations

import argparse
import sqlite3
import struct
from pathlib import Path

import polars as pl

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "cache/downloads/fire_history"
OUT = ROOT / "configs/validation"

# Greater Yellowstone box (analysis/plan_blowups.md)
LAT = (42.5, 46.0)
LON = (-112.5, -108.5)

FOD_COLUMNS = [
    "FOD_ID",
    "FIRE_YEAR",
    "DISCOVERY_DATE",
    "DISCOVERY_DOY",
    "DISCOVERY_TIME",
    "CONT_DATE",
    "CONT_DOY",
    "FIRE_SIZE",
    "FIRE_SIZE_CLASS",
    "NWCG_CAUSE_CLASSIFICATION",
    "NWCG_GENERAL_CAUSE",
    "LATITUDE",
    "LONGITUDE",
    "STATE",
    "OWNER_DESCR",
    "FIRE_NAME",
    "MTBS_ID",
]

MTBS_COLUMNS = [  # field names as in the 2026 release
    "event_id",
    "incid_name",
    "incid_type",
    "ig_date",
    "burnbndac",
    "burnbndlat",
    "burnbndlon",
]


def fpa_fod(path: Path) -> pl.DataFrame:
    cols = ", ".join(FOD_COLUMNS)
    q = (
        f"SELECT {cols} FROM Fires WHERE LATITUDE BETWEEN ? AND ? AND LONGITUDE BETWEEN ? AND ? "
        "AND STATE IN ('WY', 'MT', 'ID') ORDER BY DISCOVERY_DATE, FOD_ID"
    )  # the box lies in these three states; one record placed in it says Wisconsin
    with sqlite3.connect(f"file:{path}?mode=ro", uri=True) as con:
        rows = con.execute(q, (*LAT, *LON)).fetchall()
    df = pl.DataFrame(rows, schema=FOD_COLUMNS, orient="row", infer_schema_length=None)
    return df.with_columns(
        (pl.col("FIRE_SIZE") * 0.40468564224).round(3).alias("fire_size_ha")  # acres -> ha
    )


def read_dbf(path: Path, keep: list[str]) -> pl.DataFrame:
    """A dBASE III table: fixed-width text records after a field list."""
    with path.open("rb") as f:
        head = f.read(32)
        n, header_len, record_len = struct.unpack("<IHH", head[4:12])
        fields = []
        while True:
            d = f.read(32)
            if d[0] == 0x0D:
                break
            name = d[:11].split(b"\0", 1)[0].decode("ascii")
            fields.append((name, chr(d[11]), d[16]))
        f.seek(header_len)
        data = f.read(n * record_len)
    if missing := set(keep) - {nm for nm, _, _ in fields}:
        raise SystemExit(f"{path.name}: missing fields {sorted(missing)}")
    out: dict[str, list[str]] = {k: [] for k in keep}
    offsets, at = {}, 1  # byte 0 of a record is the deletion flag
    for nm, _, width in fields:
        offsets[nm] = (at, at + width)
        at += width
    for i in range(n):
        rec = data[i * record_len : (i + 1) * record_len]
        if rec[:1] == b"*":
            continue
        for k in keep:
            a, b = offsets[k]
            out[k].append(rec[a:b].decode("utf-8", "replace").strip())
    return pl.DataFrame(out)


def mtbs(path: Path) -> pl.DataFrame:
    df = read_dbf(path, MTBS_COLUMNS).with_columns(
        pl.col("burnbndac").cast(pl.Float64),
        pl.col("burnbndlat").cast(pl.Float64),
        pl.col("burnbndlon").cast(pl.Float64),
    )
    df = df.filter(
        pl.col("burnbndlat").is_between(*LAT) & pl.col("burnbndlon").is_between(*LON)
    ).with_columns(
        (pl.col("burnbndac") * 0.40468564224).round(1).alias("area_ha"),
        pl.col("ig_date").str.slice(0, 4).cast(pl.Int32).alias("year"),
    )
    return df.sort("ig_date", "event_id")


FIRED_DBF = "fired/fired_conus_ak_to_January_2022_gpkg_shp/conus_ak_to2022001_events.dbf"
FIRED_COLUMNS = [
    "id",
    "ig_date",
    "last_date",
    "event_dur",
    "tot_ar_km2",
    "mx_grw_km2",
    "mu_grw_km2",
    "mx_grw_dte",
    "x",
    "y",
]
MODIS_R = 6371007.181  # sphere radius of the MODIS sinusoidal grid, metres (from the .prj)


def fired(path: Path) -> pl.DataFrame:
    df = read_dbf(path, FIRED_COLUMNS).with_columns(
        pl.col("event_dur").cast(pl.Int32),
        *(pl.col(c).cast(pl.Float64) for c in ("tot_ar_km2", "mx_grw_km2", "mu_grw_km2", "x", "y")),
    )
    lat = pl.col("y") / MODIS_R  # sinusoidal: y = R * lat, x = R * lon * cos(lat), in radians
    df = df.with_columns(
        lat.degrees().alias("lat"),
        (pl.col("x") / (MODIS_R * lat.cos())).degrees().alias("lon"),
    )
    df = df.filter(pl.col("lat").is_between(*LAT) & pl.col("lon").is_between(*LON))
    return (
        df.with_columns(
            pl.col("ig_date").str.slice(0, 4).cast(pl.Int32).alias("year"),
            (pl.col("tot_ar_km2") * 100).round(1).alias("area_ha"),
            (pl.col("mx_grw_km2") * 100).round(1).alias("max_day_ha"),
            (pl.col("mu_grw_km2") * 100).round(1).alias("mean_day_ha"),
            (pl.col("mx_grw_dte").str.to_date() - pl.col("ig_date").str.to_date())
            .dt.total_days()
            .alias("days_to_max"),
            pl.col("lat").round(4),
            pl.col("lon").round(4),
        )
        .drop("x", "y", "tot_ar_km2", "mx_grw_km2", "mu_grw_km2")
        .sort("ig_date", "id")
    )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--src", type=Path, default=SRC)
    ap.add_argument("--out", type=Path, default=OUT)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    fod = fpa_fod(a.src / "fpa_fod/Data/FPA_FOD_20221014.gpkg")
    fod.write_csv(a.out / "fire_history_fpa_fod.csv")
    ys = fod["FIRE_YEAR"].to_list()
    print(f"FPA-FOD: {fod.height} fires in the box, {min(ys)}-{max(ys)}")
    m = mtbs(a.src / "mtbs/mtbs_perims_DD.dbf")
    m.write_csv(a.out / "fire_history_mtbs.csv")
    ys = m["year"].to_list()
    print(f"MTBS: {m.height} burned areas in the box, {min(ys)}-{max(ys)}")
    fe = fired(a.src / FIRED_DBF)
    fe.write_csv(a.out / "fire_history_fired.csv")
    ys = fe["year"].to_list()
    print(f"FIRED: {fe.height} fire events in the box, {min(ys)}-{max(ys)}")


if __name__ == "__main__":
    main()
