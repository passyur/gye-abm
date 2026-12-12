# Regional fire history: sources

For the rare-run plan ([`analysis/plan_blowups.md`](../analysis/plan_blowups.md)): how often fires in
the Greater Yellowstone box (42.5-46 N, 108.5-112.5 W) stay small, and how often and how far they run.
`make fire-history` (`fit/prepare_fire_history.py`) cuts the national files down to the box and writes
`configs/validation/fire_history_fpa_fod.csv` and `fire_history_mtbs.csv`. The national files sit under
`cache/downloads/fire_history/` and are not committed. Downloaded 11 December 2026.

| Data | File, size, SHA-256 | Terms | In the box |
|---|---|---|---|
| **FPA-FOD 6th edition**: every reported wildfire 1992-2020, point of origin and final size ([Short 2022](https://www.fs.usda.gov/rds/archive/catalog/RDS-2013-0009.6), doi:10.2737/RDS-2013-0009.6) | `RDS-2013-0009.6_Data_Format3_GPKG.zip`, 211 MB, `a0944caa262fb8c6d60da966220caacaed2911fc1f351fb48dbfe13d8477071a` (matches the archive's published checksum) | US Government data, "can be used without additional permissions or fees"; cite Short (2022) | 11,621 fires in Wyoming, Montana and Idaho (one record placed in the box but labelled Wisconsin is dropped) |
| **MTBS burned area boundaries**: fires over about 400 ha in the West, 1984 onward ([MTBS](https://www.mtbs.gov/), [national file](https://edcintl.cr.usgs.gov/downloads/sciweb1/shared/MTBS_Fire/data/composite_data/burned_area_extent_shapefile/mtbs_perimeter_data.zip)) | `mtbs_perimeter_data.zip`, 421 MB, `b9e7c005b432e7994d2bac240ee67b91f1f7df3347b79bcea42dd570588203a4` (no published checksum). Only the attribute table (`.dbf`) is read; the outlines stay zipped | "No restrictions on use, except for reasonable and proper acknowledgement" | 354 burned areas with their centre in the box, 1985-2025 (311 wildfires, 27 prescribed, 10 wildland fire use, 6 other) |
| **FIRED CONUS-AK**, daily outlines, November 2001 to May 2021 ([CU Scholar](https://scholar.colorado.edu/concern/datasets/d504rm74m)) | `fired_conus-ak_to_May_2021_gpkg_shp.zip`, 64.7 MB, `77e495d2dc0be194a3ddd147ad7c4e4fb6cf874298f7d27bd30b9b356e6da82e` (as listed on the file's page) | CC BY 4.0 | **Not downloaded yet.** The site refuses scripted downloads and downloads from the app's browser, so it must be fetched by hand into `cache/downloads/fire_history/fired/` |

**Why this FIRED release.** The newest release, [FIRED CONUS AK V2](https://scholar.colorado.edu/concern/datasets/fx719p11c)
(to September 2024), has only one outline per fire, not per day, and is licensed for non-commercial
use only. Run days need the daily outlines, so the plan uses the 2021 release.

**Checks.** The 2018 Roosevelt Fire is 24,897 ha in FPA-FOD and 22,375 ha in MTBS, against 3,110 ha
at the start of the 23 September run used in `docs/roosevelt_fire.md`. FPA-FOD's largest fires in the
box are Derby (2006, 83,816 ha), Kates Basin (2000), Grassy Ridge (2018), Gunbarrel (2008) and
Roosevelt; MTBS adds the 1988 Yellowstone fires (North Fork 227,874 ha).

**Nothing has been fitted to these files yet.** A first look at FPA-FOD: 48% of reported fires in the
box pass 0.1 ha, 22% pass 1 ha, 2.4% pass 400 ha and 0.4% pass 4,000 ha. Reported fires are not
ignitions: many fires that go out on their own are never reported, so these shares are upper bounds on
how often an ignition grows.
