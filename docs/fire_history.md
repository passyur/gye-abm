# Regional fire history: sources

For the rare-run plan ([`analysis/plan_blowups.md`](../analysis/plan_blowups.md)): how often fires in
the Greater Yellowstone box (42.5-46 N, 108.5-112.5 W) stay small, and how often and how far they run.
`make fire-history` (`fit/prepare_fire_history.py`) cuts the national files down to the box and writes
`configs/validation/fire_history_fpa_fod.csv`, `fire_history_mtbs.csv` and `fire_history_fired.csv`. The national files sit under
`cache/downloads/fire_history/` and are not committed. Downloaded 11 December 2026.

| Data | File, size, SHA-256 | Terms | In the box |
|---|---|---|---|
| **FPA-FOD 6th edition**: every reported wildfire 1992-2020, point of origin and final size ([Short 2022](https://www.fs.usda.gov/rds/archive/catalog/RDS-2013-0009.6), doi:10.2737/RDS-2013-0009.6) | `RDS-2013-0009.6_Data_Format3_GPKG.zip`, 211 MB, `a0944caa262fb8c6d60da966220caacaed2911fc1f351fb48dbfe13d8477071a` (matches the archive's published checksum) | US Government data, "can be used without additional permissions or fees"; cite Short (2022) | 11,621 fires in Wyoming, Montana and Idaho (one record placed in the box but labelled Wisconsin is dropped) |
| **MTBS burned area boundaries**: fires over about 400 ha in the West, 1984 onward ([MTBS](https://www.mtbs.gov/), [national file](https://edcintl.cr.usgs.gov/downloads/sciweb1/shared/MTBS_Fire/data/composite_data/burned_area_extent_shapefile/mtbs_perimeter_data.zip)) | `mtbs_perimeter_data.zip`, 421 MB, `b9e7c005b432e7994d2bac240ee67b91f1f7df3347b79bcea42dd570588203a4` (no published checksum). Only the attribute table (`.dbf`) is read; the outlines stay zipped | "No restrictions on use, except for reasonable and proper acknowledgement" | 354 burned areas with their centre in the box, 1985-2025 (311 wildfires, 27 prescribed, 10 wildland fire use, 6 other) |
| **FIRED CONUS-AK events**, one outline per fire, November 2000 to January 2022, from MODIS burned area ([Balch et al. 2020](https://doi.org/10.3390/rs12213498); [CU Scholar](https://scholar.colorado.edu/concern/datasets/d504rm74m)) | Folder `fired_conus_ak_to_January_2022_gpkg_shp`, downloaded by hand and unpacked: `conus_ak_to2022001_events.dbf` 74.0 MB `b8af94887c2e75c234478b9eb5777a92d4121980196e307f20a1361d3c171f38`, `.gpkg` 115.7 MB `d07caec5976a1326e9f5eebe2040357ee11ee938169b6fa944c1427ff83aa222`, `.shp` 78.3 MB `bfeb96a2ce37a3daf0e1abb129e7820bdb67fd295d931730892b1ad0155c1494` (no published checksum for these). Only the attribute table is read; points are converted from the MODIS sinusoidal grid | MIT, per the release's README; cite Balch et al. (2020) | 2,010 fires whose ignition point is in the box, 2001-2021; 301 over 400 ha |

**Which FIRED release.** The plan meant to use the May 2021 release with daily outlines. The file
downloaded is the events release to January 2022: one row per fire, with its total area, number of
growth days, mean growth per day, biggest single day and that day's date, but not every day's
growth. `analysis/plan_blowups.md` (Deviations) says how run days are taken from it. FIRED also
catches crop, slash and prescribed burns: it finds about 97 fires a year of 21 ha or more in the box,
against 30 a year that reach 25 ha in FPA-FOD.

**Checks.** The 2018 Roosevelt Fire is 24,897 ha in FPA-FOD and 22,375 ha in MTBS, against 3,110 ha
at the start of the 23 September run used in `docs/roosevelt_fire.md`. FPA-FOD's largest fires in the
box are Derby (2006, 83,816 ha), Kates Basin (2000), Grassy Ridge (2018), Gunbarrel (2008) and
Roosevelt; MTBS adds the 1988 Yellowstone fires (North Fork 227,874 ha). In FIRED, Derby is
74,937 ha with a biggest day of 32,349 ha, and Roosevelt is a 19,813 ha fire from 11 September 2018
whose biggest day (4,272 ha) is dated 19 September. MODIS dates are rough, and the real run was on
the 23rd.

**First look at FPA-FOD**, before anything was fitted: 48% of reported fires in the
box pass 0.1 ha, 22% pass 1 ha, 2.4% pass 400 ha and 0.4% pass 4,000 ha. Reported fires are not
ignitions: many fires that go out on their own are never reported, so these shares are upper bounds on
how often an ignition grows.
