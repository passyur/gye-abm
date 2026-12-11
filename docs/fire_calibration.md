# Fire calibration: sources

`fit/prepare_fires.py` builds `configs/validation/fires_roosevelt.npz` and `fires_togwotee.npz`.
`analysis/calibrate_fire.py` calibrates on them; the plan is `analysis/plan_fire_calibration.md`.
The single-day check that came first is in `docs/roosevelt_fire.md`, which also lists the Roosevelt
fuels, roads and weather used here.

## The fires

- **Roosevelt, 2018.** Bridger-Teton National Forest, south of Bondurant. 55 homes lost in Hoback Ranches.
  Days used: 23, 24 and 25 September.
- **Fish Creek, 2024.** Bridger-Teton National Forest, north of Togwotee Pass, about 40 km east of
  Jackson. Days used: 4-8 September, about 330-1,140 ha a day.
- **Pack Trail, 2024.** Just south of Fish Creek, which it joined. Day used: 5 October, about 935 ha
  inside the map. Its outline of 6 October (54,487 acres) takes in Fish Creek's 26,313, so most of the
  apparent jump that day is the merger.

## Files added for the Togwotee area

All under `cache/downloads/togwotee/` (not committed); the npz records each file's SHA-256 prefix.

| What | Source |
|---|---|
| Outlines | [NIFC WFIGS daily perimeters](https://services3.arcgis.com/T4QMspbfLg3qTGWY/arcgis/rest/services/WFIGS_Daily_Perimeters_Public/FeatureServer/0), OBJECTIDs 19327, 19426, 19518, 20642, 20732, 20742, 21085, 23045, 23046, 23063, 23079 (public domain). Times are UTC and converted to MDT |
| Fuels | [LANDFIRE 2023, 40 fuel models](https://lfps.usgs.gov/arcgis/rest/services/Landfire_LF2023/LF2023_FBFM40_CONUS/ImageServer), a 40 x 47 km clip (public domain) |
| Elevation | [USGS 3DEP 1 arc-second, n44w110](https://prd-tnm.s3.amazonaws.com/StagedProducts/Elevation/1/TIFF/current/n44w110/USGS_1_n44w110.tif), with n44w111 west of 110 W (public domain) |
| Roads | [US Census TIGER/Line 2024, Fremont County](https://www2.census.gov/geo/tiger/TIGER2024/ROADS/tl_2024_56013_roads.zip), with Teton County's (public domain) |
| Weather | [Iowa Environmental Mesonet ASOS archive](https://mesonet.agron.iastate.edu/request/download.phtml), Dubois airport (DUB), 2-9 September and 4-7 October 2024, local time |

More Roosevelt outlines come from the same GeoMAC 2018 service as before (OBJECTIDs 278, 425, 590,
742, 767, 760, 442), and Pinedale's weather for 21 September-1 October 2018.

## Why not Cliff Creek or Berry (2016)

LANDFIRE's 2016 fuels already include 2016's fires: inside both, its fuel-disturbance layer reads
"fire, within a year". The fuel service offers nothing older, so there is no pre-fire fuel map for them.

## Rough points

- The weather stations beside both fires (Rim at Hoback Ranches, Lava Mountain at Togwotee) stopped
  reporting in 2006 and 2019. Pinedale is 45 km from Roosevelt and Dubois about 30 km from Togwotee.
- Later Roosevelt days grew mostly west and south of the map, where the elevation tile and fuel clip
  end, so they are left out (the plan gives the rule).
