# The Roosevelt Fire check: sources

`fit/prepare_roosevelt.py` builds `configs/validation/roosevelt_sept23.npz` from the files below.
`analysis/roosevelt.py` runs the model's fire on it; the plan is `analysis/plan_roosevelt.md` and the
results are in [results.md](results.md#check-fire-spread-against-the-roosevelt-fire).

## The fire

The Roosevelt Fire started on 15 September 2018 in the Bridger-Teton National Forest, south of
Bondurant in Sublette County, Wyoming. It burned about 61,500 acres. Hoback Ranches, a subdivision of
about 150 homes, was evacuated on 18 September; the fire reached its edge on 20 September, and 55
homes were lost there. The check uses its run on 23 September, the largest growth in the dated
outlines: 39,312 acres at 04:40, 48,348 at 21:23.

The outlines' times are stored as UTC but match the local (MDT) times of the infrared flights in the
incident's records, so they are read as local time.

## Files

All go under `cache/downloads/` (not committed). The npz records the first 16 hex digits of each
file's SHA-256.

| What | Source | Used for |
|---|---|---|
| Fire outlines | [NIFC, Historic GeoMAC Perimeters 2018](https://services3.arcgis.com/T4QMspbfLg3qTGWY/arcgis/rest/services/Historic_Geomac_Perimeters_2018/FeatureServer/0), OBJECTID 5673 and 5672, GeoJSON (US government, public domain) | Burned at the start; burned by the end |
| Fuels | [LANDFIRE 2016 Remap, 40 fuel models](https://lfps.usgs.gov/arcgis/rest/services/Landfire_LF2016/LF2016_FBFM40_CONUS/ImageServer) (public domain), a 27 x 21 km clip in EPSG:5070 | Fuels before the fire, squeezed into the model's six classes as for Jackson |
| Elevation | [USGS 3DEP, 1 arc-second](https://prd-tnm.s3.amazonaws.com/StagedProducts/Elevation/1/TIFF/current/n44w111/USGS_1_n44w111.tif) (public domain), the tile already used for Jackson | Slope |
| Roads | [US Census TIGER/Line 2024, Sublette County](https://www2.census.gov/geo/tiger/TIGER2024/ROADS/tl_2024_56035_roads.zip) (public domain) | Roads damp spread, as in the model |
| Buildings | [Microsoft building footprints](https://minedbuildings.z5.web.core.windows.net/legacy/usbuildings-v2/Wyoming.geojson.zip) (Open Database License), already used for Jackson | Homes counted in the burned area; developed fuel |
| Weather | [Iowa Environmental Mesonet ASOS archive](https://mesonet.agron.iastate.edu/request/download.phtml), Pinedale airport (PNA), 22-24 September 2018, local time | The "Pinedale afternoon" setting |

## Rough points

- *Weather.* Pinedale is 45 km southeast of Hoback Ranches. On 23 September from about 12:30 to 17:30
  it reported wind from 220-240 degrees at 13-19 knots, gusts to 25, and humidity of 11-13% at 70-72 F.
  The setting uses 8.5 m/s toward 50 degrees and a dead fuel moisture of 4%, a rough reading of the
  usual fine-fuel moisture tables at that heat and humidity. The Hoback weather station (HOBW4) beside
  the fire was not used: its archive refuses automated access.
- *Buildings.* The footprints carry no date and may postdate the fire, so homes that burned and were
  not rebuilt may be missing. Buildings of 60-800 m² count, sheds and barns among them, so 127 in the
  burned growth is not the 55 homes lost.
- *Window.* The map stops at 43.02 N, where the elevation tile ends. About 90% of the day's growth is
  inside it.
