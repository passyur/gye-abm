# Check: does the fire model reproduce the Roosevelt Fire's run on 23 September 2018?

Written 2026-12-11, after building the map and before any fire runs on it. **A check of the fire
model only:** no households, no decisions, no policies.

**Why.** Every result so far rests on a fire model whose spread settings are placeholders and which has
never been compared with a real fire. On Jackson's real land the fire problem shrank tenfold, so how
fast and how far fire spreads now matters more than anything about people.

**The fire.** The Roosevelt Fire (Bridger-Teton National Forest, started 15 September 2018) burned
into Hoback Ranches, where 55 homes were destroyed. GeoMAC has an outline at 04:40 on 23 September
(39,312 acres, mixed methods) and an infrared one at 21:23 (48,348 acres). Between them, inside the
map window (22.5 x 15.5 km, 50 m cells, UTM 12N, built by `fit/prepare_roosevelt.py`), it grew
3,203 ha, mostly to the northeast. Weather at Pinedale airport (45 km southeast) that afternoon: wind
from 220-240 degrees at 13-19 knots, gusts to 25, humidity 11-13%.

**Setup.** Fuels from LANDFIRE 2016 (before the fire), in the model's six classes; USGS elevation; Sublette
County roads; buildings from the Microsoft footprints. Cells inside the 04:40 outline are burned; those
on its edge next to unburned land start burning. The whole edge is lit, though parts of it had been
quiet for days, so growth on the flanks will be overstated. Each run lasts 144 ticks of 5 minutes (12
hours, the model's longest event). 16 seeds per setting. Settings:

| Setting | Wind | Dead fuel moisture | Other |
|---|---|---|---|
| normal, dry, extreme | the model's presets as they are, including the random wind direction around 45 degrees | preset | preset |
| Pinedale afternoon | 8.5 m/s toward 50 degrees, no random turn | 0.04 | spotting and substeps as in extreme |
| no wind | 0 | 0.04 | as Pinedale afternoon |
| roads not damping | as Pinedale afternoon | 0.04 | `road_factor` 1.0 |

**What I will report, whatever it shows:**

1. *How far?* Growth in ha after 12 hours, per setting (median and 10th-90th percentile over seeds),
   against the observed 3,203 ha; and the hour at which the median run reaches 3,203 ha, if it does.
2. *In the right place?* The Sorensen index (2|A and B| / (|A| + |B|)) between each run's growth and the
   observed growth, taken when the run's growth first reaches the observed area (or at 12 hours if it
   never does), against a direction-blind baseline: the burnable cells nearest the 04:40 outline,
   taken in order of distance until they match the observed area.
3. *The homes.* Home-sized buildings in each run's growth against the 127 in the observed growth. The
   footprints may postdate the fire, so this is a rough check.

**Limits.** One afternoon of one fire. Weather is from an airport 45 km away. The outlines are
mapped from the air and the 04:40 one is partly by hand. The model holds wind constant for 12 hours;
the real wind rose around noon and fell by evening. Firefighting is not in the model. LANDFIRE's 40
fuel models are squeezed into six classes.

## Deviations

None: run and analysed as planned. Added a figure (`analysis/figures/roosevelt/roosevelt.png`).
