# Calibrating fire spread against three real fires

Written 2026-12-11, after building the maps and before any calibration run. Follows
`plan_roosevelt.md`, which found the model's fire spreads about ten times too far in a day and almost
as readily against the wind as with it.

**Data** (`fit/prepare_fires.py`, sources in `docs/fire_calibration.md`). Daily infrared or mixed
outlines, each pair about a day apart, on real terrain, fuels from before the fire, roads and buildings:

| Area | Fire | Days | Fuels | Weather |
|---|---|---|---|---|
| roosevelt | Roosevelt 2018 | 23, 24, 25 Sept | LANDFIRE 2016 | Pinedale airport, 45 km |
| togwotee | Fish Creek 2024 | 4-8 Sept (five days) | LANDFIRE 2023 | Dubois airport, 30 km |
| togwotee | Pack Trail 2024 | 5 Oct | LANDFIRE 2023 | Dubois airport |

Days are kept if at least two-thirds of their growth lies inside the map (the Roosevelt map stops at
the elevation tile's edge and the fuel clip's). That keeps 23-25 Sept and drops 26 Sept-1 Oct
(61%, 14%, 10%, 12%, 52%). Pack Trail's 6 October outline takes in the neighbouring Fish Creek fire,
so its day starts from both fires' earlier outlines.

**How a day is run.** Cells inside the earlier outline(s) are burned; those on its edge next to
unburned land start burning. The fire runs in 5-minute ticks from the first outline's time to the
second's. Weather changes every hour from the airport's reports: wind speed and direction (toward
= from + 180), and dead fuel moisture from humidity and temperature by the NFDRS equilibrium moisture
equations (Simard 1968). Spotting as in the base settings, with `spot_mult` 1. To save time each day
is cropped to its outlines plus 4 km on every side.

**What is calibrated**, on a grid fixed now:

- `p_scale`, multiplying every fuel's `base_p`: 0.15, 0.2, 0.25, 0.3, 0.4, 0.5, 0.7, 1.0
- `wind_c2`, how strongly spread favors the downwind direction: 0.131 (now), 0.25, 0.4
- `spread_substeps`, CA steps per 5-minute tick (the top speed): 1, 2, 3

72 settings, 4 seeds each during the search. Everything else stays at the base settings.

**Loss**, per setting over a set of days: mean over days of (ln of median modeled growth / observed
growth)², plus 1 minus the mean over days of the median Sorensen index between modeled and observed
growth at the day's end. The first term is about how far; the second about where.

**Folds.** (A) calibrate on Roosevelt's three days, test on the six Togwotee days. (B) the reverse.
(C) calibrate on all nine for the final settings, written to `configs/fire/calibrated.yaml`. For each
test, 16 seeds, per day: growth against observed, and Sorensen against the current settings
(`p_scale` 1, `wind_c2` 0.131, substeps 1-3) and against a direction-blind baseline (the burnable cells
nearest the start, as many as observed).

**What would count.** Calibration helps if, out of sample, the typical day's growth comes within a
factor of two of observed where the current settings miss by far more, and Sorensen beats the
direction-blind baseline. If the folds pick very different settings, the calibration does not transfer
and I will say so.

**Then.** Rerun the Jackson comparison (`plan_jackson.md`: the Jackson and made-up land setups only,
same seeds) with `configs/fire/calibrated.yaml`, to see whether the policy results move.

**Limits.** Nine days of three fires, eight of them slow. Airport weather 30-45 km away. No
firefighting in the model; there was a lot on these fires, so calibrated spread will fold some of it
in. Outlines from the air; their edges and times are approximate. Fuels in six classes.

## Deviations

- The calibration and the Jackson rerun ran as planned (the rerun on commit `22ad6ef`, a clean tree in
  every manifest). Added a figure for each.
- Added after seeing the rerun: `fire_size.csv`, cells burned per year and the most homes lost, to
  explain why no fire reached a home.
