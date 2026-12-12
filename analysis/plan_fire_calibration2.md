# Calibrating fire spread again, with spread that answers to wind and dryness

Written 2026-12-11, after the first calibration (`plan_fire_calibration.md`) and before any run of
this one. The first calibration cut the overshoot from about 50x to 2-3x on typical days, but missed
Roosevelt's 23 September run (3-11% of its growth). It placed fire no better than a direction-blind
guess, and its two folds disagreed. With it, fires in the Jackson comparison started from one cell
stayed at 4-8 ha a year and almost never reached a home. The diagnosis: weather barely moved spread.
Fuel moisture of 3% against 8% changed catch rates by about a fifth, and the top speed was a fixed
number of CA steps per weather preset.

**Model change** (`gye_abm.world.fire`, opt-in; with it unset the model is exactly as before):

- `fire.spread_rate_per_ms`: when set, each 5-minute tick runs 1 + rate x wind speed (m/s) CA
  steps, with the fraction carried to the next tick, capped at `spread_rate_max` (8). Top speed
  then rises with wind instead of being fixed per preset.
- `fire.moisture_extinction` already existed (0.30). Calibrating it lower makes dry afternoons burn
  and damp nights stall: spread falls off linearly to zero at this moisture.

**Data and how a day is run**: as in the first plan. The same nine days (Roosevelt 23-25 Sept 2018;
Fish Creek 4-8 Sept and Pack Trail 5 Oct 2024), the same crops, the same hourly airport weather and
moisture from humidity and temperature. Wind speed now also sets the CA steps per tick each hour.

**A warning written before the runs.** Roosevelt's 23 and 24 September had nearly the same afternoon
weather at Pinedale: median wind 8.6 against 7.5 m/s and fuel moisture 3.2% against 3.4%. Yet they
grew 3,203 against 461 ha. Weather alone may not separate them. Fuels, the shape of the fire front and
firefighting may. Afternoon winds on the Togwotee days were 2-6 m/s, and Pack Trail's 8.4.

**What is calibrated**, on a grid fixed now:

- `p_scale`, multiplying every fuel's `base_p`: 0.1, 0.15, 0.2, 0.3, 0.4, 0.6, 1.0
- `wind_c2`: 0.131, 0.25, 0.4
- `moisture_extinction`: 0.30 (now), 0.20, 0.15, 0.12
- `spread_rate_per_ms`: 0 (one step per tick), 0.15, 0.3, 0.5
- `burn`, multiplying every fuel's `burn_ticks` (how long a cell burns): 1, 4, 16, 48

1,344 settings, 4 seeds each during the search. `wind_c1` and everything else stay at the base
settings.

**Loss, folds and tests**: as in the first plan. (A) fit on Roosevelt, test on Togwotee; (B) the
reverse; (C) fit on all nine for the final settings, written to `configs/fire/calibrated2.yaml`. Each
test uses 16 seeds and compares four settings on the test days: the current settings, the first
calibration (`configs/fire/calibrated.yaml`), the new pick, and the direction-blind baseline.

**What would count.** Each is judged separately and reported whether met or not:

1. Out of sample, the typical day (median over test days of |ln ratio|) is within a factor of 2, in
   both folds.
2. Roosevelt's 23 September is within a factor of 3 when Roosevelt is out of sample (fold B).
3. Mean Sorensen on the test days beats the direction-blind baseline, in both folds.
4. The folds agree: their picks are within one grid step of each other on every setting.

**Settings for the full model.** Model events hold one weather preset for up to 12 hours, so the
presets' fuel moisture has to be put on the same footing as the hourly moisture used here. In
`calibrated2.yaml`, presets take quantiles of hourly moisture over the nine days' hours: extreme is
the 10th percentile, dry the 25th, normal the median. Preset winds stay at 4, 7 and 11 m/s. These are
fire days, so the quantiles lean dry. Holding them for 12 hours with no night is a simplification
the model already makes.

**Single-ignition check** (descriptive, no pass mark). On both maps, 64 single-cell ignitions at
random burnable cells (fixed seed), 12 hours under each preset in `calibrated2.yaml`. Report the
share that grow past 1 ha and the median and 90th percentile area. This checks the failure seen in
the Jackson rerun, where single-cell fires died out.

**Then.** Rerun the Jackson comparison (Jackson and made-up land, same seeds, policies and backends)
with `configs/fire/calibrated2.yaml`. Report the no-policy losses, fire size, policy effects and the
order of policies against both earlier runs.

**Limits.** As in the first plan, plus: nine days give little to pin four settings on; one fast day.
`moisture_extinction` works through a straight line in moisture, not Rothermel's damping curve.

## Deviations

- **Changed before the calibration ran: burn duration added, `p_scale` grid moved down.** The first
  version of this plan (commit `e93ef26`) did not calibrate burn duration. Before the search, spot
  checks of a few settings on three days showed the problem. With a lower `moisture_extinction`,
  fires whose day starts at night (Roosevelt's starts at 04:40) went out before the afternoon,
  because a cell burns for only 1-4 CA steps (5-20 minutes); real fire edges smoulder overnight.
  Burning 4-48 times longer kept them alive and let the model produce a big run, but then needed
  lower spread scales. So `burn` was added and `p_scale` moved from 0.2-1.5 to 0.1-1.0. This was
  decided from those spot checks, not from the search.
- Otherwise run and analysed as planned: the calibration on commit `3889440`, the Jackson rerun on
  `59bbe96` (a clean tree in every manifest). Added a figure for each.
- Added after seeing the results: the figure's note that the first calibration's settings were
  fitted on all nine days, so they are not out of sample in it; and a check of whether any setting
  in the grid fits both Roosevelt's slow days and its big run (none does), reported in the README.
