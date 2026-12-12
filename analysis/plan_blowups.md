# Rare blow-up fires, sized from regional fire history

**Status: plan of record, locked 2026-12-11** with the data in hand and before any model run or
fit. Written as a draft before the data were downloaded; the changes forced by the data are under
Deviations, written before fitting.

## Why

Two calibrations (`plan_fire_calibration.md`, `plan_fire_calibration2.md`) bracket the problem. The
base fire settings make every fire a blow-up. Settings fitted to nine real days make every fire a
creeper that never reaches town. No setting in a 1,344-point grid fits both Roosevelt's slow days
and its 23 September run, and the airport weather was the same on the run day and the next. Losses
in places like Jackson come from such runs. They are rare, and the model's inputs do not show what
drives them. This plan stops trying to grow them out of hourly weather and instead **adds them as
rare events whose frequency and size come from the region's fire record.**

## Data (needs approval; sizes to be confirmed before asking)

| Source | What it gives here | Why it is needed |
|---|---|---|
| **FIRED** daily fire events (CU Boulder Earth Lab; MODIS burned area, 2001-2024) | For every fire, the area burned on each day | How often a fire has a run day, and how big run days are |
| **FPA-FOD** Fire Program Analysis Fire-Occurrence Database, 6th edition (USFS, 1992-2020) | Every reported fire with its final size and cause | Share of ignitions that stay tiny, which tests the model's dying single-cell fires |
| **MTBS** burned area boundaries (USGS/USFS, 1984-2024), optional | Final outline of every large fire | A longer record of large-fire frequency to check FIRED's |

All are national files; only fires inside a Greater Yellowstone box (about 42.5-46 N, 108.5-112.5 W)
would be kept. Region and years are fixed here, before looking at the data.

## Design

**Two kinds of fire event.** Each fire event in the model is one of:

1. **Ordinary** (probability 1 - q): as now. One burning cell, spread from
   `configs/fire/calibrated2.yaml`. Most die small, as most real ignitions do.
2. **Run** (probability q): an established fire runs toward the area for H hours. It starts from a
   burned patch of size A0 at the usual ignition distance, then spreads with **run settings** until
   its growth stops or the event ends.

**What the data set** (fitted on FIRED fires that started 2001-2014; 2015-2024 held out):

- **Run day:** a FIRED fire-day whose growth is in the top 5% of all fire-days in the box. This is a
  relative definition, fixed now, so no threshold is tuned on the outcome.
- **q:** the share of fires reaching FIRED's detection size (about 25 ha) that have at least one run
  day, times the share of FPA-FOD ignitions that reach 25 ha. q depends on weather preset only
  through a placeholder ratio (extreme 3x dry, normal 0). That is a judgment call, because these
  sources carry no weather. The README will say so.
- **A0:** the fire's size the day before its first run day (FIRED), drawn from that distribution.
- **Run settings:** a grid like the second calibration's, fitted so the model's 12-hour growth from
  A0 under the extreme preset matches the median and 90th percentile of run-day growth. Loss: the
  sum of squared log ratios at the two quantiles. Roosevelt 2018 is left out of the fit.

**Tests** (each reported, met or not):

1. **Run-day size, out of sample.** The model's run-day growth (median, 90th percentile) is within a
   factor of 2 of FIRED's 2015-2024 run days.
2. **Small fires.** With the ordinary settings, the share of single-cell fires passing 0.4 ha and
   40 ha is within a factor of 2 of FPA-FOD's share for the box. The ordinary settings came from
   the second calibration, so this is a check, not a fit.
3. **Where the run goes.** On Roosevelt's 23 September (left out of the fit), the run settings started
   from the morning outline beat the direction-blind guess on Sorensen, and land within a factor of 3
   on area.
4. **Large-fire frequency.** Fires over 400 ha per year in the box, FIRED against MTBS, agree within
   a factor of 1.5. If they do not, q is stated as uncertain by that much.

**Then.** Rerun the Jackson comparison (Jackson and made-up land, same 32 seeds, policies and
backends) with ordinary plus run events. Report homes lost, harm, fire size and policy effects
against the three earlier runs. Run q at half and double its fitted value as a sensitivity check,
since it is the least certain number.

**Model change** (opt-in, base unchanged): `event.run_probability` by preset, `event.run_hours`,
`event.run_start_ha` (a distribution), and `fire.run` (spread settings used during a run).

**Limits.** MODIS sees about 25 ha and above at 500 m, so small fires and day boundaries are rough.
FIRED days are satellite overpass days, not local afternoons. No weather is used to say *when* a run
happens. The model knows only that runs happen this often, this big. Firefighting is in the record,
so it is folded into every rate. Twenty-four years of one region; few runs near towns.

## Deviations

Written on 11 December 2026 after reading the three files and before any fit or model run. What had
been looked at by then: the box's FPA-FOD and MTBS summaries in `docs/fire_history.md`, FIRED's size
quantiles and largest fires, and the summary numbers below. No model output.

1. **FIRED has one row per fire, not one per day.** The file downloaded by hand is the events
   release that runs to January 2022 (MIT licence), not the daily release that ends in May 2021.
   Each row gives the fire's area, number of growth days (area over mean daily growth), its biggest
   single day and that day's date. So:
   - **Fire-days** are rebuilt per fire as its biggest day plus the other growth days at their mean.
     The top-5% threshold is taken over these: **558 ha** on the fit fires.
   - **A fire has a run** if its biggest day passes the threshold, and **run-day growth** is that
     biggest day. A fire with two run days counts once, so run days are slightly under-counted.
   - **A0**, the fire's size before its run, is estimated as the growth on other days spread evenly
     over the fire's days, times the days from ignition to the biggest day. Rough; it is only used
     to size the starting patch.
   - **Split:** fit on fires that started 2001-2014, hold out 2015 to January 2022.
2. **q is a rate, not a product of shares.** FIRED finds about 97 fires a year of 21 ha or more in
   the box, against 30 a year that reach 25 ha in FPA-FOD. FIRED also catches crop, slash and
   prescribed burns that FPA-FOD does not list as wildfires. So FIRED fires are not the subset of
   FPA-FOD ignitions that reach 25 ha, and the planned product of shares (0.056 x 0.080 = 0.0045)
   would mix the two. q is instead **FIRED run fires per year over FPA-FOD ignitions per year**,
   2001-2014: 76 / 14 over 5,207 / 14 = **0.0146**. That treats every FIRED run as a wildfire, so
   it is an upper end; the product of shares is reported as the low end. q at half and double is
   still run.
3. **Weather split.** The Jackson runs use dry and extreme weather equally, so q_dry = q / 2 and
   q_extreme = 1.5 q, keeping the planned 3x ratio and the fitted mean. Normal: 0.
4. **Where the fit runs.** The model grows each run on the Togwotee map (32 x 30 km of real
   Bridger-Teton fuels from the second calibration, no town, Roosevelt not on it), from a random
   burnable point at least 200 cells (10 km) from any edge, for 12 hours (144 ticks) under the
   extreme preset of `calibrated2.yaml`. A0 is drawn from the fit fires' estimated A0. Grid:
   p_scale (relative to calibrated2) 1, 2, 3, 5, 10; wind_c2 0.131, 0.25, 0.4; moisture of
   extinction 0.30, 0.20, 0.15; spread rate 0, 0.15, 0.3, 0.5; burn x1, x4. That is 360 settings,
   16 draws each. Loss as planned (squared log ratios at the median and 90th percentile). Ties
   within 1% of the best loss go to the slowest setting (lowest p_scale, then rate).
5. **Where the starting fire sits in the town model.** A0 is often larger than the gap the model
   leaves between ignitions and town (15 cells, 750 m). So a run's established fire is a disk of
   area A0 whose near edge is at the drawn ignition point and which lies away from town (along
   the slope of distance to development). Off-map parts are clipped: the fire came from beyond the
   map. People within `event.run_cleared_cells` of the disk have left, as before.
6. **The town map is 10 x 10 km.** A 90th-percentile run (2,700 ha in 12 hours) covers about a
   quarter of it, so on the town map a run's size is capped by the map edge. Run sizes are judged
   on the Togwotee arena; the town runs report losses.
7. **No `event.run_hours`.** Events already last 12 hours (`event.max_ticks` 144 of 5 minutes), the
   length the fit uses, so no new setting was needed. The model change is `event.run_start_ha` and
   the placement in item 5.
8. **Code fix during the fit.** The first full run of `analysis/fit_runs.py` finished the search and
   the held-out draws, then stopped on a wrong consistency check in test 3 before any test was
   computed. The check was fixed and the tests run on the saved draws (`--reuse`); nothing in the
   search was changed or rerun.

## Data notes (11 December 2026, before anything is fitted)

- FPA-FOD and MTBS are downloaded and cut to the box (`docs/fire_history.md`, `make fire-history`).
- FIRED's release with daily outlines ends in May 2021; the release that runs to 2024 has one outline
  per fire and a non-commercial licence. So the FIRED split becomes: fit on fires that started
  2001-2014, hold out 2015 to May 2021. The FIRED file itself is still to be downloaded by hand.
- Test 4 (large-fire frequency, FIRED against MTBS) uses 2001-2020, the years all three overlap.
## Results of the fit (12 December 2026)

`analysis/fit_runs.py`; numbers in `analysis/figures/fit_runs/fit.json`.

- q = 0.0146 a fire event (0.0045 by the planned product of shares). Dry 0.0073, extreme 0.0219.
- Run spread, relative to the second calibration: p_scale 2, wind_c2 0.25, moisture of extinction
  0.15, spread rate 0.3 per m/s, burn x1. On the fit draws: median 1,294 ha, 90th percentile
  2,733 ha, against FIRED's 966 and 2,705.
- **Test 1, met.** Held-out start sizes, 64 draws: median 2,138 ha and 90th percentile 4,153 ha,
  against FIRED 2015-2021's 1,288 and 4,194 (1.66x and 0.99x).
- **Test 2, half met.** Single-cell fires past 0.4 ha: 68% in the model, 35% in FPA-FOD (1.97x,
  just inside). Past 40 ha: 0.8% against 6.5% (0.12x, not met). Ordinary fires almost never grow
  large; in the model the large ones come from runs.
- **Test 3, not met.** Roosevelt's 23 September from the morning outline under the airport's hourly
  weather: 667 ha against 3,203 (0.21x), Sorensen 0.03 against 0.21 for the direction-blind guess.
  The fitted run spread is set for the extreme preset's 11 m/s wind; the airport's weather that day
  was mild and pointed elsewhere, as the second calibration found.
- **Test 4, met.** Fires over 400 ha a year, 2001-2020: FIRED 14.0, MTBS 10.1 (9.0 wildfires only),
  ratio 1.39.

## Jackson results (12 December 2026)

`make blowups`: four grids of 1,152 runs each at commit b50555e, clean tree; analysis in
`analysis/blowups.py`, outputs in `analysis/figures/blowups/`. The figure's legend was moved off the
data afterwards; no number changed.

| Jackson, no policy, means of rules and MNL | no runs (second calibration) | q/2 | q | 2q | current fire |
| --- | --- | --- | --- | --- | --- |
| Area burned a year (cells) | 25.0 | 38.7 | 43.7 | 66.8 | 1,440 |
| Homes lost a year | 0.002 | 0.005 | 0.007 | 0.007 | 1.73 |
| People harmed per ten-year run | 0.000 | 0.023 | 0.039 | 0.086 | 10.6 |

- No policy pays at q/2, q or 2q under either backend: no effect on social cost has an interval
  wholly below zero. Closest: tourist alerts, MNL, −0.04% (−0.13% to +0.001%) at q.
- Kendall's tau between consecutive settings (no runs, q/2, q, 2q) is 1.00 under both backends.
  Against the current fire: 0.50 (rules), 0.64 (MNL), unchanged from the second calibration.
- Made-up land at q: 82 cells a year against 38 without runs, homes lost 0.007 a year, no policy
  pays.
- So the plan's question, whether runs at the rate and size the region's record shows change the
  Jackson answer, gets a no within this model. Left open: start placement relative to town
  (always away from it here), spotting into town, and the 10 km map edge (item 6).
