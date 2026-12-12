# Rare blow-up fires, sized from regional fire history

**Status: draft, 2026-12-11.** Written before any fire-history data is downloaded or any run made.
It becomes the plan of record once the data are approved and in hand, and before any model run.
After that, changes go under Deviations.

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

None yet.

## Data notes (11 December 2026, before anything is fitted)

- FPA-FOD and MTBS are downloaded and cut to the box (`docs/fire_history.md`, `make fire-history`).
- FIRED's release with daily outlines ends in May 2021; the release that runs to 2024 has one outline
  per fire and a non-commercial licence. So the FIRED split becomes: fit on fires that started
  2001-2014, hold out 2015 to May 2021. The FIRED file itself is still to be downloaded by hand.
- Test 4 (large-fire frequency, FIRED against MTBS) uses 2001-2020, the years all three overlap.
