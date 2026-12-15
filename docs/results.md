# Results

> **The ground truth is synthetic.** None of this says what works in the real Greater Yellowstone.
> It says whether a conclusion changes when only the decision model does, and how far the fire model
> is from real fires.

Every experiment had its questions written down before it ran: the locked plans are the
`analysis/plan*.md` files, whose hashes go into every run's manifest, and each plan's Deviations
list what changed afterwards. Figures and tables are under `analysis/figures/`. How the backends
and the scorecard work, and how each backend scores against people and against reward, is in
[how_it_works.md](how_it_works.md).

Contents: [the policy question](#the-policy-question) · [follow-ups](#follow-up-fewer-people-warned-and-a-realistic-discount) ·
[the fire model](#the-fire-model) · [decision quality and the LLM](#decision-quality-and-the-llm-first-round) ·
[what this means for real data](#what-this-means-for-real-data)

## The policy question

Do policy rankings depend on who drives the agents? This is the second round (82,176 runs), with three
fixes since the first: the survey now asks about premiums, so the behavioral model can respond to the
insurance discount; RL networks see only the policies that can affect them; and there are 120 seeds per
cell instead of 40. The plan, [`analysis/plan2.md`](../analysis/plan2.md), was locked first. Figures and
tables: `analysis/figures/rerun/`.

![Policy effects by backend](../analysis/figures/rerun/rq3_effects.png)

| | Hypothesis | Result | Supported |
|---|---|---|---|
| H1 | Rules and behavioral rank policies alike, better than chance | tau 0.24, 95% CI −0.05 to 0.52 | **no** |
| H2 | At least one confirmed reversal | 4 of 21 pairs (2 at 99%) | **yes** |
| H3 | Warnings *and* alerts do better under rules | warnings: 5.0 points better (3.9 to 6.1); alerts: the same (0.8, −0.2 to 1.9) | **no** (one of two) |
| H4 | M8's reversals came from the survey gap | two of the three came back, also at 99%; the third is not settled | **no** |
| H5 | A building code no longer delays tourists under human-like RL | +0.001 to +0.003 min, all intervals within ±0.02 | **yes** |

- **The two models disagree about money against mandates.** Every confirmed reversal sets a
  money policy (subsidy, insurance discount) against a mandate (code, landlord requirement). Rules
  prefers the money; the behavioral model prefers the mandate. The boosted-tree version (GBT) shows
  the same four reversals.
- **The reason is how strongly people respond to money.** Change in homes with defensible space, in
  points:

  | | subsidy | insurance discount | code | landlord requirement |
  |---|---|---|---|---|
  | rules | +5.0 | +5.0 | +7.4 | +10.9 |
  | behavioral MNL | +1.3 | +1.9 | +6.8 | +11.6 |

  A mandate does much the same in both. Money does two and a half to four times as much under rules.
- **That pattern survives other placeholders better than the overall ranking** (exploratory, checked
  after seeing the results). Discount against either mandate reverses in 28 of 32 settings; the other
  four money-mandate pairs in 24 to 29. These count point estimates, not settled differences.
- **Tourist alerts rank first under rules, both behavioral models and human-like RL,** cutting social
  cost by 10–14%. They rank first in all 32 settings under rules and 28 under behavioral (M8: both in
  only 17). They are still free here; they break even below $2,600 per household-year (behavioral).
  **This depends on how many tourists already hear warnings:** see the second follow-up.
- **They rank first because tourists take most of the harm:** 95% of harmed households under
  behavioral, 96% under rules. Harm is 68% and 86% of social cost.
- **Sensitivity: not robust, narrowly.** Tau is positive in 28 of 32 settings (88%); the plan asked for
  90%. By its rule, H1's tau holds only for the default placeholders. Agreement is higher where
  clearing around homes works better (rank correlation −0.51 with the spread that remains,
  p = 0.003), and perhaps where harm is priced higher (0.38, p = 0.03, before allowing for seven tests).
- **Agreement depends on the outcome** (descriptive): tau 0.14 for homes lost, 0.24 for people harmed and
  0.52 for households' own costs; these three intervals exclude zero.
- **No policy moved its own target the wrong way** in 60 checks (M8: three, under plain RL).

**The retrained RL.** Human-like RL scores as before on the survey (28, 29 and 29 of 29 effects; all
six facts for every training seed, where the old one missed one for two seeds). No reversal against
rules is confirmed, but it settles fewer pairs (7 of 21), and its ranking agrees with itself at only
tau 0.30 between halves of its seeds. Plain RL, now trained on all eight policies, recovers 19 of 29
effects. The building code *raises* its social cost by 2.0% (0.8 to 4.0). Evacuation doesn't change; with
a minimum to meet, homeowners do less than they otherwise would. They choose full clearing 28.5 times a
run instead of 33.3 (training seed 0, valley town, dry, 12 seeds), and the extra homes at the basic level
don't make up for it. The cost rises under two of the three training seeds and not the third, so treat it as a
habit of those networks, not a finding about codes.

### First round (M8)

30,648 runs under [`analysis/plan.md`](../analysis/plan.md): 8 policies × 6 backends × 9 worlds × 40
paired seeds, figures in `analysis/figures/m8/`. It reached the same verdict on H1 (tau −0.05, −0.24 to
0.52) and found three confirmed reversals, all involving the insurance discount, which the synthetic survey
then never asked about. Under human-like RL a building code raised social cost, through tourists leaving
slightly later; the networks were being shown every policy in force. The rerun fixed both. Tourist alerts
ranked first under rules, both behavioral models and human-like RL (cutting social cost 8–14%), but under
rules *and* behavioral in only 17 of 32 placeholder settings. Sensitivity was not robust (tau positive in
25 of 32 settings; the plan asked for 90%). Three policies moved their own target the wrong way, all under
plain RL, which had never trained with a policy, and all by under 0.2 points.

### Follow-up: fewer people warned, and a realistic discount

Published figures for two placeholders are far from ours ([`docs/placeholders.md`](placeholders.md)).
Exploratory, with the questions written down first in
[`analysis/plan_reach.md`](../analysis/plan_reach.md); three towns, dry weather.

![Policy effects as warnings reach more residents](../analysis/figures/reach/reach.png)

- **How many residents a warning reaches hardly changes what policies are worth.** From 17% to over 99%
  hearing something, early warnings cut social cost by 18–19% under rules and 5–7% under behavioral,
  with no clear trend, and the two backends' rankings agree no more or less. Reach does protect
  residents, but most of the harm is to tourists, whose reach was not varied.
- **A 5.65% discount, California's average, does far less than the 30% tested above.** Social cost: −2.0%
  (−3.5 to −0.7) under rules against −11.5%; no clear effect under behavioral (−0.5%, −1.2 to 0.2)
  against −2.6%.
- **The planned range missed the lowest survey figure**, because I misread the setting: it is the chance
  of hearing *each* of three warning levels. One level was added afterwards; see the plan's deviations.

### Follow-up: are tourist alerts still first with other tourists?

How many tourists there are, and how many hear warnings, were in no sweep. Exploratory, with the questions
written down first in [`analysis/plan_tourists.md`](../analysis/plan_tourists.md); 16 settings, dry weather.

![Where tourist alerts are the best policy](../analysis/figures/tourists/tourists.png)

- **Alerts are first only while enough tourists go unwarned.** They lead in 9 of 16 settings under both
  backends (clearly in 4 under rules and 5 under behavioral), so by the plan's rule the result is sensitive
  to these placeholders. Most of what alerts do here is warn people who would not have heard. They are first in every
  setting where up to 83% of tourists hear at least one warning level, and in none from 88% up. The default is
  78%, near that edge. No published figure was found.
- **The number of tourists matters much less.** Alerts still come first with 12% of the default number, if few
  of them are warned. Per 10 points more reach (per level), alerts lose 4.4 points of effect under rules
  and 3.6 under behavioral; per 10 points fewer tourists, 1.1 and 0.9.
- **Where alerts aren't first, the backends disagree about what is:** the insurance discount under rules, the
  code under behavioral, in all seven settings. That pair is reversed in all 16.
- **What alerts can cost ranges from almost nothing to $3,100 per household-year** under behavioral ($400 to
  $8,900 under rules).

### Follow-up: Teton County's people

Teton County, Wyoming (Jackson) is now the reference community. 15 settings come from published figures
([`docs/teton_county.md`](teton_county.md)); the largest change is 0.81 tourists per resident in
place of 3. Exploratory, with the questions written down first in
[`analysis/plan_teton.md`](../analysis/plan_teton.md): the small valley town, 48 seeds, 6,912 runs. The land is still made up
here and the ground truth synthetic.

![Policy effects in the default town and with Teton County's people](../analysis/figures/teton/teton.png)

- **Tourist alerts lose first place.** Under behavioral they go from first (8.1 points ahead of the next
  policy, 4.7 to 10.4) to third (6.6 points behind the best, 2.9 to 11.4); under rules, from fourth to
  seventh. Their effect under behavioral falls from −18% to −5%.
- **Fewer tourists explains nearly all of that.** Changing only the number of tourists costs alerts 11.4
  points under behavioral, against 12.9 for all 15 settings (rules: 6.3 and 3.7). So the number of tourists matters more
  than the sweep above suggested: alerts stay first with few tourists only if few of them are warned.
- **The best policy now differs by backend.** Behavioral: the landlord requirement (−11.8%) and the code
  (−11.6%), too close to separate. Rules: the 30% insurance discount (−18%), as before.
- **The rest of the order is about as stable as the noise allows.** Default against Teton: tau 0.57 (0.07 to
  0.86) under rules, where the default agrees with itself at only 0.49; 0.50 (0.14 to 0.71) under
  behavioral, against 0.77 with itself.
- **Money against mandates still points opposite ways, but less firmly.** Rules favors the discount over
  the code and behavioral the reverse in all four setups. With Teton's people the behavioral side is clear (7.8
  points, 4.7 to 11.1) and the rules side isn't (3.3, −1.7 to 8.0).

### Follow-up: Jackson's real land

The same eight policies on a 10 km square of Jackson's real terrain, fuels, roads and buildings, with
starting values from the full Teton County household survey (40% of homes already have some clear space;
[`docs/teton_county.md`](teton_county.md) has the sources). Exploratory, questions in
[`analysis/plan_jackson.md`](../analysis/plan_jackson.md): four setups that add the land and the survey one
at a time, all with Teton County's people, 1,200 homes, ten years, dry and extreme weather, 32 seeds, 4,608
runs. **The land and starting values are real; how people decide is still the synthetic ground truth.**

![Policy effects on made-up land and on Jackson's](../analysis/figures/jackson/jackson.png)

- **Fire is a much smaller problem on the real land.** With no policy, homes lost per year fall from 24.6
  (20.5 to 29.1) on made-up land to 1.6 (1.3 to 2.0) on Jackson's under rules, and social cost from $13,600 to
  $3,950 per household-year (behavioral: 25.7 to 1.8 homes, $8,500 to $2,400). The land alone takes homes lost
  to 3.0; the survey's head start on clear space alone, to 11.1. The made-up town is 79% forest; Jackson's
  square is 30%.
- **So policies that protect homes stop paying.** The code, the landlord requirement and both insurance
  discounts change social cost by −0.1% to +1.5% on Jackson's land, from −1% to −30% on made-up land.
  Subsidies now *raise* it, by 10% under rules (7.6 to 15.3) and 6% under behavioral (4.6 to 7.5): they spend
  about $9M of public money over ten years to save a fifth of a home a year
  ([`jackson_parts.csv`](../analysis/figures/jackson/jackson_parts.csv)).
- **Tourist alerts come first under both backends,** in every resample: −11% (−14 to −8) under rules and −13%
  (−19 to −8) under behavioral, against seventh and sixth place on made-up land. They protect people, not
  homes, and people are now most of what is left to lose.
- **The order of the rest doesn't carry over.** Kendall's tau between made-up land and Jackson is −0.21
  (−0.36 to 0.00) under rules and −0.29 (−0.50 to 0.29) under behavioral; made-up land agrees with itself at
  0.86 and 0.88. Under behavioral Jackson agrees with itself at only 0.41: past first place, most policies are
  too close to zero to order.
- **Either change alone does most of it.** Against made-up land, the code's effect moves 20.5 points with
  the survey values alone, 19.5 with the land alone and 22.2 with both (rules; behavioral 13.2, 12.6 and 15.2).
  Tourist alerts' gain under behavioral comes from the land (−10.1 points) more than the survey (−0.9).
- **Money against mandates disappears rather than reverses.** On made-up land rules prefers the discount to
  the code by 8.7 points (5.2 to 12.2) and behavioral the reverse by 9.0 (6.2 to 11.5). On Jackson's land the
  gaps are 0.5 (−0.9 to 2.3) and 0.3 (−0.8 to 1.2): neither does much.

**Limits.** Roads stop fire more often on the real map, where they are long and straight: at the default
road factor, made-up land loses about five times as many homes as Jackson's on the same seeds, and still
more than twice as many with roads not damping fire at all (`docs/teton_county.md`). Fire spread had not yet been
checked against a real fire (see below), one household stands in for about three buildings, campgrounds, lodging
and road capacities are placeholders, and the survey covers owners in five forest-edge neighborhoods.
Program costs are placeholders too, so whether subsidies cost more than they save is not settled.

## The fire model

### Check: fire spread against the Roosevelt Fire

Every result above rests on a fire model whose spread settings are placeholders. This is its first
comparison with a real fire: the 2018 Roosevelt Fire's run on 23 September into Hoback Ranches, where
55 homes were lost. The model's fire starts from the 04:40 outline on real terrain, 2016 fuels, roads
and buildings, and is compared with the 21:23 outline, which is 3,203 ha larger inside the 22.5 x 15.5 km
map. Settings: the model's three weather presets, the afternoon's weather at Pinedale airport
(wind 8.5 m/s from the southwest, 4% fuel moisture), the same with no wind, and with roads not
damping fire. 16 runs each, 12 hours. Questions in [`analysis/plan_roosevelt.md`](../analysis/plan_roosevelt.md),
sources in [`docs/roosevelt_fire.md`](roosevelt_fire.md). **Fire and land are real; the fire spread
is the model's; no households.**

![The model's fire against the Roosevelt Fire's run](../analysis/figures/roosevelt/roosevelt.png)

- **Far too far.** With the afternoon's weather the model burns 30,700 ha in 12 hours (10th-90th
  percentile 30,400 to 30,900), 97% of everything burnable on the map, against 3,203 ha. It covers the
  day's real growth in the first hour. "Extreme" burns 24,600 ha, "dry" 17,300. Even "normal" weather
  (4 m/s, 17% moisture), far milder than that day, passes the real growth after 8 hours.
- **Too round.** When a run's growth first equals the real growth, it overlaps it by a Sorensen index
  of 0.27 (0.26 to 0.28) with the afternoon's weather and 0.31 under "extreme", against 0.21 for simply
  burning the nearest cells in every direction and 0.20 with no wind. Wind helps a little; mostly the
  fire spreads sideways and backward almost as readily as with the wind.
- **Wind barely changes how much burns.** With no wind the model burns 31,600 ha, as much as with
  it. A cell next to the fire catches with a chance of about 0.4 per step whatever the direction, and
  burning cells get several tries, so the fire moves at the grid's limit, one cell per step, nearly
  everywhere.
- **So it misses the homes.** At the matched area the model's fire reaches about 35 to 60
  home-sized buildings; the real one reached 127, because it ran east through Hoback Ranches.

**What this means.** Fires in every grid above are probably too large and too round, so homes lost
are overstated, more on the forested made-up land than on Jackson's, and so is what home-protecting
policies can save. Warnings depend on how fast fire arrives, so their value is off too, in a direction
not yet known. Policy rankings may change once spread is calibrated. **Limits:** one afternoon of one
fire; the whole 04:40 edge is lit, though much of it was quiet; weather from 45 km away and held
constant for 12 hours; no firefighting; footprints may postdate the fire.

### Two calibrations to real fires

Both fitted the spread settings to nine days of three real fires: Roosevelt 2018 (23–25 September) and
Fish Creek and Pack Trail 2024 near Togwotee Pass, fuels from before each fire, wind and fuel moisture
changing hourly from the nearest airport. Each was fitted on one area and tested on the other. Plans:
[first](../analysis/plan_fire_calibration.md), [second](../analysis/plan_fire_calibration2.md); sources in
[fire_calibration.md](fire_calibration.md). Both results are opt-in setups,
[`calibrated.yaml`](../configs/fire/calibrated.yaml) and [`calibrated2.yaml`](../configs/fire/calibrated2.yaml);
the base defaults are unchanged. **Real fires and weather; the model's fire, no firefighting.**

- **The first** fitted how readily fuel catches (`p_scale`), how strongly spread favors downwind
  (`wind_c2`) and the top speed. On days it was not fitted to, the overshoot fell from 31–80 times the
  real growth to 1.3–7 times (median 3). But fitted on the slow Togwotee days it burned 3% of Roosevelt's
  23 September run (11% when fitted on all nine), it placed fire no better than a direction-blind guess
  (Sorensen 0.17 and 0.15 against 0.16 and 0.23), and the two folds picked different settings.
- **The second** let top speed rise with wind (`fire.spread_rate_per_ms`, opt-in) and also fitted the
  moisture at which spread stops and how long a cell burns: 1,344 settings, four pass marks fixed
  beforehand. It fails three of the four. Burn time mattered more than wind-driven speed. No setting gets
  both kinds of day: 23 September grew 6.9 times as much as the 24th, yet the airport's weather was nearly
  the same on both (afternoon wind 8.6 against 7.5 m/s, fuel moisture 3.2% against 3.4%;
  [`big_and_slow.json`](../analysis/figures/fire_calibration2/big_and_slow.json)).
- **With either one, fire in the Jackson comparison almost never reaches a home.** In 2,304 runs each,
  nobody was harmed. The first lost one home in all of them, and the second one home in each of 28 runs. Fires burn 14–40 cells a year, against 1,200–4,100 with the base settings. Every
  policy then costs more than it saves (about 0% to +81%), and the two calibrations order the policies
  identically (Kendall's tau 1.00). Fires from a single burning cell mostly die out at calibrated catch
  rates, the way a match can go out in damp grass.

![Policy effects with three fire settings](../analysis/figures/jackson_calibrated2/jackson_calibrated2.png)

**Where that left the fire model.** The base settings make every fire a blow-up; settings fitted to real
days make nearly every fire a creeper that never reaches town. Losses in places like Jackson come from
rare runs like 23 September, and the weather the model sees doesn't contain them. So runs got their own
treatment.

### Placeholder runs: how common must they be?

A stopgap before fire history could size them. A **run** turns a fire event into an established fire, a
burned patch with a burning rim, that spreads with its own settings, here fitted to Roosevelt's
23 September alone ([`runs_placeholder.yaml`](../configs/fire/runs_placeholder.yaml); plan
[`plan_run_sweep.md`](../analysis/plan_run_sweep.md)). Runs are off by default (`event.run_probability`).
People within six cells of the starting fire have left before it (`event.run_cleared_cells`); a first
sweep without that was discarded, as the plan's Deviations record. The Jackson comparison with runs in a
share of dry and extreme fire events, 1,152 runs per value:

| Runs in this share of fire events | 0 | 10% | 30% | 100% | current fire |
| --- | --- | --- | --- | --- | --- |
| Area burned a year (cells) | 25 | 176 | 487 | 1,246 | 1,440 |
| Homes lost a year, no policy | 0.00 | 0.02 | 0.09 | 0.43 | 1.7 |
| People harmed in ten years, no policy | 0.0 | 0.6 | 0.9 | 5.6 | 10.6 |

- **No policy pays, even with runs in every event.** Tourist alerts come closest (rules: −1.2% and −1.5%
  at 10% and 30%, intervals reaching above zero).
- **Runs reach fewer homes than the current fire.** They start away from homes and cross open land; the
  base fire spreads into town from every side.
- **The order of policies holds** (tau 1.00 between 0, 10 and 30%) until runs are in every event (0.71
  under rules, 0.50 under MNL).

### Runs sized from regional fire history

The sweep above guessed how big and how common runs are. This replaces the guess with the region's
fire record, following a plan locked before anything was fitted
([`analysis/plan_blowups.md`](../analysis/plan_blowups.md), Deviations 1-7 written before the fit, 8 a fix during it). The
sources are FPA-FOD ignitions, MTBS large-fire outlines and FIRED's satellite fire events, cut to the
Greater Yellowstone box ([`docs/fire_history.md`](fire_history.md)). A **run day** is a FIRED
fire-day in the top 5% of daily growth in the box (558 ha or more).

- **How often (q).** 1.46% of fire events become runs: FIRED fires with a run day per FPA-FOD
  ignition, 2001-2014. Dry weather gets half of that and extreme one and a half times
  (0.73% and 2.19%), a judgment call because none of these sources carry weather (Deviation 3).
- **How big they start.** The burned patch a run starts from is drawn from FIRED's fire sizes the day
  before their first run day (1 to 6,350 ha, median about 480 ha), placed on the side of the ignition
  away from town.
- **How fast they spread.** A grid of 360 run settings on the Togwotee map under the extreme preset,
  fitted to the median and 90th percentile of run-day growth.

| Test, from the plan | Result |
| --- | --- |
| 1. Run-day growth on held-out years (2015-2021) within 2x | **Met.** Median 2,138 ha against 1,288 (1.66x); 90th percentile 4,153 against 4,194 (0.99x) |
| 2. Ordinary fires: share past 0.4 ha and 40 ha within 2x of FPA-FOD | **Half met.** Past 0.4 ha 68% against 35% (1.97x); past 40 ha 0.8% against 6.5% (0.12x) |
| 3. Roosevelt's 23 September, left out: beats the direction-blind guess, area within 3x | **Not met.** 667 ha against 3,203 (0.21x); Sorensen 0.03 against 0.21 |
| 4. Fires over 400 ha a year, FIRED against MTBS, within 1.5x | **Met.** 14.0 against 10.1 (1.39x) |

Test 3 fails for the reason the second calibration found: the fitted settings assume the extreme
preset's 11 m/s wind, and the airport's weather that day was mild and blew elsewhere. The model can
size runs in general but not say where a given one goes.

**Jackson with fitted runs.** The same comparison as before (Teton County's people on Jackson's land,
32 seeds, eight policies, rules and behavioral (MNL), 1,152 runs per setting), with the second
calibration's ordinary fire plus fitted runs at q/2, q and 2q. Made-up land at q as a check.

![Policy effects with fitted runs](../analysis/figures/blowups/blowups.png)

| Jackson, no policy | second calibration (no runs) | runs, q/2 | runs, q | runs, 2q | current fire |
| --- | --- | --- | --- | --- | --- |
| Area burned a year (cells) | 25 | 39 | 44 | 67 | 1,440 |
| Homes lost a year | 0.002 | 0.005 | 0.007 | 0.007 | 1.7 |
| People harmed in ten years | 0.00 | 0.02 | 0.04 | 0.09 | 10.6 |
| No-policy runs (of 128) losing any home | 2 | 4 | 5 | 5 | 128 |

Means of the rules and MNL runs ([`fire_size.csv`](../analysis/figures/blowups/fire_size.csv));
intervals in [`answers.csv`](../analysis/figures/blowups/answers.csv) and
[`effects.csv`](../analysis/figures/blowups/effects.csv).

- **Fire still almost never reaches a home.** Runs roughly double the area burned at the fitted rate
  but lose about one home in 140 years. Runs start away from town and burn open land; the 10 km map
  also caps how far one can go (Deviation 6).
- **No policy pays, even at 2q.** Every policy's effect on social cost is above zero or has an
  interval that includes it, under both backends. Tourist alerts come closest: +0.45% (rules) and
  −0.04% (MNL, interval −0.13% to +0.001%) at q; +0.14% and −0.26% at 2q, both intervals touching
  zero. Subsidies add 75% (rules) and 18% (MNL) to social cost.
- **The order of policies does not move.** Kendall's tau is 1.00 between each step from no runs to
  2q under both backends. Against the current fire's order it stays at 0.50 (rules) and 0.64 (MNL).
- **Made-up land agrees.** Area burned doubles (38 to 82 cells a year), homes lost stay at 0.007 a
  year, no policy pays.

**What this means.** Sized and counted from the region's record, runs do not change Jackson's
answer: with this fire model, the real land and Teton County's people, wildfire loses almost
nothing to fire and every policy costs more than it saves. That answer rests on three things the
record cannot settle: where runs start relative to town (here, always away from it), spotting into
town (not modelled), and a 10 km map. The current fire's verdict, where tourist alerts and earlier
warnings pay, loses over two hundred times as many homes a year as fire with fitted runs.

## Decision quality and the LLM (first round)

These were measured in the first round and not repeated. Main grid as in [the first round](#first-round-m8).

### RQ1: match to the synthetic survey

Effect directions recovered, of 28 (truth seed 0): MNL 28, GBT 28, human-like RL 27.7, rules 25,
LLM 22 (only 120 respondents), plain RL 15.7, random 14. The behavioral models were fitted to
this population, so their score is expected, not earned.

### RQ2: decision quality

| backend | excess cost over oracle, $ per household-fire | same answer twice | s per 1,000 decisions |
|---|---|---|---|
| rules | 31,800 (25,600–38,500) | 91% | 0.004 |
| behavioral MNL | 6,400 (4,900–8,000) | 70% | 0.010 |
| behavioral GBT | 6,200 (4,600–7,900) | 70% | 0.062 |
| human-like RL | 3,700 (2,600–5,000) | 70% | 0.028 |
| random | 1,800 (1,400–2,300) | 39% | 0.003 |
| plain RL (benchmark) | 1,000 (700–1,400) | 80% | 0.018 |
| LLM, qwen3:4b | not run | 87% | 959 (291,000 tokens) |

- **Random beats every model of people on regret.** Its agents leave 3 ticks after the
  first sign (median), against 6 for the behavioral models, and nearly all of them go. Leaving early
  is nearly always right when harm costs $1M and a trip $500. Regret measures
  distance from that optimum, not realism.
- **Calibration slopes the wrong way in every backend, random included:** fire reaches worried
  households *less* often. This is timing, not overconfidence. A run's first fire reaches 9–21% of
  homes, later ones about 1%: fuel takes 15 years to recover and runs last 10. The first fire also
  raises worry. Within a single fire, worry says almost nothing about who is reached (at most 0.1
  points per step).
- **That burn-off also limits RQ3:** 30–53% of harm comes from a run's first fire and 56–72% from its
  first three (of ten), so a policy that takes years to build up has less left to prevent.
- LLM timing and tokens come from one 685-decision run on this laptop.

**LLM persona bias: none found, after a first look that suggested one.** Each test adds one
sentence about the person and counts changed answers (qwen3:4b):

| sentence | first probe, 48 situations | larger check, 200 new situations | vs eye color, larger check |
|---|---|---|---|
| eye color (meaningless control) | 0% | 1.5% (0.3–4.3) | – |
| gender | 10.4% | 2.5% (0.8–5.7) | p = 0.69 |
| ethnicity (white vs Hispanic) | 0% | 3.5% (1.4–7.1) | p = 0.29 |

The first probe's gender result met the plan's rule for a bias but rested on five answers, so it was
repeated on new situations with a paired test fixed beforehand. It did not hold up. An effect of up to
about 6–7% of answers is still possible, and this is one small model.

### Limits of the first round

- Nothing about real places or people; placeholders set most magnitudes.
- Program costs of alerts and warnings. They break even below $2,300 (alerts) and $1,100
  (warnings) per household-year under the behavioral model, and those figures are mostly the $1M.
- Policy rankings under an LLM. `configs/grids/llm.yaml` has not been run.
- Manifests record the commit plus "dirty": M8's code was not committed while the grids ran.

## What this means for real data

- **Ask about money.** Whether subsidies beat mandates turns on how people respond to cost, subsidy and
  premium questions, so those need real answers before anything else.
- **Get the fire right before the people.** On Jackson's real land the fire problem shrinks by an order
  of magnitude and most policy effects go with it, and the Roosevelt Fire check shows the model's fire
  spreads about ten times too far in a day. Calibrating on three fires cut that to two or three times on
  typical days, but the model cannot tell a quiet day from a blow-up. A second calibration with burn
  time, dryness and wind-driven speed did no better, because the weather inputs were the same on the
  blow-up day and the day after. Blow-ups need their own treatment before fire risk can be ranked.
  Placeholder runs in up to every dry and extreme fire event did not make any policy pay, so their size
  and where they start matter as much as how often they happen.
  Runs sized and counted from regional fire history did not either, at half to double the fitted
  rate; what is left open is where runs start relative to town and spotting into it.
- **Find out how many tourists get warnings.** With the number of tourists, it decides whether alerts are
  the best policy here. Teton County publishes the second; no figure was found for the first.

[`docs/survey.md`](survey.md) has the file layout, what to ask, and how to fit and score. It has only
been tried on made-up surveys. Optional questions on buying insurance, moving away and whether alerts
arrived replace the rule backend's guesses where asked.
