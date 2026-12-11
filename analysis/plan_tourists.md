# Follow-up: do tourist alerts still come first with other tourists?

Written 2026-12-11, after the rerun's results (`plan2.md`) and before any of these runs.
**Exploratory.** The ground truth is synthetic.

**Why.** Tourist alerts rank first under rules, both behavioral models and human-like RL, and tourists
are about 95% of harmed households. Two placeholders behind that were in no sweep: how many tourists
there are (3 to 5 per resident) and how many warnings reach them (0.4 per warning level). No published
figure was found for the second.

**Runs.** `configs/grids/tourists.yaml`: rules and behavioral MNL (`premium_s0`), baseline plus seven
policies, three templates in dry weather, 16 settings (Latin hypercube), 24 seeds (9001-9024), 18,432
cells. Tourist reach 0.06-0.8 per level; tourists per resident 5-100% of the default. Outcome and
intervals as in `plan.md`; worlds weighted equally, seeds resampled.

**Questions, and what I will report whatever the answer:**

1. *Do alerts stay first?* Per backend: in how many of the 16 settings they have the largest effect,
   and in how many their lead over the best other policy has a 95% interval above zero. I will call the
   ranking **sensitive to the tourist placeholders** for a backend if alerts are first in fewer than 90%
   of settings (the share used in the main plan), that is in 14 or fewer.
2. *Which placeholder matters?* The change in the alerts' effect (points of social cost) per 10 points of
   tourist reach and per 10 points of tourist numbers, from a linear fit over the settings, with 95%
   intervals.
3. *What can alerts cost?* The program cost per household-year at which they break even, per setting:
   the range and the lowest value.
4. *Does money against mandates survive?* In how many settings rules prefers the insurance discount to
   the code while the behavioral model prefers the code.

**Limits.** At the top of the reach range the alerts add no reach, only the lodging briefing. Reach and
numbers vary together across settings, not one at a time. Nothing here says how many tourists hear
warnings in reality.

## Deviations

None yet.
