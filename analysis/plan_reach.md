# Follow-up: fewer people reached by warnings, and a realistic insurance discount

Written 2026-12-10, before any of these runs and before the results of `main2` or `sensitivity2`.
**Exploratory.** It tests no hypothesis of the main study, and the published values it uses have not
been adopted as defaults.

**Why.** Two placeholders look far from published figures ([sources](../docs/placeholders.md)).
Warnings reach 75-85% of residents here; surveys after two fast fires found 17% and 65%. The
insurance discount is 30% here; insurers in California average 5.65% for doing everything on the
property. Neither was swept in the sensitivity analyses.

**Runs.** `configs/grids/reach.yaml`: rules and behavioral MNL (`premium_s0`), baseline plus eight
policies, three templates in dry weather, eight levels of resident reach between 0.15 and 0.85, 40
seeds (8001-8040), 17,280 cells. Outcome, effects and intervals as in `plan.md`, with levels and
worlds weighted equally and seeds resampled.

**Questions, and what I will report whatever the answer:**

1. *Does the value of early warnings depend on how many people warnings reach?* Per backend, the
   slope of the early-warning effect on resident reach, with its 95% interval. The policy adds 10
   points of reach and triggers earlier at every level.
2. *Does reach change whether the two backends rank the policies alike?* Kendall's tau (the seven
   original policies) for the four lower and the four higher levels, and the interval of their
   difference.
3. *Does a 5.65% discount do anything?* Its effect on social cost and on owners' defensible space,
   beside the 30% discount's. "No clear effect" if the interval includes zero.

**Limits.** Surveys measure who *recalls* a warning, months or years later. Reach is the same for all
resident types within a level. Tourist reach is not varied because no figure was found.

## Deviations

Written 2026-12-11, **after** seeing the eight levels' results.

**The levels were set on a wrong comparison.** `warnings.reach` is the chance that *each* of three
warning levels (ready, set, go) reaches someone, drawn separately. The surveys measured who got any
official warning. Where all three levels are issued, the planned range of 0.15-0.85 is 39-99.7% of
people hearing something, so it misses Gatlinburg's 17%; the two surveys correspond to 0.06 and 0.30.

- **Added:** one level at 0.06, same seeds, policies and backends
  (`configs/grids/reach_low.yaml`, 2,160 cells). Reported on its own, as the effect of early
  warnings and the tau at that level. The answers to the three questions still use the eight
  planned levels only.
- The default of 0.75-0.85 is further from the surveys than "Why" says: 98% or more hear something.
- The figure's axis shows the share who hear at least one level, so the surveys can be marked on it.
