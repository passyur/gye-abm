# How common must runs be before policies pay? A sensitivity sweep

Written 2026-12-11, after adding run events (`event.run_probability`, commit `8569fc2`) and before
any sweep run. A stopgap until regional fire history sizes runs properly (`plan_blowups.md`).

**Question.** With the second calibration's fire, no fire reaches Jackson and every policy costs
more than it saves. Losses in real towns come from rare runs, and how often they happen is the
number the model lacks. So: as runs become more common, when does each policy start paying for
itself, and does the order of policies settle?

**Setup.** The Jackson comparison (`plan_jackson.md`: Teton County people on Jackson's real land,
1,200 homes, ten years, one fire a season, dry and extreme weather, 32 seeds, the nine policies, the
rules and behavioral backends). Fire settings: `configs/fire/calibrated2.yaml` with
`configs/fire/runs_placeholder.yaml` on top. The run spread is the second calibration's best fit to
Roosevelt's 23 September run alone. The start is a 130 ha established fire at the usual ignition
distance.

**Swept.** `event.run_probability`, the same in dry and extreme weather: 0.1, 0.3 and 1.0 (every
event a run). The existing `jackson_cal2` grid is q = 0, with the same seeds otherwise. Three new
grids of 1,152 runs each.

**Reported**, per q and backend:

- no-policy homes lost per year, people harmed and social cost, with 95% intervals
- each policy's effect on social cost against no policy, with 95% intervals (as `analysis/jackson.py`)
- the smallest swept q at which each policy's effect is below zero, with an interval that excludes
  zero ("pays"), or "not within the sweep"
- Kendall's tau between each q's policy order and the current-fire Jackson order, and between
  consecutive q values

**No pass marks.** This is a sensitivity check of a placeholder, not a fit. **Limits.** Run size and
start are placeholders fitted to one day. Runs happen equally often in dry and extreme weather here.
The start fire is far smaller than Roosevelt's that morning (130 against 3,110 ha), so runs are
smaller too (170-1,200 ha in a spot check).

## Deviations

- Grid names are `jackson_runs_q10`, `q30` and `q100` (q in hundredths): grid names cannot contain
  a dot. The first launch failed on this before running anything.
- **The first sweep was discarded.** Under runs almost all harm was people caught at once: in a
  probe of four seeds at q = 1, 98 of 101 people caught were caught in the first step, standing at
  the edge of the established fire when it appeared around them. A real run starts from a fire that
  has burned for hours, so the people near it have gone. Run events now clear everyone within
  `event.run_cleared_cells` (placeholder 6, the flame radius) of the start patch before the run
  (commit after `533876d`; test in `tests/test_runs.py`). With it the same probe catches 0 in the
  first step and 2 in all. The three grids were rerun with the same names and seeds; q = 0 is
  unaffected. Policy effects on social cost were the result read from the first sweep; nothing
  else was looked at besides the harm breakdown that showed the problem.
- The analysis script is `analysis/run_sweep.py` (`make run-sweep` runs it after the grids). It
  also reports no-policy fire size and losses per q (`fire_size.csv`).
