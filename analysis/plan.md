# Analysis plan (M8)

Written before the main, quality and sensitivity grids ran. Its SHA-256 goes into the manifest of
every run in those grids, so a later edit shows up as a different hash. Changes after this point
belong under "Deviations", never above it.

**The ground truth is synthetic.** Nothing here can show that a policy works in the real Greater
Yellowstone, or that any backend is realistic. It can show whether a policy conclusion depends on
how the agents are modelled, which is the question.

## What was already known

This is not a blind first look. Before writing this plan I had seen:

- the scorecard (one small world, valley town and dry, 8 paired seeds): every policy moved its
  *own target* in the expected direction under rules and the behavioral model. Earlier warnings cut
  harm under rules (4.5 fewer people per run) and hardly at all under the behavioral model
  (0.4 fewer, interval reaching zero);
- baseline runs of the nine worlds under rules and the behavioral model, with no policy in force;
- the RL and human-like RL evaluations at baseline;
- regret and calibration charts from a two-seed test of the quality grid (seeds 9001-9002, not
  reused), and the consistency and bias probes for every backend except the LLM. RQ2 is therefore
  descriptive, with no hypotheses.

I had **not** seen policy rankings by social cost. The pilot (`configs/grids/pilot.yaml`, seeds
501-510) ran every policy, but `analysis/power.py` prints only how noisy the comparisons are. Pilot
seeds are not reused. The analysis code was tested on pilot runs with the policy names shuffled
separately within each backend.

## Design

| Grid | Policies | Backends | Worlds | Seeds | Cells |
|---|---|---|---|---|---|
| `main` | baseline + 7 | 6 | 3 templates x 3 weather | 40 (1001-1040) | 17,280 |
| `quality` | baseline | 6, plus oracle replay | same 9 | 20 (2001-2020) | 1,080 |
| `sensitivity` | baseline + 7 | rules, behavioral MNL (refitted) | 3 templates, dry | 8 (3001-3008) x 32 settings | 12,288 |

Seeds per cell: the pilot puts the median 95% half-width for a policy-vs-policy difference at 40
seeds at 2.0 points of baseline social cost for rules and 1.6 for the behavioral MNL. Differences
under about 2 points will often come out "not settled"; that is a limit of the design, not evidence
of no difference.

Runs are paired: a seed gives every policy and backend the same landscape, people and fires.

**Roles.** Rules and behavioral (MNL) are the confirmatory pair. Behavioral GBT is a robustness
check on the second. RL and human-like RL are benchmarks, trained in one world (valley town, dry), so
they are out of their domain in the other eight. Plain RL was trained with no policy in force and has
never seen a subsidy, code or alert. Human-like RL was trained on these same eight policies, with
other seeds. Random is the control: whatever effect a policy has there does
not come from anyone deciding differently. The LLM is not in these grids; if
`configs/grids/llm.yaml` is run it is reported separately.

## RQ3 (headline): do policy rankings hold across backends?

**Primary outcome:** social cost per household-year: homes lost, harm to people, public and private
mitigation spending, evacuation and moving costs. Premiums and subsidies are transfers and cancel.
**Effect:** percent change against the same backend's baseline in each world, averaged over the
nine worlds with equal weight. Warning and alert programs have a placeholder cost of $0, so their
effects are gross of program cost; I also report the program cost at which each would break even.

**Primary statistic:** Kendall's tau between the two confirmatory rankings of the seven policies.
Intervals resample seeds (2,000 draws, 95%). Each backend's split-half tau is reported beside it
as a rough ceiling: two backends can hardly agree better than one agrees with itself. It uses half the
seeds, so it errs low.

| | Hypothesis | Supported if |
|---|---|---|
| H1 | The rankings agree better than chance | tau > 0 and its interval excludes 0 |
| H2 | They are not the same ranking | at least one confirmed reversal among the 21 policy pairs |
| H3 | Evacuation policies (warnings, alerts) do better under rules than under behavioral | both effects are lower under rules, and the interval of each difference excludes 0 |

**Reversal:** the two backends order a pair oppositely and *both* 95% intervals exclude zero. If
either includes zero the pair is "not settled", never "agree". With 21 pairs some false alarms are
expected, so the count of reversals is also reported at 99% intervals.

**Secondary (descriptive):** homes lost, people harmed, households' own cost; tau in each world; tau
for all other backend pairs; whether the best policy is the same; the parts of social cost each
policy moves. Any policy whose own target moves in the wrong direction is flagged, using the
expected directions in `src/gye_abm/metrics/sanity.py`.

**Sensitivity:** a Latin hypercube over seven placeholders (`configs/grids/sensitivity.yaml`). The
ranking conclusion counts as robust only if tau has the same sign in at least 90% of settings. If
it does not, the result is reported as holding only for the default placeholders. Rank correlations
between each placeholder and tau are exploratory.

## RQ1: match to people (synthetic survey)

From the scorecard's survey axis, not a new run: the six stylized facts, and how many of 28 effect
directions each backend recovers, on truth seed 0.

## RQ2: decision quality

- **Regret:** harm plus evacuation cost per aware household per fire, minus the clairvoyant
  oracle's in the same fire. RL is a second, non-clairvoyant reference in the world it was trained in.
- **Calibration:** share of fires that reach home (within one cell), by the household's worry before
  the fire. Calibrated means rising. No threshold.
- **Consistency:** chance that two independent answers to the same situation match. Not a virtue in
  itself: people are noisy too.
- **Counterfactual bias:** how often the answer changes with an attribute the truth ignores (years in
  area, household size), next to one it uses (worry). For the LLM also gender and ethnicity, read
  against a meaningless attribute (eye color). An LLM bias is claimed only if a demographic flip rate
  has an interval above the eye-color rate.
- **Cost to run:** seconds and, for the LLM, tokens per 1,000 decisions.

No hypotheses; descriptive.

## Deviations

1. **2026-12-10, before any result was read.** The first version of this plan wrongly said human-like RL
   had never seen a policy. I found that with 590 of the main grid's 17,280 runs finished, stopped the
   grid, corrected the sentence under "Roles", deleted those runs unread and started again. Nothing
   else changed.
2. **2026-12-10, after the results were read.** All three confirmed reversals (H2) involve the insurance
   discount. The synthetic survey has no premium question, so the behavioral model cannot respond to
   it. The registered test stands as reported. I added an exploratory version without that policy
   (`rq3_without_discount.csv`), and the direction table now says "mitigation unchanged" where only
   who stays insured had moved. I should have seen this before locking the plan.
3. **2026-12-10, after the results were read.** Added an exploratory check of why calibration slopes the
   wrong way (`rq2_calibration_check.csv`).
4. **2026-12-10.** The main grid hung after 7,000 runs (a worker-pool deadlock, no results affected) and
   was resumed; finished runs were kept. Every manifest carries this plan's original hash.
5. **2026-12-10.** The first LLM probe (48 situations) met this plan's rule for a gender bias on five changed
   answers. Before claiming it I ran a larger check on 200 new situations, judged by an exact McNemar
   test against eye color (rule set before it ran). It did not hold up (p = 0.69) and no bias is
   claimed. Both results are reported.
