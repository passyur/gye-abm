# Analysis plan 2: RQ3 again, with the insurance gap closed

Written before the `main2`, `sensitivity2` and `rl_seeds` grids ran. Its SHA-256 goes into the
manifest of every run in those grids. Changes after this point belong under "Deviations", never
above it. The first round is in [`plan.md`](plan.md).

**The ground truth is synthetic.** Nothing here can show that a policy works in the real Greater
Yellowstone, or that any backend is realistic. It can show whether a policy conclusion depends on
how the agents are modelled, which is the question.

## Why again

Two faults in the first round (M8) affected its answers:

1. **The survey never asked about premiums**, so the behavioral model could not respond to the
   insurance discount. All three confirmed reversals involved that policy.
2. **The RL networks saw every policy in force, whoever they were.** Two of three human-like
   policies learned to evacuate tourists later when a building code was in force.

Its design was also thin: at 40 seeds most policy pairs came out "not settled".

## What changed

| | First round | This round |
|---|---|---|
| Behavioral model | `truth_s0`, no premium question | `premium_s0`, same survey plus the premium question |
| RL inputs | every policy shown to everyone | a policy is shown only where it can change that agent's own costs or options |
| Human-like RL | stays close to `truth_s0` | retrained to stay close to `premium_s0` |
| Plain RL | trained with no policy in force | retrained on all eight policies |
| Seeds per cell | 40 | 120 |
| Sensitivity | 32 settings, 8 seeds | 32 new settings, 16 seeds; premium effect swept with the other mitigation effects |

Rules, random, the worlds, the policies, the outcome and every placeholder are the same. The fitted
evacuation and waiting-time models are identical to the first round's (checked); only mitigation
differs.

## What was already known

This is not a blind look. I had seen:

- all first-round results, including the rankings under every backend. Rules and random have not
  changed, so for them this round is a replication on new seeds;
- that under the new behavioral model the discount raises mitigation by about 2.4 points among
  homeowners (valley town, dry), and that homes lost fell slightly but not clearly;
- that hiding the code from tourists removes the extra evacuation delay in the *old* human-like
  policies (seeds 1001-1040, valley town, dry);
- the retrained RL policies' training curves.

I had **not** seen any policy's effect on social cost under the new behavioral model or the
retrained RL. The analysis code was tested on first-round data only.

## Design

| Grid | Policies | Backends | Worlds | Seeds | Cells |
|---|---|---|---|---|---|
| `main2` | baseline + 7 | 6 | 3 templates x 3 weather | 120 (4001-4120) | 51,840 |
| `sensitivity2` | baseline + 7 | rules, behavioral MNL (refitted) | 3 templates, dry | 16 (6001-6016) x 32 settings | 24,576 |
| `rl_seeds` | baseline + 7 | human-like RL x 3 training seeds, RL x 3 | valley town, dry | 120 (7001-7120) | 5,760 |

No seed was used before, in training or evaluation. From the first round's spread, 120 seeds should
bring the median 95% half-width of a policy-vs-policy difference to about 1.3 points of baseline
social cost under rules and 0.8 under the behavioral MNL. A single backend would then settle a true
2-point gap about 92% of the time (62% at 40 seeds), and a 1-point gap about half the time.

**Roles** are as before: rules and behavioral MNL are the confirmatory pair; GBT is a robustness
check; RL and human-like RL are benchmarks, out of their domain in eight of nine worlds; random is
the control.

## Tests

Outcome, effect, intervals, Kendall's tau and "reversal" are defined as in `plan.md`.

| | Hypothesis | Supported if |
|---|---|---|
| H1 | The rankings agree better than chance | tau > 0 and its 95% interval excludes 0 |
| H2 | They are not the same ranking | at least one confirmed reversal among the 21 policy pairs |
| H3 | Evacuation policies (warnings, alerts) do better under rules than under behavioral | both effects are lower under rules, and the interval of each difference excludes 0 |
| H4 | The first round's reversals came from the survey gap | none of its three pairs (discount vs subsidy + landlords, vs code, vs landlord requirement) is a confirmed reversal again |
| H5 | The code no longer reaches tourists under human-like RL | for all three training seeds, the 95% interval of the change in tourists' evacuation delay lies within 0.1 minutes of zero (`rl_seeds`) |

H1 to H3 are the first round's, unchanged. The first round found H3 half true (warnings yes, alerts
no), so I expect it to fail again as written; both differences are reported separately.

H4 can pass because the pairs became "not settled" rather than because the order now agrees. I report
which, and will not call the rankings the same on that basis.

H5 uses delay, not social cost, because social cost in one world is too noisy to tell: the old policy,
which had the fault, would have passed a social-cost test at 40 seeds. The old policies' changes were
+0.19, +0.16 and -0.02 minutes. The change in social cost is reported beside it.

With 21 pairs some false alarms are expected, so reversals are also counted at 99% intervals.

**Sensitivity:** as before, the ranking conclusion counts as robust only if tau has the same sign in
at least 90% of the 32 settings. Otherwise it is reported as holding only for the default
placeholders.

**Descriptive:** homes lost, people harmed, households' own cost; tau per world and for other
backend pairs; wrong-direction flags; spread across RL training seeds.

## Not repeated

RQ1 and RQ2. The evacuation model did not change, so neither do the behavioral rows there. The
retrained RL policies are scored against the survey separately, as a check on their training.

## Deviations

Written 2026-12-11, after the results.

- **Two sweep batches ran on earlier commits.** 1,250 of `sensitivity2`'s 24,576 cells ran just before this
  plan was committed and 1,250 just after; the rest ran on the same commit as the other grids. All carry
  this plan's hash. The code in between differs only in the RL backends, which the sweep does not use,
  and 17 cells rerun on the current code came out identical.
- **Added, exploratory:** `analysis/money_vs_mandates.py`, after seeing that every confirmed reversal sets a
  money policy against a mandate.
- **Follow-up:** `plan_reach.md`, planned before these results were read.
