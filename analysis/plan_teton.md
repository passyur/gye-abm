# Follow-up: do the policy results change with Teton County's people?

Written 2026-12-11, after the rerun and the two follow-ups and before any of these runs.
**Exploratory.** The ground truth is synthetic, and so is the land: this is the generic valley town
with Teton County's people in it.

**Why.** The setup `configs/communities/teton_county.yaml` replaces 15 settings with values derived
from published figures (`docs/teton_county.md`). The largest change is tourists: 0.81 per resident
instead of 3. Before anyone builds on the setup, we should know whether the main results survive it.

**Runs.** `make teton`: the small world (120 homes), rules and behavioral MNL (`premium_s0`), baseline
plus eight policies, dry and extreme weather, 48 seeds (10001-10048, unused so far), and four setups:

| Setup | What it is |
|---|---|
| default | the valley town as in every earlier grid |
| default, Teton's tourists | default, with 0.81 tourists per resident |
| Teton | the new setup |
| Teton, sign-ups | Teton, with residents' reach at 0.27 per warning level, so that 61% hear at least one |

61% is the share of households signed up for evacuation notices in a survey of high-risk communities
in five western states, Teton County's among them. It stands in for a missing local figure.
6,912 cells in all. Outcome, effects and intervals as in `plan.md`: both weathers weighted equally,
seeds resampled, the same seeds in every setup.

**Questions, and what I will report whatever the answer:**

1. *Does the order of policies change?* Per backend: Kendall's tau between the default's order and
   Teton's, with a 95% interval, next to how well the default agrees with itself on split seeds. And
   which policy is best in each setup.
2. *Do tourist alerts stay first?* Per setup and backend: their rank, and their lead over the best
   other policy with a 95% interval.
3. *How much of the change is tourists alone?* Change in each policy's effect from default to
   "default, Teton's tourists", next to the change from default to Teton.
4. *Does money against mandates survive?* Per setup: whether rules prefers the insurance discount to
   the code while the behavioral model prefers the code, and whether both differences have 95%
   intervals that exclude zero.

**Limits.** The behavioral model was fitted on the default population's synthetic survey, so it does
not know Teton County's people either. Costs, premiums, home values, warning reach for tourists and
everything about the land stay placeholders. Commuters (about 11,000 a day in summer) and day visitors
are not in the model.

## Deviations

None yet.
