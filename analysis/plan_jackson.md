# Follow-up: do the policy results change on Jackson's real land?

Written 2026-12-11, before any of these runs. **Exploratory.** How people decide is still synthetic:
the terrain, roads, buildings and some starting conditions are real, the behavior is not.

**Why.** Every grid so far ran on made-up land, where 79% of the map is forest. LANDFIRE puts forest at
about 30% of the 10 km around Jackson's town square. Three trial seeds (1-3, not used here) showed far
fewer homes lost on the real map. The full Teton County survey report also gives values its abstract
did not: above all, that 40% of homes already have at least 30 feet of clear space, where the model
starts every home with none. Either could change which policies are worth having.

**Runs.** `make jackson`: 10 km square, 1,200 homes and 30 lodgings, ten years with one fire a year, rules
and behavioral MNL (`premium_s0`), baseline plus eight policies, dry and extreme weather, 32 seeds
(12001-12032, unused so far), and four setups, all with Teton County's people:

| Setup | Land | Survey values (`configs/communities/jackson.yaml`) |
|---|---|---|
| made-up land | generic valley town | no |
| made-up land, survey | generic valley town | yes |
| real land | Jackson | no |
| Jackson | Jackson | yes |

4,608 cells in all. Outcome, effects and intervals as in `plan.md`: both weathers weighted equally,
seeds resampled, the same seeds in every setup. These worlds are larger than the small one in earlier
grids (120 homes, 4 km), so compare setups within this table, not with earlier tables.

**Questions, and what I will report whatever the answer:**

1. *How different is the fire problem?* Per setup under no policy: homes lost, people harmed, and social
   cost per household-year, with 95% intervals.
2. *Does the order of policies change?* Per backend: Kendall's tau between "made-up land" and Jackson,
   with a 95% interval, next to how well "made-up land" agrees with itself on split seeds. And which
   policy is best in each setup.
3. *Is it the land or the survey values?* Change in each policy's effect from "made-up land" to each of
   the other three setups.
4. *Do two earlier results hold?* Per setup: whether rules prefers the insurance discount to the code
   while the behavioral model prefers the code; and the rank of tourist alerts.

**Limits.** One household per 50 m cell, so 1,200 homes stand in for about 3,400 home-sized buildings.
Campgrounds, which large buildings are lodging, road capacities and bottlenecks are placeholders on
the real map too. LANDFIRE's fuel models are squeezed into six classes. The survey covers owners in
five forest-edge neighborhoods, not renters and not the town. Fire spread has not been checked
against a real fire.

## Deviations

- Added after seeing the results: `jackson_parts.csv`, social cost split into homes lost, harm, public and
  private spending, to explain why subsidies raise social cost on Jackson's land. Not one of the four
  questions.
- Otherwise run and analysed as planned, on commit `dbf2e10` with a clean tree in every manifest.
