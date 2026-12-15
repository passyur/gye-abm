# Judgment calls

The spec says to ask before building on a guess. These are the places where a default was picked to keep
moving; each is easy to change. Numbers are stable, so they can be cited. Settings named here are config fields
(`src/gye_abm/config.py`); those that are placeholders say so in their comments.

## Simulation (M0–M3)

1. **`decide_batch` RNG.** It accepts one generator *or* one per observation. The
   model passes one per agent (keyed by year and slot), so an agent's draws never
   depend on who else is in the batch.
2. **Route choice is part of the event action** (`evacuate_official` /
   `evacuate_own`), so every event decision is a single discrete choice (good for MNL).
   `evacuate_official` is masked until the agent has received a warning.
3. **Yearly decisions are split into kinds**: mitigation (at most one upgrade a
   year), insurance, tenure. Second-home owners have no stay/sell choice, per the
   spec table.
4. **Agents with no cue at all skip event decisions** (`event.decide_only_when_aware`).
   This applies identically to every backend and saves most LLM calls.
5. **Fire additions**: roads burn at a reduced rate (otherwise the street grid is a
   perfect firebreak); `spread_substeps` per weather preset (otherwise extreme
   fires top out at 0.6 km/h); burn scars that recover over 15 years.
6. **Warning-policy metric.** "Delay since first warning" *rises* when warnings
   come earlier, so the sanity test uses the *timely share* instead: the share of
   threatened agents already on the road before flames came within `flame_radius`.
   Raw delays are still reported.
7. **Code enforcement skips landlord rentals by default**
   (`policy.code.applies_to_rentals`). This is what produces "less effect on renters".
8. **Exogeneity.** Tourist counts use *expected* resident persons, and replacement
   households are drawn per (year, structure), so who moves out never shifts any
   other random draw.
9. **Python ≥ 3.12** (networkx 3.7 requires it; the spec says 3.11+).

## Synthetic survey truth (M4)

10. **Go-bag for homeowners too.** The mitigation mask now offers `go_bag` to
    homeowners without one, not only renters. This changes the simulation slightly;
    the M3 policy sanity test still passes.
11. **Evacuation is tested against wait-and-see only.** Visitors cannot prepare,
    defend or shelter, and only they can leave early. Comparing "evacuate vs
    everything else" made tourists look *more* likely to evacuate purely from the
    choice set. The `evac` check uses only respondents who chose evacuate-now or
    wait-and-see, the alternatives every type shares.
12. **Stated delay for backends is probed**: the same vignette is put again tick by
    tick until the backend evacuates, capped at `truth.delay_probe_ticks`
    (censored rows are flagged). Backends have no "how long would you wait?" call.
13. **Survey context columns are optional** in the schema (neighbors mitigated,
    subsidy, cost; vehicle, familiarity). A real survey may lack them; the
    suite marks checks that need a missing column `n/a`.
14. **Power.** `truth.n_respondents` is 4000 (not 2000) and the subsidy vignette
    levels are 0/25/50/75%. At 2000 respondents, or with subsidies capped at 50%,
    the truth itself failed the subsidy fact on its own 30% test split on some
    seeds, which would make backend comparisons on that fact meaningless.
15. **Seeds 13–16** are new streams for truth design, coefficients, choices and
    backend survey answers, so adding M4 changed no existing simulation draw.

## Behavioral backend (M5)

16. **scikit-learn instead of LightGBM.** LightGBM's macOS wheel needs Homebrew's
    `libomp`, a system install. `HistGradientBoosting` is the same algorithm family
    and ships its own OpenMP. Its models are pickled; they're loaded only after a
    hash check against the manifest.
17. **Own MNL instead of statsmodels/Biogeme.** I needed availability (choice sets
    differ by tenure and warning) and respondent-clustered SEs. It's about 80 lines
    in `backends/behavioral_models.py`, tested against simulated data.
18. **Insurance and tenure decisions are delegated to the rule backend.** The
    survey schema has no data on them. Decisions record `meta.delegate = "rules"`.
19. **One mitigation action a year.** The truth answers each action as an
    independent yes/no; the simulation allows one upgrade a year. The backend uses
    the fitted utilities as an MNL over "nothing" plus the available actions. To
    score answers given that way, the refit uses a conditional logit (picked
    automatically from the data).
20. **Event dynamics.** At an agent's first event decision, and again when the
    warning or cue level rises, a choice is drawn from the event MNL. A waiter also
    draws a delay and leaves at the nearest tick once it has passed; escalation can
    only bring that deadline earlier. Defend and shelter persist until the
    situation escalates. Configurable: `backend.behavioral.reevaluate_on_escalation`.
21. **Wait-and-see delay is defined only for those who wait** (first choice
    wait-and-see or prepare). Before, residents who chose to defend or shelter
    (staying, not waiting) hit the probe cap and flipped the tourist-delay
    effect for every backend. This changes the M4 fact suite slightly; M4
    acceptance still passes in both modes on 3 seeds.
22. **Probed delays** are now minutes from the first decision to leaving (0 for
    an immediate evacuation). The cap rose from 2 h to 6 h
    (`truth.delay_probe_ticks` 24 → 72). Rows still waiting at the cap are flagged
    censored and fitted with a Tobit (in the fact suite and refits). At a 2 h cap,
    about a third of tourist waiters were censored, and OLS lost the effect.
23. **Fitted models are git-ignored** (`models/`), like `runs/`. `make fit`
    regenerates them.

## LLM backend (M6)

24. **Model: the installed `qwen3:30b-a3b`.** The spec asks for a *small* local
    model. This one is a 30B mixture-of-experts with about 3B active parameters
    (18.5 GB) and was already on the machine. I did not download anything; a
    smaller model (e.g. `qwen3:4b`) is one `ollama pull` plus
    `-o backend.llm.model=...`.
25. **Thinking off.** qwen3 spends its whole token budget "thinking" unless told
    not to. `backend.llm.extra_body` defaults to `{"reasoning_effort": "none"}`,
    which Ollama honours; set it to `{}` for models without thinking.
26. **Fallback defaults** (`backend.llm.default_action`): no_action, keep current
    insurance, stay, wait_and_see. `wait_and_see` is the conservative event
    default, and every fallback is counted.
27. **What makes a prompt "unchanged" for reuse**: event prompts show elapsed time
    in 15-minute bins, distance in 0.5 km and neighbour shares in 10% steps
    (`backend.llm.prompt.*_bin*`). Agents are re-asked when the binned situation
    changes. A finer bin means more calls and less reuse.
28. **Distance to the fire is shown only when smoke or flames are visible**;
    otherwise agents are told they can't see the fire.
29. **httpx over the `openai` package**: smaller, and it passes server-specific
    fields (`guided_json`, `reasoning_effort`) without wrappers. The LLM cache
    (`cache/`) is git-ignored like `runs/`.

## RL, the scorecard and human-like RL (M7)

30. **Own PPO instead of Stable-Baselines3 + SuperSuit.** SuperSuit's multi-agent
    path needs a fixed set of agents that all act every step, with no action
    masks. Here households come and go, few decide at a time, every decision is
    masked, and decision times range from minutes to a year apart. About 250 lines
    of torch handle that directly. RLlib could train through the same env on HPC.
31. **Reward is the household's private view.** Insurance moves loss to the
    insurer (`insurer.coverage`, 1.0), so premiums count as a cost and insured
    losses don't. Two new placeholder costs: `costs.move_cost` ($40k owner, $5k
    renter) and `reward.harm_per_person` ($1M). The structure, contents and
    evacuation values were already in the config and unused.
32. **Moving is truncation, not termination.** With termination, leaving looks like
    escaping every future cost, and the first policy learned to move everyone. In
    the model a new household takes the home, so for the area moving is a pure cost.
33. **Discounting by time, not by step**: `gamma_year` = 0.97 per year between
    decisions. A fire tick is minutes from the next decision and a yearly decision
    months from it. GAE's lambda is still per decision.
34. **Agents that aren't deciding get a no-op** (`Action.NONE`, the only action in
    their mask). PettingZoo's parallel API wants every live agent in every step.
    `possible_agents` grows during an episode, because turnover, tourists and
    moves create agents as the run goes.
35. **Training world = evaluation world type**: `configs/experiments/rl_small.yaml`
    (the LLM pilot's small, dry world with one fire a year) on other seeds. A
    policy trained here has not seen normal or extreme weather, or the other
    templates.
36. **Sampled by default** (`backend.rl.deterministic=false`): it scored higher than
    greedy and varies less across training seeds. Both are reported.
37. **torch is a dependency group** (`rl`, installed by default). The sim, the env
    and the RL backend need only numpy; trained policies live in `models/rl/`
    (git-ignored).
38. **The scorecard world is the RL training world** (small, dry, one fire a year,
    10 years, seeds 101–105). RL is in its own world there; every other backend is
    too, since none was tuned to a world. The policy axis uses the same world (rules
    pass all 10 expectations there, as in the M3 world).
39. **Normative gap runs from random (0%) to the RL mean (100%).** Random, not rules,
    is the floor because it is the usual "no information" reference; rules land
    *below* it here, because waiting gets tourists caught.
40. **The LLM gets a laptop budget** (1 truth seed × 120 respondents, 1 world seed ×
    2 years, no policy axis), at ~1 s per decision. Its row is marked, and a truth
    row on the same 120 respondents shows what that sample can detect. On HPC, drop
    the `budget:` block in `configs/scorecard/default.yaml`.
41. **`rl_human` departs from the spec**, which uses RL only as a normative benchmark.
    It is a separate backend with its own framing in the manifest; `rl` is unchanged.
42. **Penalty in dollars per nat**, applied to every decision of every agent type. The
    four strengths come from a one-seed pilot.
43. **Anchor for insurance and moving = the rule backend**, as the survey doesn't cover
    them. Their human-likeness is an assumption.
44. **`human.lapse` = 0.001**: that share of uniform probability is mixed into the anchor,
    so the penalty stays finite where the behavioral model says "never".
45. **`rl_human` trains on the same eight policies the policy axis tests**, with other
    world seeds. It shows learned responses to known policies, not to new ones.
46. **`rl_human` is surveyed on truth seed 0 only.** The behavioral models are refit to
    each truth seed and these policies are not. This was set after a first run on all
    three seeds showed a delay error of about 25 min; the results above say what
    happens on the other two.

## Experiments (M8)

47. **RQ3's outcome is social cost**: homes, harm, mitigation, evacuation and moving, public
    and private. Premiums and subsidy payments are transfers and left out. Harm counts at
    `reward.harm_per_person` ($1M placeholder), which the sensitivity sweep varies 33-fold.
48. **Warning and alert programs cost $0** (placeholder), so their effects are gross. The
    analysis reports the program cost at which each would break even instead.
49. **The oracle minimises harm plus evacuation cost only.** It doesn't defend homes, ignores
    queues when it plans, and leaves yearly decisions to the rules. A household that nothing can
    save is not counted as regret.
50. **The main grid uses the small RL world** (80×80 cells, 120 homes, 10 years), so RL can be
    included. Its nine template × weather worlds count equally.
51. **Worlds are fixed, seeds are resampled.** Intervals say how results vary over fires and
    populations in these nine worlds, not over other places.
52. **Analysis "notebooks" are `# %%` scripts**, not `.ipynb`: they open as notebooks in VS Code
    and Jupytext, but run and diff as plain Python. Jupyter isn't a dependency.
53. **The LLM is in the probes, not the policy grid.** At about a second per decision on a
    laptop the grid would take weeks; `configs/grids/llm.yaml` and `hpc/` are ready for a GPU node
    but have never run on a cluster.

## Survey questions on premiums and real surveys

54. **The premium question is off by default** (`truth.premium_question`), so every earlier
    synthetic survey, model and run is unchanged (checked: surveys, refitted MNL coefficients and
    12 M8 runs come out identical). Its coefficient and discounts draw from their own streams.
55. **`premium_saving` = 20** per unit of saving/income, five times the cost coefficient: the same
    five-year horizon the rules use. Placeholder.
56. **The fitted premium effect comes out about 20% too weak** (mean of 6 seeds). Other effects
    are 0–13% weak as well: the truth's people differ in ways a pooled logit averages over. Not
    corrected, since a real survey would have the same problem.
57. **Models fitted before `features-v2` still load.** v2 only adds a feature, and a model is given
    just the features it was fitted with.
58. **A question answered by only some people is refused**, not filled with zeros.
59. **A real respondent's home is read from the options they were offered**, and each year starts
    from it. Backends are not scored on a history they made up.
60. **Survey weights apply to every fit, distance and bootstrap**, scaled to average 1. Standard
    errors cluster by respondent; strata and sampling stages are not modelled.

## The rerun

61. **RL networks see a policy only where it can change that agent's own costs or options**
    (`rl-features-v2`). Tourists see warning and alert policies, never a building code. Policies trained
    before this still load and still see everything.
62. **`warnings.reach` is per warning level**, with a separate draw for ready, set and go. Where all three
    go out, the 75–85% default means at least 98% of residents hear one. Surveys measure that second
    number, so the importer converts it, assuming all three levels were issued.
63. **Insurance and moving follow the survey only if it asked.** Otherwise the rule backend decides, as
    before, and the manifest says so (`fallback_decides`). Alert reach is printed as a setting and never
    applied automatically, because it should be the same for every backend compared.
64. **Part of `sensitivity2` ran on earlier commits** (2,500 of 24,576 cells, half of them just before the plan
    was committed, with the same plan hash). The code in between differs only in the RL backends, which
    that grid doesn't use; 17 cells rerun on the current code, two of them from those commits, came out
    identical.

## Teton County, Jackson and the fire model

65. **Real values live in separate setups**, not in the defaults, so every earlier result still reproduces. Use
    `configs/communities/teton_county.yaml`, with `jackson.yaml` on top for the real land.
66. **Homes can start with defensible space** (`initial_ds_p`). The default is still none for every home; Jackson uses
    the professional assessment of five forest-edge neighborhoods (60 / 31 / 9% none / basic / full) for
    the whole town.
67. **Real land is one household per 50 m cell, never on a road cell.** Jackson's 3,361 home-sized buildings
    become 1,264 home cells, of which each run uses 1,200.
68. **LANDFIRE's fuel models are squeezed into six classes**, dense timber with shrubs becoming "lodgepole".
    The table is in `fit/prepare_map.py`.
69. **Calibrated fire spread is opt-in.** `configs/fire/calibrated.yaml` cuts every fuel's `base_p` to 40%,
    raises `wind_c2` to 0.4 and sets one CA step per tick; the base defaults stay as they were, so earlier
    results reproduce. It is fitted with hourly airport weather, while model events hold a weather preset
    for up to 12 hours.
70. **Wind-driven speed is opt-in too** (`fire.spread_rate_per_ms`, unset in the base). The second
    calibration (`configs/fire/calibrated2.yaml`) also sets fuel moisture for the weather presets
    from quantiles of the nine days' hourly moisture (extreme 3.3%, dry 4.6%, normal 7.6%), in place
    of the placeholder 7 / 12 / 17%.
71. **Run events are opt-in, with placeholder settings** (`event.run_probability` empty in the base;
    `configs/fire/runs_placeholder.yaml`). A run starts as a burned patch of radius 13 cells
    (`event.run_start_radius_cells`, capped two cells short of the nearest homes), so about 130 ha,
    far smaller than Roosevelt's 3,110 ha that morning. People within 6 more cells
    (`event.run_cleared_cells`) have left before the run. Runs happen equally often in dry and
    extreme weather, and the run's spread settings come from one day of one fire.
72. **Fitted runs** (`configs/fire/runs_fitted.yaml`, opt-in). q is FIRED fires with a run day per
    FPA-FOD ignition (a rate, not the planned product of shares, which gave 0.0045; Deviation 2).
    Dry gets q/2 and extreme 1.5q, since the sources carry no weather (Deviation 3). Run days are
    the top 5% of FIRED fire-days in the box. Start patches are drawn from FIRED's size the day
    before the first run day and placed away from town, on cells at least as far from homes as the
    ignition less two. Spread settings are fitted on the Togwotee map, not Jackson's. FIRED's events
    release is used, not the daily one, so start sizes are rebuilt from event totals and growth
    (Deviation 1).
