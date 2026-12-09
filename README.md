# gye-abm

Greater Yellowstone wildfire adaptation ABM (Mesa) with swappable household
decision backends. Built to `SPEC.md` (Dec 7, 2026), milestones M0–M7.

## Status

| Milestone | State | Acceptance evidence |
| --- | --- | --- |
| M0 Scaffold | done | `make check` (ruff, mypy, pytest) green; `make noop` writes `manifest.json`; CI in `.github/workflows/ci.yml` |
| M1 World | done | 3 templates, same seed → same landscape and identical fire perimeters (`tests/test_world.py`); DS and hardening lower spread into a structure cell (unit test); `make gif` → `analysis/figures/fire.gif` |
| M2 Agents | done | 4 agent types, `Observation`, action masks (hypothesis property tests), warnings, traffic; one full-size year with one fire in ~2 s (limit 60 s) |
| M3 Rules + outputs | done | All 10 policy expectations pass under rules on 8 paired seeds, every bootstrap CI excludes zero (`make sanity`); 30-year run in ~21 s (`make test-slow`) |
| M4 Truth + validation | done | Planted-error check catches all 6 flipped facts (and all 6 switched off) on 3 seeds, each flip significant in the reversed direction, no false alarms (`make planted`, ~20 s per mode; `make test-slow`). Truth passes all 6 facts on its own held-out 30% on 4 of 4 seeds checked |
| M5 Behavioral backend | done | Fitted MNL has every truth coefficient sign (28 per seed, 3 seeds); on held-out respondents the MNL backend's answers, re-fit, recover all 84/84 signs and pass all 6 facts on 3/3 seeds (`make recovery`; slow tests). Backend-swap identity and replay tests pass for MNL and GBT (`tests/test_behavioral.py`) |
| M6 LLM backend | done | 1-year run with a local model via Ollama (`qwen3:30b-a3b`, Q4_K_M): 827 model calls, **fallback rate 0.0**, 12 min. Cached rerun: **0 model calls**, 3 s, every output table identical (`make llm-demo` twice). Fallback rate in `backend_stats.json`, the manifest and the run log |
| M7 RL backend | done | PettingZoo parallel env (passes `parallel_api_test`), parameter-shared PPO, `hpc/train_rl.slurm`. 3 training seeds × 5 held-out eval seeds: **every policy beats rules on every seed** (15/15 sampled, 15/15 greedy; also 15/15 with the harm term removed). Spread across training seeds: sd $0.25M on a mean of −$4.2M per 10-year run (CV 6%) (`make train-rl`, `make rl-eval`) |
| M8 | not started | |

The backend-swap identity test already exists (`tests/test_model.py`): (a) rules vs
random backends share landscape, population, ignitions, wind, presence and tourists;
(b) replaying one backend's decisions through a different backend reproduces the run
bit for bit.

## Run

```bash
uv sync
make test                 # fast suite (~40 s; needs no LLM server or trained model)
make test-slow            # 30-year run, policy sanity, M4, M5 held-out, M7 short training (~3 min)
make sanity               # policy direction table -> runs/policy_sanity/
make planted              # M4 acceptance -> runs/planted_error/
make facts                # stylized facts by backend -> runs/stylized_facts/
make fit                  # M5: fit MNL + GBT -> models/behavioral/truth_s0
make recovery             # M5 acceptance -> runs/behavioral_recovery/
uv run gye-run -o backend.name=behavioral -o backend.behavioral.variant=gbt --out runs
make llm-demo             # M6: 1-year LLM run (needs `ollama serve`); rerun = cache only
make train-rl             # M7: PPO, training seeds 0-2 -> models/rl/rl_small_s{0,1,2} (~16 min each)
make rl-eval              # M7 acceptance -> runs/rl_eval/
uv run gye-run -c configs/experiments/rl_small.yaml --out runs/rl
uv run gye-run -c configs/policies/subsidy.yaml -o weather=dry -o time.years=30 --out runs
```

Config is plain YAML + pydantic. Defaults live in `src/gye_abm/config.py`;
`configs/base.yaml` is generated from them (`make config`) and a test keeps the two
in sync. Every `[PLACEHOLDER]` from the spec is a config field whose comment says so
(126 of them; the PPO settings in `configs/train/ppo_small.yaml` add more). Override anything with `-o dotted.key=value`.

Each run writes `outcomes`, `yearly`, `events`, `agent_events`, `decisions` and
`agents` as Parquet, plus `manifest.json` (resolved config, git commit, package
versions, seeds, hostname, backend info).

## M4: synthetic truth and validation

**Synthetic ground truth.** Everything below tests the pipeline and whether a
backend recovers *known* patterns. It cannot show that any backend is realistic.

- `truth/schema.py`: survey schema (respondents, mitigation_actions, vignettes,
  event_logs) as pydantic rows, exported to `truth/survey_schema.json` (`make
  schema`; a test keeps it in sync). `validate_tables` also checks key uniqueness,
  that every id is a respondent, and that every action or choice is legal for that
  tenure under the same action masks the simulation uses. Real survey data goes
  through the same validator.
- `truth/model.py`: random-utility truth. Coefficients are drawn per scenario
  (sign-preserving, `truth.scenario_sd`), with person random intercepts and
  log-normal random slopes. Each stylized fact is a config switch:
  `-o truth.facts.renters_mitigate_less=flipped` (or `off`).
- `truth/facts.py`: one pass/fail test per fact from regression-adjusted
  coefficients, with respondent-clustered bootstrap CIs. A check passes when its CI
  lies wholly on the expected side of zero.
- `truth/planted.py`: flips each fact in turn on the same seed and confirms the
  suite catches it.
- `truth/bridge.py`: any backend answers the same survey design through
  `decide_batch` and the real action masks, and is scored by the same suite.

Stylized facts on held-out respondents (`make facts`, seeds 0–3 agree):

| fact | truth | rules | random |
| --- | --- | --- | --- |
| experience | pass | pass | fail |
| renters_mitigate_less | pass | **fail** | fail |
| tourists_later_worse_routes | pass | **fail** | fail |
| social_influence | pass | pass | fail |
| cost_income_subsidy | pass | pass | fail |
| vivid_cues_shrink_delay | pass | pass | fail |

The rule baseline misses two facts, and the reasons are in the rules, not the
suite:

- **Renters:** rules give renters the same threat appraisal as owners plus cheaper
  actions, so renters act *more* (adjusted coefficient ≈ +1.1).
- **Tourist routes:** the rules' official-route probability is 0.9 for tourists vs
  0.6 for residents, so tourists pick the official route *more* often (≈ +1.4).

These are now measurable gaps any fitted or LLM backend can be compared on.

## M5: behavioral backend

`fit/fit_behavioral.py` fits on the truth's *fit* split only and writes a model
directory: `mnl.json` (coefficients, cluster-robust covariance), `gbt.pkl`, and
`manifest.json` (renderer version, training-data hash, truth seed and fact
switches, split sizes, file hashes). The simulation only loads it and refuses a
model whose files or renderer version don't match. Refitting gives a
byte-identical `mnl.json` (tested).

- `render/features.py` (`features-v1`): one renderer for survey rows *and*
  `Observation`s, so a feature can't mean different things at fit time and in the
  sim (a test checks both paths give the same vector).
- **MNL (primary)**: mitigation utilities (pooled logit), an event MNL with
  availability (the action mask each respondent saw), and a log-normal
  wait-and-see delay. **GBT (check)**: the same three on scikit-learn's histogram
  gradient boosting.
- **Sampling, never argmax**: Gumbel-max draws from the agent's own generator, a
  fixed number per call.

Held-out results (3 truth seeds, 1,200 held-out respondents each):

| backend | truth signs recovered | facts passed | JSD event choice | Wasserstein delay (min) |
| --- | --- | --- | --- | --- |
| behavioral MNL | 84 / 84 | 18 / 18 | < 0.001 | 2.1 |
| behavioral GBT | 84 / 84 | 14 / 18 | < 0.001 | 2.5 |
| rules | 74 / 84 (8 wrong *and* significant) | 12 / 18 | 0.127 | 77 |
| random | 39 / 84 | 0 / 18 | 0.094 | 30 |

The GBT misses the cost-x-subsidy interaction and the renter effect on some
seeds: small, roughly linear effects that trees find less efficiently than a
logit. Rules get renters, the tourist route and tourist delay wrong in sign, the
same gaps M4 found.

## M6: LLM backend

`backends/llm.py` + `backends/llm_client.py` + `render/prompts.py`. Any
OpenAI-compatible server: Ollama on a laptop, vLLM on HPC (`backend.llm.base_url`;
`response_format=guided_json` for older vLLM).

- **Prompt** (`prompts-v1`; the template hash goes in every manifest): persona from
  attributes, memory summary, the current situation, and only the masked actions.
  The reply must match a JSON schema whose `action` enum is exactly those
  actions, enforced by the server's constrained decoding.
- **Parse failures** retry once with a corrective message. Anything still failing
  takes `default_action`, and each fallback is counted by reason (`parse`,
  `error`, `call_cap`, `cache_miss`).
- **Determinism**: temperature and seed are config values. Each request's seed is
  drawn from the agent's RNG, and every decision draws exactly three numbers.
  Replies are cached in SQLite (`cache/llm.sqlite`) keyed on the full request
  body. `cache_mode=readonly` replays a run with no GPU; archive the cache with the
  results.
- **Scale**: one batch per time step, sent as concurrent requests;
  `max_calls_per_run` caps calls. With `reuse_unchanged`, an agent whose situation
  renders the same as its last decision reuses it (logged as
  `decision_source=reuse`). Single-option decisions make no call.
- **Robustness switches** (`backend.llm.prompt`): 3 paraphrases (fixed or drawn per
  decision), shuffled option order, and `persona=false`. The variant used is
  recorded with each decision.
- Rationales are logged in `decisions.parquet` and never read by the simulation.

Pilot runs on this laptop (Ollama, 36 GB Mac), same 1-year config and seed
(`make llm-demo`, or add `-o backend.llm.model=qwen3:4b`):

| model | model calls | fallback rate | s / call | tokens / call (prompt + completion) | cached rerun |
|---|---|---|---|---|---|
| `qwen3:30b-a3b` (MoE, ~3B active) | 827 | 0.0 | 0.87 | 250 + 30 | 0 calls, 3 s |
| `qwen3:4b` (dense) | 670 | 0.0 | 0.98 | 248 + 50 | 0 calls, 2 s |

That is about **14–16 min per 1,000 agent-decisions**. The 4B model is no faster
here: it is dense and writes longer rationales. Ollama served requests mostly one
at a time; vLLM batching on a GPU will be far faster.

The two models behave quite differently on the same prompts (one seed, one fire,
so a sensitivity check, not a validation). `qwen3:4b` almost never waits
(`wait_and_see` 1% of event decisions vs 25%), so it makes fewer event decisions
and more tourists leave early. It also insures more (52% vs 33%) and moves away
after the fire far more (27% vs 3%). Model choice is a first-order modelling
decision; report results per model.

## M7: RL backend

> RL is a **normative benchmark**: it learns what is optimal under the reward, not
> what people do. The manifest, the backend info and `analysis/rl_eval.py` all say
> so. Use it as the decision-quality reference for RQ2, never as a model of behavior.

- **Reward** (`reward:` in the config, `metrics/reward.py`): minus the household's
  uninsured structure or contents loss, harm (persons caught in place or entrapped
  × `harm_per_person`), out-of-pocket mitigation, evacuation cost, insurance
  premiums and moving cost. Each has a weight, plus an optional risk-aversion term.
  The model keeps this ledger **for every backend**, so `outcomes.parquet` and
  `yearly.parquet` carry `reward_*` columns whoever decided. The ledger draws no
  random numbers, so the swap guarantee holds (tested).
- **Environment** (`rl/env.py`): a PettingZoo `ParallelEnv`. The unchanged model
  runs in a worker thread and pauses at each `decide_batch`. One step is one
  decision point (a yearly batch or a fire tick). Agents not deciding at that
  point get a mask with only the no-op. Tourists terminate when their season
  ends. Households that move or turn over are *truncated*, as are those still
  present when the run ends. Rewards from the env sum exactly to the ledger (tested).
- **Features** (`render/rl_features.py`, `rl-features-v1`): one 57-number vector
  for all decision kinds, scaled by hand. Distance to the fire is known only
  while smoke is visible, as in the LLM prompt.
- **PPO** (`rl/ppo.py`, `rl/rollout.py`): one actor-critic per agent type (parameter
  sharing within a type), masked logits, discounting by elapsed time
  (`gamma_year ** dt`), GAE, and rollouts in worker processes. Policies are saved
  as numpy weights (`rl/policy.py`), so simulation runs never import torch.
  Loading checks the feature fingerprint and the weights' hash.
- **Seeds**: training worlds use seeds from 1,000,000 up (`world_seed_base`).
  Evaluation uses seeds 101–105, which are never trained on; the config refuses
  any overlap.

Results (`runs/rl_eval/`, small dry world with one fire a year, 10-year runs, means
over 5 eval seeds; reward in $ per run, higher is better):

| backend | reward | harm events | homes lost | reward without harm |
|---|---|---|---|---|
| RL, sampled (3 training seeds) | −4.2M | 0.3 | 5.3 | −3.7M |
| RL, greedy | −4.8M | 0.9 | 4.8 | −3.1M |
| behavioral (MNL) | −18.0M | 1.2 | 22.4 | −14.8M |
| random | −22.4M | 0.0 | 10.8 | −22.4M |
| rules | −60.7M | 15.2 | 30.0 | −16.3M |

The policy never moves. It insures renters' contents (a $220 premium) but not
owners' homes: at these risk-loaded premiums, a risk-neutral owner with full
defensible space does better self-insuring. It puts in full defensible space
early, gets tourists out at the first cue, and often has homeowners defend.
Rules lose most by having tourists wait and get caught on the road.

Training on this laptop: 300 iterations × 16 five-year episodes, about 16 min per
training seed (three in parallel on 4 workers each). On HPC, `hpc/train_rl.slurm`
runs one array task per training seed.

## Judgment calls to review

The spec says to ask before building on a guess. These are the places I picked a
default to keep moving. Each is easy to change.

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

Added in M4:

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

Added in M5:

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

Added in M6:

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

## Observations from the rule baseline

- Road capacity rarely binds (peak queue ≈ 0–4). Rule agents leave spread out over
  hours. Synchronized departures (for example from an LLM backend) may change that,
  which would itself be an RQ3-relevant finding.
- Under extreme weather, harm appears (households caught in place); under normal
  weather it is near zero.

## Open questions (from the spec, still open)

Target venue and deadline; HPC system and GPUs; whether to anchor placeholder ratios
on one gateway community; which framework (PMT / PADM / other) the rule baseline
should follow.
