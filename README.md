# gye-abm

Greater Yellowstone wildfire adaptation ABM (Mesa) with swappable household
decision backends. Built to `SPEC.md` (Dec 7, 2026), milestones M0–M8.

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
| M8 Experiments | done | 30,648 runs in three grids (`make experiments`), every manifest carrying the hash of the locked `analysis/plan.md`. `make figures` deletes and redraws all figures and tables from the raw outputs, byte for byte the same each time (`checksums.json`). Slurm scripts are written but **have never run on a cluster** |
| Rerun of RQ3 | done | 82,176 more runs in three grids under a second locked plan (`analysis/plan2.md`), with the insurance gap and an RL input fault fixed. **Start here for results:** [Rerun](#rerun-the-policy-question-again) |
| Jackson follow-ups | done | Exploratory, plans written before the runs: Teton County's people (6,912 runs) and Jackson's real land and household survey (4,608 runs). [Teton](#follow-up-teton-countys-people), [Jackson](#follow-up-jacksons-real-land) |
| Fire spread vs a real fire | done | The 2018 Roosevelt Fire's run into Hoback Ranches, plan written before the runs. **The model's fire spreads far too fast and too evenly:** [check](#check-fire-spread-against-the-roosevelt-fire) |
| Fire calibration | done, partly | Nine days of three real fires, plan written before the runs. Cuts the overshoot from about 50x to 2-3x on typical days, but misses the one big run and places fire no better than a direction-blind guess. With it, fire in the Jackson comparison almost never reaches a home: [calibration](#calibration-fire-spread-fitted-to-three-real-fires). Opt-in: `configs/fire/calibrated.yaml` |
| Second fire calibration | done, fails 3 of 4 tests | Adds burn time, dryness and wind-driven speed. Still cannot get both the slow days and the big run; no setting in its grid does, and the weather inputs were the same on the big day and the next. Fire in the Jackson comparison still almost never reaches a home: [second calibration](#second-calibration-burn-time-dryness-and-wind-driven-speed). Opt-in: `configs/fire/calibrated2.yaml` |
| Run-frequency sweep | done, placeholder runs | Opt-in run events (an established fire making a big push) with placeholder settings from one day of the Roosevelt Fire. With runs in up to every dry and extreme fire event, no policy pays for itself in Jackson, and the order of policies holds until runs are in every event: [sweep](#sweep-how-common-must-runs-be-before-policies-pay). Opt-in: `configs/fire/runs_placeholder.yaml` |
| Runs from fire history | done, 2 of 4 fit tests met, 1 half met | Run events sized and counted from regional fire history (FIRED, FPA-FOD, MTBS), plan locked before fitting. Runs come in 1.5% of fire events; with them, fire in the Jackson comparison still almost never reaches a home, no policy pays, and the order of policies does not change from half to double that rate: [runs](#runs-sized-from-regional-fire-history). Opt-in: `configs/fire/runs_fitted.yaml` |

The backend-swap identity test already exists (`tests/test_model.py`): (a) rules vs
random backends share landscape, population, ignitions, wind, presence and tourists;
(b) replaying one backend's decisions through a different backend reproduces the run
bit for bit.

## Run

```bash
uv sync
make test                 # fast suite (~2 min; needs no LLM server or trained model)
make test-slow            # 30-year run, policy sanity, M4, M5 held-out, M7 short training (~5 min)
make sanity               # policy direction table -> runs/policy_sanity/
make planted              # M4 acceptance -> runs/planted_error/
make facts                # stylized facts by backend -> runs/stylized_facts/
make fit                  # M5: fit MNL + GBT -> models/behavioral/truth_s0
make fit-premium          # the same, from a survey that also asks about premiums -> models/behavioral/premium_s0
uv run python fit/example_survey.py surveys/example     # a made-up survey folder; see docs/survey.md
make recovery             # M5 acceptance -> runs/behavioral_recovery/
uv run gye-run -o backend.name=behavioral -o backend.behavioral.variant=gbt --out runs
make llm-demo             # M6: 1-year LLM run (needs `ollama serve`); rerun = cache only
make train-rl             # M7: PPO, training seeds 0-2 -> models/rl/rl_small_s{0,1,2} (~16 min each)
make rl-eval              # M7 acceptance -> runs/rl_eval/
make train-human          # rl_human: 4 penalty strengths x 3 training seeds -> models/rl/rl_human_k*/ (several hours)
make human-tradeoff       # what acting like people costs (after the scorecard) -> runs/scorecard/human_tradeoff.png
make scorecard            # every backend on the same axes -> runs/scorecard/scorecard.md
make scorecard-figure     # the scorecard as a figure (after both above) -> analysis/figures/scorecard/
uv run python analysis/scorecard.py --skip-family llm   # all but the LLM (~3 min)
make pilot                # M8: seeds per cell and cost, blind to which policy wins (~10 min)
make experiments          # M8: the three grids and the non-LLM probes (~70 min on 14 cores; resumes where it stopped)
uv run python analysis/decision_quality.py --backends llm        # M8: LLM probes (needs `ollama serve`)
uv run python analysis/decision_quality.py --persona-check 50    # M8: larger LLM persona check, ~20 min
make figures              # M8 acceptance: every figure and table from raw outputs
make train-rerun          # rerun: RL retrained on the premium survey and on all policies (several hours)
make experiments-rerun    # rerun: the three grids of analysis/plan2.md (several hours on 14 cores; resumes)
make figures-rerun        # rerun: every figure and table -> analysis/figures/rerun/
make reach                # follow-up on warning reach and a realistic discount -> analysis/figures/reach/
make tourists             # follow-up on tourist numbers and warnings -> analysis/figures/tourists/
make teton                # the same policies with Teton County's people -> analysis/figures/teton/
make map                  # Jackson's real land from public data in cache/downloads/ -> configs/communities/jackson_map.npz
make jackson              # the same policies on Jackson's land (~2 h on 14 cores) -> analysis/figures/jackson/
uv run python fit/prepare_roosevelt.py && uv run python analysis/roosevelt.py   # fire spread against a real fire (~30 s) -> analysis/figures/roosevelt/
make fires && make calibrate  # fit fire spread to nine days of three real fires (~5 min) -> configs/fire/calibrated.yaml
make jackson-cal          # the Jackson comparison with calibrated fire (~1 h) -> analysis/figures/jackson_calibrated/
make calibrate2 && make jackson-cal2  # second calibration (~2 h) and its Jackson rerun (~1 h)
make run-sweep            # Jackson with run events in 10%, 30% and 100% of fire events (~1.5 h) -> analysis/figures/run_sweep/
make fire-history         # regional fire history (FPA-FOD, MTBS, FIRED) cut to the Greater Yellowstone box -> configs/validation/fire_history_*.csv
make fit-runs             # fit run events to that history (~25 min) -> configs/fire/runs_fitted*.yaml, analysis/figures/fit_runs/
make blowups              # Jackson with fitted runs at q/2, q and 2q (~1.5 h) -> analysis/figures/blowups/
uv run gye-run -c configs/experiments/rl_small.yaml --out runs/rl
uv run gye-run -c configs/policies/subsidy.yaml -o weather=dry -o time.years=30 --out runs
```

Times above were measured before 14 December 2026; Jackson runs are now 3-7x faster, with the
same results to the bit. Two changes on that day:

- Evacuation rerouting, the largest cost in a Jackson run, is a breadth-first search in place
  of networkx. `tests/test_world.py` checks the routes against networkx's, ties included.
- A speed pass over the event loop, fire spread, traffic, the behavioral and GBT models, the
  RL features and the output summary. The loop now skips agents who have left, and the GBT
  model predicts small batches on one thread. Inputs are also cached.

| On 14 cores | Before | After both |
|---|---|---|
| Jackson grid, 108 runs | 138 s | 42 s |
| One 10-year Jackson run, behavioral (MNL) | 21 s | 4 s |
| One 10-year Jackson run, behavioral (GBT) | 44 s | 6 s |

Every output table matched, decision logs included. That covers eight test setups (Jackson,
the three made-up towns, the oracle, RL), the 108 runs, GBT, human-like RL and random runs, and
a small scorecard (except its timing columns). Retrained RL policies match too.

RL training still runs its updates on one CPU thread by default, so retraining reproduces the
shipped policies. `--device auto|cuda|mps` in `train/train_rl.py` is opt-in; a GPU gives
near-copies, not exact ones, and the device used is saved with the policy. On a cluster,
`gye-grid --shard auto` reads the task number from Slurm or MPI.

Config is plain YAML + pydantic. Defaults live in `src/gye_abm/config.py`;
`configs/base.yaml` is generated from them (`make config`) and a test keeps the two
in sync. Every `[PLACEHOLDER]` from the spec is a config field whose comment says so
(129 of them; the PPO settings in `configs/train/ppo_small.yaml` add more). Override anything with `-o dotted.key=value`.

Each run writes `outcomes`, `yearly`, `events`, `agent_events`, `decisions` and
`agents` (and `regret`, if asked) as Parquet, plus `manifest.json` (resolved config, git commit, package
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

- `render/features.py` (`features-v2`): one renderer for survey rows *and*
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

## Cross-paradigm scorecard

`make scorecard` (`analysis/scorecard.py`, `metrics/scorecard.py`,
`configs/scorecard/default.yaml`) scores every backend on the same three axes,
with the same seeds and world:

- **Survey**: the backend answers the truth's held-out respondents. Scored on
  stylized facts passed, truth signs recovered when the truth's MNL is re-fit to
  its answers, and distance from the truth's answer distributions.
- **Outcomes**: 10-year runs in the RL world on eval seeds 101–105. Reward,
  harm, homes lost, timely departure, defensible space, time per decision.
- **Policy**: the M3 sanity test in the same world (8 paired seeds).

Each backend on each seed is a cached cell, so the LLM can run in pieces or on
HPC and the table fills in as cells arrive.

![Each decision model's outcomes against how human-like it is](analysis/figures/scorecard/scorecard.png)

Each model's reward (x) against how well it reproduces the survey's people (left) and the
policy effects (right). Nothing reaches the top right: the models that act like the survey's
people leave reward on the table, and plain RL earns the most while answering the survey and
the policies only a little better than random. Human-like RL traces the path between them, and from
a $1,000 penalty up it sits near the behavioral model on both panels while closing 65-72%
of the gap. Tables: [`analysis/figures/scorecard/`](analysis/figures/scorecard/)
(`make scorecard-figure`).

| Backend | Facts | Signs | Policy effects | Reward / hh-yr | Gap closed | Homes lost / yr | Harm / yr | ms / decision | Sample |
|---|---|---|---|---|---|---|---|---|---|
| truth | 6/6 | 28/28 | – | – | – | – | – | – | 3×1200 resp. |
| truth@120 | 3/6 | 28/28 | – | – | – | – | – | – | 1×120 resp. |
| rules | 4/6 | 24.7/28 | 10/10 | −17,208 | −208% | 3.00 | 1.52 | 0.006 | 3×1200 resp.; 5 seeds × 10 yr |
| random | 0/6 | 13/28 | 3/10 | −6,398 | 0% | 1.08 | 0.00 | 0.003 | 3×1200 resp.; 5 seeds × 10 yr |
| behavioral_mnl | 6/6 | 28/28 | 10/10 | −5,134 | 24% | 2.24 | 0.12 | 0.013 | 3×1200 resp.; 5 seeds × 10 yr |
| behavioral_gbt | 4.7/6 | 28/28 | 10/10 | −4,901 | 29% | 2.10 | 0.10 | 0.050 | 3×1200 resp.; 5 seeds × 10 yr |
| rl_s0 | 1/6 | 12.3/28 | 4/10 | −1,145 | 101% | 0.48 | 0.02 | 0.017 | 3×1200 resp.; 5 seeds × 10 yr |
| rl_s1 | 1.7/6 | 17.3/28 | 7/10 | −1,161 | 101% | 0.48 | 0.02 | 0.016 | 3×1200 resp.; 5 seeds × 10 yr |
| rl_s2 | 2/6 | 18.3/28 | 5/10 | −1,275 | 98% | 0.62 | 0.04 | 0.016 | 3×1200 resp.; 5 seeds × 10 yr |
| rl_human_k100_s0 | 2/6 | 20/28 | 6/10 | −2,355 | 78% | 3.80 | 0.02 | 0.023 | 1×1200 resp.; 5 seeds × 10 yr |
| rl_human_k100_s1 | 2/6 | 20/28 | 5/10 | −1,689 | 90% | 0.84 | 0.04 | 0.022 | 1×1200 resp.; 5 seeds × 10 yr |
| rl_human_k100_s2 | 3/6 | 22/28 | 8/10 | −1,166 | 101% | 0.48 | 0.04 | 0.026 | 1×1200 resp.; 5 seeds × 10 yr |
| rl_human_k1000_s0 | 6/6 | 28/28 | 9/10 | −2,806 | 69% | 2.08 | 0.06 | 0.024 | 1×1200 resp.; 5 seeds × 10 yr |
| rl_human_k1000_s1 | 4/6 | 25/28 | 9/10 | −2,756 | 70% | 3.58 | 0.04 | 0.024 | 1×1200 resp.; 5 seeds × 10 yr |
| rl_human_k1000_s2 | 6/6 | 28/28 | 9/10 | −2,425 | 76% | 3.26 | 0.02 | 0.024 | 1×1200 resp.; 5 seeds × 10 yr |
| rl_human_k3000_s0 | 5/6 | 26/28 | 9/10 | −2,605 | 73% | 1.22 | 0.04 | 0.023 | 1×1200 resp.; 5 seeds × 10 yr |
| rl_human_k3000_s1 | 3/6 | 26/28 | 9/10 | −2,584 | 73% | 1.12 | 0.02 | 0.025 | 1×1200 resp.; 5 seeds × 10 yr |
| rl_human_k3000_s2 | 4/6 | 28/28 | 9/10 | −2,790 | 69% | 1.76 | 0.04 | 0.026 | 1×1200 resp.; 5 seeds × 10 yr |
| rl_human_k10000_s0 | 5/6 | 27/28 | 9/10 | −2,784 | 69% | 1.14 | 0.02 | 0.025 | 1×1200 resp.; 5 seeds × 10 yr |
| rl_human_k10000_s1 | 6/6 | 28/28 | 9/10 | −3,116 | 63% | 1.74 | 0.02 | 0.024 | 1×1200 resp.; 5 seeds × 10 yr |
| rl_human_k10000_s2 | 6/6 | 28/28 | 9/10 | −3,069 | 64% | 1.74 | 0.02 | 0.023 | 1×1200 resp.; 5 seeds × 10 yr |
| llm_qwen3_4b | 0/6 | 22/28 | – | −6,018 | 7% | 6.00 | 0.00 | 922.428 | 1×120 resp.; 1 seeds × 2 yr |

Reading it:

- **Each backend wins where it was built to win.**
  - The MNL matches the truth on everything, but it is the same model family as
    the truth, so this is a check of the pipeline, not a finding.
  - RL closes the whole reward gap (homes lost 0.5/yr against 3.0 for rules).
    On the survey it does no better than random: 12–18 of 28 signs recovered,
    against 13 for random.
- **RL's policy responses are untrained noise.** It gets 4–7 of 10 policy
  effects right, about chance, because it was trained only without policies
  (see the RL caveats). Its reward comes from the world it was trained in, not
  from responding to levers.
- **Rules reproduce every policy effect but miss 2 facts.** The missing facts
  are tourists leaving later and on worse routes, and renters mitigating less.
  Rules also do worst on reward: waiting gets tourists caught.
- **Random fails everything except chance-level policy effects (3/10).** That
  confirms the axes discriminate.
- **The LLM (qwen3:4b, laptop budget) passes no facts.** The truth itself passes
  3 of 6 on the same 120 respondents, so 3 is the ceiling here.
  - It recovers 22 of 28 signs, with 2 wrong and significant.
  - Its event choices are the furthest from the truth of any backend (JSD 0.18).
  - Its mitigation choices are close (JSD 0.02).
  - In its single 2-year run, everyone left in time, it put in about half the
    defensible space of the others (0.38), and lost 6 homes a year.
  - One seed over 2 years can't be compared with 5 seeds over 10 years. It needs
    the full budget on HPC.
  - About 0.9 s per decision; fallback rate 0.
- **`rl_human` sits between RL and the behavioral model**: see the next section. Its survey
  scores use truth seed 0 only.
- **Training seeds barely matter for plain RL.** Spread across RL training seeds is sd $71
  per household-year (6%); between MNL and GBT it is $165.

## Human-regularised RL (`rl_human`)

An extra backend, not in the spec: RL that is paid to act like people. It maximises
reward minus λ × KL(policy ‖ behavioral model). λ is in dollars per nat per decision
(`human.kl_dollars`): the larger it is, the closer the policy stays to people.

> "People" here means the M5 behavioral model, fitted to a **synthetic** survey.
> `rl_human` is only as human as that model. Plain `rl` stays the normative benchmark.

- **Anchor** (`backends/anchor.py`): the MNL behavioral model as a probability for
  every action at every decision, with its hidden wait-and-see deadline integrated
  out. Insurance and moving use the **rule** backend's probabilities, because the
  survey has no data on them.
- **Policy**: the network's output is added to the anchor's log-probabilities, so an
  untrained network *is* the behavioral model.
- **Training** (`configs/train/ppo_human.yaml`): the RL world, cycling through all
  eight policy files. Strengths $100, $1,000, $3,000 and $10,000, three training
  seeds each, about 40 min per policy with four running at once. In a pilot, $30,000
  and up stayed almost purely human.
- **Loading** refuses a plain policy as `rl_human`, the reverse, and a policy whose
  behavioral model has since been refitted.

Results (`make human-tradeoff`; means over three training seeds; reward on 30 paired
world seeds × 10 years; survey on truth seed 0, the population it was trained to imitate):

![Human-regularised RL by penalty strength](analysis/figures/scorecard/human_tradeoff.png)

| policy | reward / hh-yr | gap closed | facts | signs | JSD fire choice | delay error (min) | policy effects | harm / yr | homes lost / yr |
|---|---|---|---|---|---|---|---|---|---|
| plain RL | −1,349 | 100% | 1.3/6 | 15.7/28 | 0.097 | 15.1 | 5.3/10 | 0.02 | 0.7 |
| rl_human $100 | −1,867 | 90% | 2.3/6 | 20.7/28 | 0.065 | 58.8 | 6.3/10 | 0.03 | 1.8 |
| rl_human $1,000 | −2,480 | 78% | 5.3/6 | 27.0/28 | 0.012 | 2.6 | 9.0/10 | 0.03 | 2.4 |
| rl_human $3,000 | −2,601 | 76% | 4.0/6 | 26.7/28 | 0.007 | 2.0 | 9.0/10 | 0.02 | 1.5 |
| rl_human $10,000 | −2,862 | 71% | 5.7/6 | 27.7/28 | 0.009 | 2.0 | 9.0/10 | 0.03 | 1.7 |
| behavioral model | −4,517 | 39% | 6.0/6 | 28.0/28 | 0.000 | 1.4 | 10.0/10 | 0.11 | 2.0 |

Reading it:

- **A small departure from people buys a lot.** At $10,000 the policy recovers 27.7 of
  28 survey signs and gains $1,655 per household-year over the behavioral model. All
  nine policies at $1,000 and up beat it; each 95% interval is above $1,100.
- **Part of that gain rests on a guess.** At $10,000, $660 of it comes from moving
  less and $638 from less harm; $345 is smaller uninsured losses and $114 cheaper
  mitigation, less $101 in extra premiums. "How often people move" is the rule
  backend's guess, not survey data, so treat the $660 as the weakest part.
- **At $1,000, private reward and public outcomes part ways.** Households insure and
  mitigate less, so reward is better but 2.4 homes burn a year, against 2.0 under the
  behavioral model and 1.5 at $3,000.
- **$100 is neither one thing nor the other.** Its three seeds land in different places
  (79–97% of the gap, 5–8 policy effects) and training had not clearly settled.
- **9 of 10 policy effects, every time from $1,000 up.** The miss is "early warning
  reduces harm". Harm is rare under these policies (1–3 people in eight 10-year runs,
  9 under the behavioral model), and the same people are caught either way.
  Don't credit the penalty alone for beating plain RL (5.3): `rl_human` was trained on
  these policies and plain RL on none.
- **It does not transfer to other populations.** Truth seeds 1 and 2 have people who
  wait 68 and 42 minutes on average, not 19. From $1,000 up, these policies miss those
  delays by about 50 and 24 minutes (2–3 at home). Refit the behavioral model and
  retrain for a new population.
- The scorecard's gap figures differ because it uses 5 world seeds. The behavioral
  model's reward hangs on rare, costly harm, so it needs more: 24% of the gap there,
  39% here.

Default policy: `rl_human_k10000_s0` (`backend.rl_human.model_dir`).

## M8: do policy conclusions depend on who drives the agents?

> **The ground truth is synthetic.** None of this says what works in the real Greater
> Yellowstone. It says whether a conclusion changes when only the decision model does.

**RQ3 has been rerun** with two faults fixed, and some answers changed: see
[Rerun](#rerun-the-policy-question-again). This section reports the first round as it was.

Hypotheses and decision rules were fixed in [`analysis/plan.md`](analysis/plan.md) before the
runs; what changed afterwards is listed there under "Deviations". Figures and tables:
`analysis/figures/m8/`. Main grid: 8 policies × 6 backends × 9 worlds × 40 paired seeds.

### RQ3: policy rankings, rules vs behavioral (MNL)

| | Registered hypothesis | Result | Supported |
|---|---|---|---|
| H1 | Rankings agree better than chance | tau −0.05, 95% CI −0.24 to 0.52 | **no** |
| H2 | At least one confirmed reversal | 3 of 21 pairs (also 3 at 99%) | **yes, but see below** |
| H3 | Warnings *and* alerts do better under rules | warnings: 4.4 points better (2.7 to 6.1); alerts: the same (0.1, −1.9 to 1.9) | **no** (one of two) |

- **The three reversals coincide with a gap in the survey.** I took the gap to be their cause; the
  rerun closed it and two of the three came back. All involve the insurance discount. The synthetic survey never asks about premiums, so the behavioral model
  has no premium term and mitigates exactly as it would with no policy. Rules does count premium
  savings. Leaving the discount out (exploratory, decided after seeing this): **no reversals** in
  15 pairs, 7 in the same order, 8 not settled, tau 0.07 (−0.07 to 0.87).
- **So the rankings are neither shown to agree nor shown to conflict.** Under rules, four of the
  seven policies sit within 0.6 points of each other, and rules agrees with *itself* at only
  tau 0.50 between halves of its seeds.
- **Tourist alerts rank first** under rules, both behavioral models and human-like RL, cutting
  social cost by 8–14%. Two cautions: alerts are free here ($0 placeholder), and over the 32
  placeholder settings they rank first under rules *and* behavioral in only 17.
- **The size of an effect depends on the model even where the order holds.** A subsidy cuts social
  cost by 7.0% under rules and 0.7% under behavioral (interval includes zero).
- **Sensitivity: not robust.** Tau is positive in 25 of 32 settings (78%); the plan asked for 90%.
  By the plan's rule, the ranking result holds only for the default placeholders. The value placed on
  harm matters most (rank correlation 0.58, p < 0.001); the other six show nothing clear.
- **Social cost is mostly harm** (69% of it under behavioral, 85% under rules), priced at a $1M
  placeholder per person.

Policies whose own target moved the wrong way, over 60 checks: three, all under plain RL (subsidy
twice, insurance discount), all under 0.2 percentage points. It never trained with a policy. Under the
behavioral models the discount leaves mitigation unchanged (above).

One more oddity: under human-like RL the defensible-space code *raises* social cost by 3.7%, in its
training world too. The extra harm is mostly tourists leaving slightly later, and a building code
should not affect tourists, so this looks like the network reacting to an input it should ignore.
**Confirmed and fixed since:** the networks were shown every policy in force, whoever they were. Now a
policy is shown only where it can change that agent's own costs or options.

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

### What this does not show

- Nothing about real places or people; placeholders set most magnitudes.
- Program costs of alerts and warnings. They break even below $2,300 (alerts) and $1,100
  (warnings) per household-year under the behavioral model, and those figures are mostly the $1M.
- Policy rankings under an LLM. `configs/grids/llm.yaml` has not been run.
- Manifests record the commit plus "dirty": M8's code was not committed while the grids ran.

## Rerun: the policy question again

> **The ground truth is synthetic here too.** The results say whether a conclusion depends on who
> drives the agents, not which policy works.

Three fixes since M8: the survey now asks about premiums, so the behavioral model can respond to the
insurance discount; RL networks see only the policies that can affect them; and there are 120 seeds
per cell instead of 40. The plan, [`analysis/plan2.md`](analysis/plan2.md), was locked first and its
hash is in every manifest. Figures and tables: `analysis/figures/rerun/`.

![Policy effects by backend](analysis/figures/rerun/rq3_effects.png)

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

### Follow-up: fewer people warned, and a realistic discount

Published figures for two placeholders are far from ours ([`docs/placeholders.md`](docs/placeholders.md)).
Exploratory, with the questions written down first in
[`analysis/plan_reach.md`](analysis/plan_reach.md); three towns, dry weather.

![Policy effects as warnings reach more residents](analysis/figures/reach/reach.png)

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
written down first in [`analysis/plan_tourists.md`](analysis/plan_tourists.md); 16 settings, dry weather.

![Where tourist alerts are the best policy](analysis/figures/tourists/tourists.png)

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
([`docs/teton_county.md`](docs/teton_county.md)); the largest change is 0.81 tourists per resident in
place of 3. Exploratory, with the questions written down first in
[`analysis/plan_teton.md`](analysis/plan_teton.md): the small valley town, 48 seeds, 6,912 runs. The land is still made up
here and the ground truth synthetic.

![Policy effects in the default town and with Teton County's people](analysis/figures/teton/teton.png)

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
[`docs/teton_county.md`](docs/teton_county.md) has the sources). Exploratory, questions in
[`analysis/plan_jackson.md`](analysis/plan_jackson.md): four setups that add the land and the survey one
at a time, all with Teton County's people, 1,200 homes, ten years, dry and extreme weather, 32 seeds, 4,608
runs. **The land and starting values are real; how people decide is still the synthetic ground truth.**

![Policy effects on made-up land and on Jackson's](analysis/figures/jackson/jackson.png)

- **Fire is a much smaller problem on the real land.** With no policy, homes lost per year fall from 24.6
  (20.5 to 29.1) on made-up land to 1.6 (1.3 to 2.0) on Jackson's under rules, and social cost from $13,600 to
  $3,950 per household-year (behavioral: 25.7 to 1.8 homes, $8,500 to $2,400). The land alone takes homes lost
  to 3.0; the survey's head start on clear space alone, to 11.1. The made-up town is 79% forest; Jackson's
  square is 30%.
- **So policies that protect homes stop paying.** The code, the landlord requirement and both insurance
  discounts change social cost by −0.1% to +1.5% on Jackson's land, from −1% to −30% on made-up land.
  Subsidies now *raise* it, by 10% under rules (7.6 to 15.3) and 6% under behavioral (4.6 to 7.5): they spend
  about $9M of public money over ten years to save a fifth of a home a year
  ([`jackson_parts.csv`](analysis/figures/jackson/jackson_parts.csv)).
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
more than twice as many with roads not damping fire at all (`docs/teton_county.md`). Fire spread has not been
checked against a real fire, one household stands in for about three buildings, campgrounds, lodging
and road capacities are placeholders, and the survey covers owners in five forest-edge neighborhoods.
Program costs are placeholders too, so whether subsidies cost more than they save is not settled.

### Check: fire spread against the Roosevelt Fire

Every result above rests on a fire model whose spread settings are placeholders. This is its first
comparison with a real fire: the 2018 Roosevelt Fire's run on 23 September into Hoback Ranches, where
55 homes were lost. The model's fire starts from the 04:40 outline on real terrain, 2016 fuels, roads
and buildings, and is compared with the 21:23 outline, which is 3,203 ha larger inside the 22.5 x 15.5 km
map. Settings: the model's three weather presets, the afternoon's weather at Pinedale airport
(wind 8.5 m/s from the southwest, 4% fuel moisture), the same with no wind, and with roads not
damping fire. 16 runs each, 12 hours. Questions in [`analysis/plan_roosevelt.md`](analysis/plan_roosevelt.md),
sources in [`docs/roosevelt_fire.md`](docs/roosevelt_fire.md). **Fire and land are real; the fire spread
is the model's; no households.**

![The model's fire against the Roosevelt Fire's run](analysis/figures/roosevelt/roosevelt.png)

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

### Calibration: fire spread fitted to three real fires

The next step after the Roosevelt check: fit the spread settings to daily outlines of real fires and
test them on fires they were not fitted to. Nine days: Roosevelt 2018 (23-25 September) and Fish Creek
and Pack Trail 2024 near Togwotee Pass (4-8 September, 5 October), with fuels from before each fire.
Cliff Creek and Berry (2016) could not be used: LANDFIRE's 2016 fuels already show them burned. Each day
starts from one outline and runs to the next, about a day later, with the wind and fuel moisture
changing every hour from the nearest airport's reports. Three settings are fitted on a fixed grid:
how readily every fuel catches (`p_scale`), how strongly spread favors the downwind side (`wind_c2`),
and the top speed (`spread_substeps`). Fit on Roosevelt and test on Togwotee, then the reverse.
Plan in [`analysis/plan_fire_calibration.md`](analysis/plan_fire_calibration.md), sources in
[`docs/fire_calibration.md`](docs/fire_calibration.md). **Real fires and weather; the model's fire, no
firefighting.**

![Fire spread before and after calibration](analysis/figures/fire_calibration/calibration.png)

- **The overshoot shrinks from about 50 times to 2-3 times.** On days it was not fitted to, the current
  settings burn 31-80 times the real growth at Togwotee and 51-59 times on Roosevelt's slow days.
  Calibrated: 1.3-7 times (median 3) at Togwotee, and 0.7-0.8 times on Roosevelt's slow days.
- **But it cannot get both slow days and the big run.** Fitted on the slow Togwotee days, it burns 3% of
  Roosevelt's 23 September growth. Fitted on all nine, it still burns only 11%. In the model, weather
  barely moves spread: fuel moisture of 3% against 8% changes how readily a cell catches by about a
  fifth, and the top speed is fixed per weather preset rather than set by the wind.
- **It places fire no better than a direction-blind guess.** Out of sample, its Sorensen overlap with the
  real growth averages 0.17 at Togwotee and 0.15 on Roosevelt, against 0.16 and 0.23 for burning the
  nearest cells in every direction. The current settings score 0.02-0.06 on all but the big day.
- **The two folds disagree.** Roosevelt picks `p_scale` 0.5 and `wind_c2` 0.4; Togwotee 0.2 and 0.131.
  Both pick the slowest top speed. By the plan's own test, the calibration helps but does not transfer
  well, and it fails the bar of a factor of two.
- **The settings fitted on all nine days** (`p_scale` 0.4, `wind_c2` 0.4, one step per tick) are in
  [`configs/fire/calibrated.yaml`](configs/fire/calibrated.yaml). They are opt-in (`-c
  configs/fire/calibrated.yaml`): the base defaults, and every result above, are unchanged.

**The Jackson comparison with calibrated fire** (`make jackson-cal`; the same 32 seeds, policies and
backends as above, only the fire settings changed; 2,304 runs):

![Policy effects with current and calibrated fire](analysis/figures/jackson_calibrated/jackson_calibrated.png)

- **Fire almost never reaches a home.** In all 2,304 runs nobody was harmed, and one home was lost: on
  made-up land, in one seed's ten years of extreme weather, with or without most policies. Fires
  burn 14-32 cells a year (4-8 ha), against 1,200-4,100 cells (300-1,000 ha) with the current settings
  ([`fire_size.csv`](analysis/figures/jackson_calibrated/fire_size.csv)).
- **So every policy costs more than it saves.** Each one now raises social cost, from about 0% (tourist
  alerts, which cost nothing when no one is near a fire) to +81% (subsidies with landlords). Earlier
  warnings cost 10-37% for evacuations that turn out unneeded. "Best" is just "does least". The order
  of policies agrees only partly with the current fire (Kendall's tau 0.50 and 0.64 on Jackson's land;
  -0.14 on made-up land).
- **Why the fires stay so small.** Calibration started each day from a fire many kilometres around;
  model events start from one burning cell. At the calibrated catch rates, a single cell usually burns
  out before the fire takes hold, the way a match can go out in damp grass. Real fires do grow from one
  spark, so this is the model again, not the calibration's settings.

The policy results swing from "every fire a blow-up" to "no fire ever arrives", and neither is credible.
Losses in places like Jackson come from rare fast days, like 23 September, that this fire model cannot
produce without overshooting every other day. **Until the fire model answers to wind and dryness, its
policy rankings should not be read as findings about fire risk.**

**What it would take.** Spread needs to answer to weather far more than it does: a lower moisture of
extinction, so dry afternoons burn and damp nights do not, and a top speed that rises with wind, in
place of a fixed number of steps. Those are changes to the fire model, not just to its settings. More
fast days would also help; the only one here is 23 September. **Limits:** nine days of three fires;
airport weather 30-45 km away; firefighting is not modeled, so the fitted spread includes its effect.

### Second calibration: burn time, dryness and wind-driven speed

The first calibration suggested that spread barely answered to weather. So the fire model gained an
option (`fire.spread_rate_per_ms`, off by default) that lets top speed rise with wind. The second
calibration fitted it together with the moisture at which spread stops and how long a cell burns.
There were 1,344 settings, on the same nine days and folds, with four pass marks fixed beforehand
([`analysis/plan_fire_calibration2.md`](analysis/plan_fire_calibration2.md)). One change was made
before the search and is recorded in the plan. Spot checks showed that fires starting at night went
out by morning when cells burned for only 5-20 minutes, so burn time was added to the grid.

![Second calibration](analysis/figures/fire_calibration2/calibration2.png)

- **It fails three of the four tests.** Fitted on Roosevelt, the typical Togwotee day comes out 7
  times too big (pass: 2). Fitted on Togwotee, Roosevelt's 23 September run comes out at 3% (pass: a
  third). Placement trails the direction-blind guess in both folds (0.13 and 0.15 against 0.16 and
  0.23). The folds now agree within one grid step on every setting.
- **Wind-driven speed is not what was missing.** Neither fold uses much of it (0.15 and 0), and the
  loss barely changes across it, probably because these fires mostly crept and rarely reached the
  top speed.
- **Burn time matters more than speed.** Longer burning keeps a fire alive overnight, and with it
  the model can grow a big fire. Fold A and the final pick burn 4 times longer than the base settings;
  fold B keeps the base.
- **No setting gets both kinds of day.** Observed, 23 September grew 6.9 times as much as
  24 September. In the median setting the model grows the 23rd *less*, because that day starts before
  dawn and is shorter. Of the 34 settings that get 24 and 25 September within a factor of 2, the best
  gets 16% of the 23rd
  ([`big_and_slow.json`](analysis/figures/fire_calibration2/big_and_slow.json)). Pinedale's airport weather, 45 km away, was nearly the same on both days
  (afternoon wind 8.6 against 7.5 m/s, fuel moisture 3.2% against 3.4%). Whatever drove the run is
  not in the inputs.
- **Fires from one cell still mostly die.** With the final settings (`configs/fire/calibrated2.yaml`),
  about a third of single-cell ignitions grow past 1 ha in 12 hours, under any weather preset
  ([`single_ignitions.csv`](analysis/figures/fire_calibration2/single_ignitions.csv)). Strong
  directional spread (`wind_c2` 0.4) makes a young fire a narrow tongue that goes out easily.

**The Jackson comparison with the second calibration** (`make jackson-cal2`; same 32 seeds,
policies and backends; 2,304 runs):

![Policy effects with three fire settings](analysis/figures/jackson_calibrated2/jackson_calibrated2.png)

- **Nothing changes from the first calibration.** Fires burn 23-40 cells (6-10 ha) a year. A home
  was lost in 28 of 2,304 runs, one home in ten years each time, and nobody was harmed. Every policy
  again costs more than it saves (about 0% to +81%). The order of policies matches the first
  calibration's exactly (Kendall's tau 1.00 in all four cases).

**Where this leaves the fire model.** Two calibrations bracket the problem. The base settings make
every fire a blow-up. Settings fitted to real days make nearly every fire a creeper that never
reaches town. Losses in places like Jackson come from rare runs like 23 September, and those runs are
not in this model's inputs: the weather it sees was the same the next day. Getting them needs
either the drivers of a blow-up the model does not see (local wind, fuel dryness over weeks, the
shape of the fire front), or blow-up days drawn from the record. One option is a rare-run event whose
frequency and size come from regional fire history. Either way it is a change of approach, not of
settings. **Until then, policy rankings from this model should not be read as findings about fire
risk.**

### Sweep: how common must runs be before policies pay?

As a stopgap until regional fire history can size them (draft plan:
[`analysis/plan_blowups.md`](analysis/plan_blowups.md)), the model can now turn a fire event into a
**run**: an established fire, a burned patch with a burning rim, that spreads with its own settings.
Runs are off by default (`event.run_probability`, empty in the base). The placeholder settings in
`configs/fire/runs_placeholder.yaml` are the second calibration's best fit to Roosevelt's
23 September run on its own: 1.08 times the observed area, placement 0.32 against 0.21 for the
direction-blind guess. That is one day, fitted on itself. How often runs happen is unknown, so this
sweep varies it: the Jackson comparison with runs in 0%, 10%, 30% and 100% of fire events, 32 seeds,
1,152 runs per value (plan written before the runs:
[`analysis/plan_run_sweep.md`](analysis/plan_run_sweep.md)).

The first sweep was discarded. Nearly everyone harmed under runs was caught in the first step,
standing at the edge of the starting fire when it appeared around them. A real run starts from a fire
that has burned for hours, so people near it have gone. Run events now clear everyone within six cells
of the starting fire (`event.run_cleared_cells`) before the run. The plan's Deviations say what was
looked at.

![Policy effects as runs become more common](analysis/figures/run_sweep/run_sweep.png)

| Runs in this share of fire events | 0 | 10% | 30% | 100% | current fire |
| --- | --- | --- | --- | --- | --- |
| Area burned a year (cells) | 25 | 176 | 487 | 1,246 | 1,440 |
| Homes lost a year, no policy | 0.00 | 0.02 | 0.09 | 0.43 | 1.7 |
| People harmed in ten years, no policy | 0.0 | 0.6 | 0.9 | 5.6 | 10.6 |

Means of the rules and behavioral (MNL) runs
([`fire_size.csv`](analysis/figures/run_sweep/fire_size.csv)); intervals are in
[`answers.csv`](analysis/figures/run_sweep/answers.csv).

- **No policy pays within the sweep.** With runs in every dry and extreme event, no policy's effect
  on social cost is below zero with an interval that excludes zero, under either backend. Tourist
  alerts come closest at 10% and 30% (rules: −1.2% and −1.5%, intervals reaching above zero). Most
  policies cost less as runs become common: under rules, subsidies fall from +76% to +21%.
- **Runs reach fewer homes than the current fire.** With runs in every event the fire burns nearly
  as much land a year as the base settings, but loses a quarter of the homes and about half the
  people. Runs start well away from homes and run across open land; the base fire spreads into town
  from every side.
- **The order of policies holds until runs are in every event.** Kendall's tau between 0%, 10% and
  30% is 1.00 under both backends. From 30% to 100% it drops to 0.71 (rules) and 0.50 (MNL), with
  wide intervals. Against the current fire's order, tau is 0.50 (rules) and 0.64 (MNL) up to 30%,
  then 0.36 and 0.14.
- **The current fire's verdict does not come back.** There, tourist alerts save 11-13% and earlier
  warnings save 5% under rules. With runs, alerts save 0-1.5% at most and earlier warnings cost
  more.

**What this means.** Within these placeholder settings, rare runs alone do not make Jackson's
policies pay. Runs burned about 170 to 1,200 ha each in a spot check, mostly open land, and few homes are near enough. If
real runs pay for policies here, it is because they are bigger, start closer to town or come with
spotting into town, none of which this placeholder has. Regional fire history (the blow-up plan)
would settle the size and frequency; the starting place needs maps of where large fires began.

### Runs sized from regional fire history

The sweep above guessed how big and how common runs are. This replaces the guess with the region's
fire record, following a plan locked before anything was fitted
([`analysis/plan_blowups.md`](analysis/plan_blowups.md), Deviations 1-7 written before the fit, 8 a fix during it). The
sources are FPA-FOD ignitions, MTBS large-fire outlines and FIRED's satellite fire events, cut to the
Greater Yellowstone box ([`docs/fire_history.md`](docs/fire_history.md)). A **run day** is a FIRED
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

![Policy effects with fitted runs](analysis/figures/blowups/blowups.png)

| Jackson, no policy | second calibration (no runs) | runs, q/2 | runs, q | runs, 2q | current fire |
| --- | --- | --- | --- | --- | --- |
| Area burned a year (cells) | 25 | 39 | 44 | 67 | 1,440 |
| Homes lost a year | 0.002 | 0.005 | 0.007 | 0.007 | 1.7 |
| People harmed in ten years | 0.00 | 0.02 | 0.04 | 0.09 | 10.6 |
| No-policy runs (of 128) losing any home | 2 | 4 | 5 | 5 | 128 |

Means of the rules and MNL runs ([`fire_size.csv`](analysis/figures/blowups/fire_size.csv));
intervals in [`answers.csv`](analysis/figures/blowups/answers.csv) and
[`effects.csv`](analysis/figures/blowups/effects.csv).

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

### What this means for real data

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

[`docs/survey.md`](docs/survey.md) has the file layout, what to ask, and how to fit and score. It has only
been tried on made-up surveys. Optional questions on buying insurance, moving away and whether alerts
arrived replace the rule backend's guesses where asked.

**The default models are still the old ones** (`truth_s0`, `rl_human_k10000_s0`, `rl_small_s0`), so M8
reproduces. The old behavioral model ignores the insurance discount. To use the new ones:
`-o backend.behavioral.model_dir=models/behavioral/premium_s0`,
`-o backend.rl_human.model_dir=models/rl/rl_human_premium_k10000_s0`,
`-o backend.rl.model_dir=models/rl/rl_policies_s0`.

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

Added after M8:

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

Added for the rerun:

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

Added for Teton County:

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
