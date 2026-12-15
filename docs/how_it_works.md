# How it works

How the model, the decision backends and the scorecard are built, and the checks that each
milestone of the project spec had to pass. Results are in [results.md](results.md); the choices
made along the way are in [judgment_calls.md](judgment_calls.md).

## The model in one paragraph

Homeowners, renters, second-home owners and tourists live on a grid with fuels, roads and buildings.
Each year residents decide on mitigation, insurance and whether to stay. When a fire starts, those who
notice it or are warned decide each tick whether to wait, prepare, defend, shelter or leave, and by which
route; traffic and fire then move on. Every decision goes through one interface,
`decide_batch`, so any backend can drive the same world: rules (PMT/PADM), behavioral (MNL or boosted
trees fitted to a survey), an LLM, RL, human-like RL, an oracle and random. Swapping backends changes
nothing else: landscape, population, ignitions, wind, presence and tourists are shared, and replaying
one backend's decisions through another reproduces the run bit for bit (`tests/test_model.py`).

## Spec milestones and their checks

| Milestone | Acceptance evidence |
| --- | --- |
| M0 Scaffold | `make check` (ruff, mypy, pytest) green; `make noop` writes `manifest.json`; CI in `.github/workflows/ci.yml` |
| M1 World | 3 templates, same seed → same landscape and identical fire perimeters (`tests/test_world.py`); defensible space and hardening lower spread into a structure cell (unit test); `make gif` → `analysis/figures/fire.gif` |
| M2 Agents | 4 agent types, `Observation`, action masks (hypothesis property tests), warnings, traffic; one full-size year with one fire in ~2 s (limit 60 s) |
| M3 Rules + outputs | All 10 policy expectations pass under rules on 8 paired seeds, every bootstrap CI excludes zero (`make sanity`); a 30-year run in ~21 s (`make test-slow`) |
| M4 Truth + validation | Planted-error check catches all 6 flipped facts (and all 6 switched off) on 3 seeds, each flip significant in the reversed direction, no false alarms (`make planted`). Truth passes all 6 facts on its own held-out 30% on 4 of 4 seeds |
| M5 Behavioral | Fitted MNL has every truth coefficient sign (28 per seed, 3 seeds); its answers on held-out respondents, re-fit, recover 84/84 signs and pass all 6 facts on 3/3 seeds (`make recovery`). Backend-swap and replay tests pass for MNL and GBT |
| M6 LLM | 1-year run with a local model via Ollama: 827 calls, fallback rate 0.0, 12 min. Cached rerun: 0 calls, 3 s, every output table identical (`make llm-demo` twice) |
| M7 RL | PettingZoo parallel env (passes `parallel_api_test`), parameter-shared PPO. 3 training seeds × 5 held-out eval seeds: every policy beats rules on every seed, sampled and greedy (`make train-rl`, `make rl-eval`) |
| M8 Experiments | 30,648 runs in three grids, every manifest carrying the hash of the locked plan. `make figures` redraws every figure and table from raw outputs, byte for byte the same each time (`checksums.json`). Slurm scripts in `hpc/` **have never run on a cluster** |

Seen in the rule baseline: road capacity rarely binds (peak queue about 0–4), since rule agents leave
spread out over hours; synchronized departures, say from an LLM, may change that. Harm appears under
extreme weather and is near zero under normal weather.

## Synthetic survey truth and validation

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

## Behavioral backend (MNL, GBT)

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
same gaps the fact suite found.

## LLM backend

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

## RL backend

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

![Each decision model's outcomes against how human-like it is](../analysis/figures/scorecard/scorecard.png)

Each model's reward (x) against how well it reproduces the survey's people (left) and the
policy effects (right). Nothing reaches the top right: the models that act like the survey's
people leave reward on the table, and plain RL earns the most while answering the survey and
the policies only a little better than random. Human-like RL traces the path between them, and from
a $1,000 penalty up it sits near the behavioral model on both panels while closing 65-72%
of the gap. Tables: [`analysis/figures/scorecard/`](../analysis/figures/scorecard/)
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

![Human-regularised RL by penalty strength](../analysis/figures/scorecard/human_tradeoff.png)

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