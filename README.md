# gye-abm

An agent-based model of wildfire adaptation in the Greater Yellowstone Ecosystem (Mesa), with
swappable household decision models: rules, models fitted to a survey, an LLM, reinforcement
learning, and RL kept close to people. Each one drives the same world, so a result can be checked
for whether it changes when only the decision model does. The model is built to the project spec
(December 7, 2026), milestones M0–M8.

> **The ground truth is synthetic.** People's decisions come from a made-up survey with known
> answers. Jackson's land and Teton County's population figures are real, but the results say
> nothing about what works in the real Greater Yellowstone.

| Read | For |
|---|---|
| [docs/results.md](docs/results.md) | Every experiment and what it found |
| [docs/how_it_works.md](docs/how_it_works.md) | The model, each backend, the scorecard, and the spec's acceptance checks |
| [docs/judgment_calls.md](docs/judgment_calls.md) | The 72 defaults picked without asking, each easy to change |
| [docs/survey.md](docs/survey.md) | Fitting and scoring on a real survey |
| [docs/teton_county.md](docs/teton_county.md), [docs/placeholders.md](docs/placeholders.md) | What is real in the setup, and what published sources say about the placeholders |
| [docs/roosevelt_fire.md](docs/roosevelt_fire.md), [docs/fire_calibration.md](docs/fire_calibration.md), [docs/fire_history.md](docs/fire_history.md) | Data sources for the fire checks |
| `analysis/plan*.md` | The locked plan for each experiment, written before it ran |

## Where things stand

- **The decision models disagree about money against mandates.** Rules prefer subsidies and insurance
  discounts; the behavioral model prefers building codes and landlord requirements. Under rules, money
  moves people two and a half to four times as much. Four policy pairs reverse, but overall the rankings
  are neither shown to agree nor shown to conflict (Kendall's tau 0.24, 95% CI −0.05 to 0.52).
- **Tourist alerts top the list only in some settings.** They need many tourists who would otherwise go
  unwarned. With Teton County's people on made-up land, they lose first place.
- **On Jackson's real land, fire is a much smaller problem.** Homes lost a year fall from 24.6 on
  made-up land to 1.6 (rules), and policies that protect homes stop paying for themselves.
- **The fire model is the weak link.** With base settings, it spreads about ten times too far in a day
  compared with the Roosevelt Fire. Fitting it to real fires fixes typical days but can't produce a
  blow-up day. Blow-ups sized from regional fire history still lose about one Jackson home in 140 years,
  and no policy pays. Don't read its policy rankings as findings about fire risk.
- **Each decision model wins where it was built to.**
  - The fitted MNL matches the survey, but it comes from the same model family as the truth.
  - Plain RL earns the most reward, yet answers the survey barely better than random.
  - Human-like RL at a penalty of $1,000 or more stays near the behavioral model on the survey and
    closes about 70% of the reward gap.
- **Next, with real data:**
  - Ask people how they respond to cost, subsidies and premiums.
  - Get the fire model right before tuning the people.
  - Count how many tourists actually get warnings.

## Quick start

```bash
git clone https://github.com/passyur/gye-abm.git && cd gye-abm
uv sync                   # Python 3.12 and every dependency, PyTorch included (~1.2 GB in .venv)
make test                 # fast suite (~2 min; no LLM server or trained model; 3 tests skip without raw fire data)
uv run gye-run --out runs                                                     # rules, default world
uv run gye-run -c configs/policies/subsidy.yaml -o weather=dry -o time.years=30 --out runs
uv run gye-run -c configs/communities/teton_county.yaml -c configs/communities/jackson.yaml --out runs   # Jackson
```

You need [uv](https://docs.astral.sh/uv/getting-started/installation/) and `make`, on macOS or
Linux. Nothing else is required for the rule backend, the tests, or the Jackson setup.

**What you build yourself.** Fitted and trained models are not in the repository (`models/` is
git-ignored). Rebuild them before using those backends:

```bash
make fit                  # behavioral MNL + GBT -> models/behavioral/truth_s0 (~10 s)
uv run gye-run -o backend.name=behavioral -o backend.behavioral.variant=gbt --out runs
make train-rl             # plain RL, 3 training seeds -> models/rl/rl_small_s{0,1,2} (~16 min each)
uv run gye-run -c configs/experiments/rl_small.yaml --out runs/rl
make test-slow            # 30-year run, policy sanity, M4, M5 held-out, M7 short training (~5 min)
```

Human-like RL (`make train-human`, after `make fit`) and the retrained models (`make train-rerun`)
take several hours; the scorecard needs all of them. The LLM backend needs an OpenAI-compatible server, such as
[Ollama](https://ollama.com) with `ollama pull qwen3:4b` and `-o backend.llm.model=qwen3:4b`, or vLLM.
A missing model or server stops the run with the command that builds or starts it.

**What ships.** Every figure and table under `analysis/figures/`, the Jackson map
(`configs/communities/jackson_map.npz`), and the real-fire validation data (`configs/validation/`).
They were built from public data (USGS 3DEP, LANDFIRE, US Census TIGER/Line, Microsoft building
footprints under the Open Database License, NIFC perimeters, FPA-FOD, MTBS, FIRED). Sources, licences
and checksums are listed in `docs/teton_county.md`, `docs/roosevelt_fire.md`,
`docs/fire_calibration.md` and `docs/fire_history.md`. Rebuilding them (`make map`, `make fires`,
`make fire-history`) needs those raw files downloaded by hand into `cache/downloads/`. Nothing else
does.

Config is plain YAML plus pydantic. Defaults live in `src/gye_abm/config.py`; `configs/base.yaml` is
generated from them (`make config`), and a test keeps the two in sync. Every `[PLACEHOLDER]` from the
spec is a config field whose comment says so (129 of them, plus the PPO settings in
`configs/train/`). Override anything with `-o dotted.key=value`, and stack setups with repeated `-c`.

Each run writes `outcomes`, `yearly`, `events`, `agent_events`, `decisions` and `agents` (and `regret`,
if asked) as Parquet, plus `manifest.json` with the resolved config, git commit, package versions, seeds,
hostname and backend info.

## Defaults and opt-in setups

The base defaults have not changed since the first experiments, so earlier results reproduce. Real
values and newer models are opt-in:

| Setup | What it changes |
|---|---|
| `configs/communities/teton_county.yaml` | Teton County's people, on made-up land |
| `configs/communities/jackson.yaml` (on top of the above) | Jackson's real land and the county's household survey |
| `configs/fire/calibrated.yaml`, `calibrated2.yaml` | Fire spread fitted to three real fires |
| `configs/fire/runs_fitted.yaml` (on top of `calibrated2.yaml`) | Blow-up runs sized from regional fire history (`runs_placeholder.yaml`: the earlier placeholder) |
| `-o backend.behavioral.model_dir=models/behavioral/premium_s0` | Behavioral model from a survey that asks about premiums (the default, `truth_s0`, ignores the insurance discount); `make fit-premium` |
| `-o backend.rl_human.model_dir=models/rl/rl_human_premium_k10000_s0` | Human-like RL anchored to that model; `make train-rerun` |
| `-o backend.rl.model_dir=models/rl/rl_policies_s0` | Plain RL trained under all eight policies; `make train-rerun` |

## Commands

Times were measured before the December 2026 speed-up; Jackson runs are now 3–7 times faster.

```bash
# Spec acceptance checks
make sanity               # M3 policy direction table -> runs/policy_sanity/
make planted              # M4 planted-error check -> runs/planted_error/
make facts                # stylized facts by backend -> runs/stylized_facts/
make recovery             # M5 held-out recovery -> runs/behavioral_recovery/
make llm-demo             # M6 1-year LLM run (needs `ollama serve`); rerun = cache only
make rl-eval              # M7 RL against the other backends -> runs/rl_eval/

# Fitting and training
make fit                  # MNL + GBT -> models/behavioral/truth_s0
make fit-premium          # the same, from a survey that also asks about premiums -> models/behavioral/premium_s0
uv run python fit/example_survey.py surveys/example     # a made-up survey folder; see docs/survey.md
make train-rl             # PPO, training seeds 0-2 -> models/rl/rl_small_s{0,1,2} (~16 min each)
make train-human          # rl_human: 4 penalty strengths x 3 training seeds -> models/rl/rl_human_k*/ (several hours)
make train-rerun          # RL retrained on the premium survey and on all policies (several hours)

# Scorecard: every backend on the same axes
make scorecard            # -> runs/scorecard/scorecard.md
uv run python analysis/scorecard.py --skip-family llm   # all but the LLM (~3 min)
make human-tradeoff       # what acting like people costs -> runs/scorecard/human_tradeoff.png
make scorecard-figure     # the scorecard as a figure -> analysis/figures/scorecard/

# The policy question (docs/results.md)
make pilot                # seeds per cell and cost, blind to which policy wins (~10 min)
make experiments          # first round: three grids and the non-LLM probes (~70 min on 14 cores; resumes)
uv run python analysis/decision_quality.py --backends llm        # LLM probes (needs `ollama serve`)
uv run python analysis/decision_quality.py --persona-check 50    # larger LLM persona check, ~20 min
make figures              # first round: every figure and table from raw outputs
make experiments-rerun    # second round: the three grids of analysis/plan2.md (several hours on 14 cores; resumes)
make figures-rerun        # -> analysis/figures/rerun/
make reach                # warning reach and a realistic discount -> analysis/figures/reach/
make tourists             # tourist numbers and warnings -> analysis/figures/tourists/
make teton                # Teton County's people -> analysis/figures/teton/
make map                  # Jackson's real land from public data in cache/downloads/ -> configs/communities/jackson_map.npz
make jackson              # Jackson's land (~2 h on 14 cores) -> analysis/figures/jackson/

# The fire model (docs/results.md)
uv run python fit/prepare_roosevelt.py && uv run python analysis/roosevelt.py   # against the Roosevelt Fire (~30 s)
make fires && make calibrate  # fit spread to nine days of three real fires (~5 min) -> configs/fire/calibrated.yaml
make jackson-cal          # Jackson with calibrated fire (~1 h) -> analysis/figures/jackson_calibrated/
make calibrate2 && make jackson-cal2  # second calibration (~2 h) and its Jackson rerun (~1 h)
make run-sweep            # Jackson with placeholder runs in 10%, 30% and 100% of fire events (~1.5 h)
make fire-history         # FPA-FOD, MTBS and FIRED cut to the Greater Yellowstone box -> configs/validation/
make fit-runs             # fit run events to that history (~25 min) -> configs/fire/runs_fitted*.yaml
make blowups              # Jackson with fitted runs at q/2, q and 2q (~1.5 h) -> analysis/figures/blowups/
```

On a cluster, `hpc/` has Slurm scripts (never yet run on one), and `gye-grid --shard auto` reads the task
number from Slurm or MPI.

## Performance

On 14 cores, after the December 2026 speed-up:

| | Before | After |
|---|---|---|
| Jackson grid, 108 runs | 138 s | 42 s |
| One 10-year Jackson run, behavioral (MNL) | 21 s | 4 s |
| One 10-year Jackson run, behavioral (GBT) | 44 s | 6 s |

Every output table matched bit for bit, decision logs included. That held across eight reference setups,
the 108 runs, GBT, human-like RL and random runs, and a small scorecard. Retrained RL policies matched too.
RL training runs its updates on one CPU thread by default, so retraining reproduces the shipped policies.
`--device auto|cuda|mps` in `train/train_rl.py` is opt-in. A GPU gives near-copies, not exact ones, and
the device used is saved with the policy.

## Still open from the spec

Target venue and deadline; the HPC system and GPUs; which framework (PMT, PADM or other) the rule
baseline should follow.
