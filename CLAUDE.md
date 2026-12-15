# Notes for coding agents

A Mesa agent-based model of wildfire adaptation with swappable household decision backends. Start
with `README.md`; the design is in `docs/how_it_works.md`, results in `docs/results.md`.

## Checks

```bash
uv sync
make check        # ruff + ruff format --check + mypy + fast tests (what CI runs, with `make noop`)
make test-slow    # long runs, acceptance checks, short RL training (~5 min)
```

Python 3.12, `uv`. Line length 100. Run Python through `uv run` or `.venv/bin/python`.

## Rules that keep results reproducible

- **Same seed, same output, to the bit.** A change that is meant only to make things faster or
  cleaner must leave every output table identical (decision logs included) and retrained policies
  identical. Check against output from the code before the change, not just the tests. Backends
  draw only from the per-agent generators they are given; something new that needs random numbers
  gets its own seed stream (`seeding.py`), never extra draws from an existing one.
- **Base defaults don't change.** New features and real-world values are opt-in config
  (`configs/communities/`, `configs/fire/`, new fields that default to off), so earlier results
  reproduce. `configs/base.yaml` is generated from `src/gye_abm/config.py` (`make config`).
- **Every guessed number is a config field** whose description starts with `[PLACEHOLDER] `
  (the `PH` prefix in `config.py`), never a constant in code.
- **Locked plans.** `analysis/plan*.md` are written before their experiment runs, and their
  SHA-256 goes into every run's manifest. After the runs start, only append under "Deviations".
  Never move or rename them.
- **RL is a normative benchmark**, not a model of behavior; human-like RL (`rl_human`) is only as
  human as the behavioral model it is anchored to. Say so wherever results are reported.
- **The ground truth is synthetic.** Reports say so, and never claim a policy works in the real
  Greater Yellowstone.
- RL training runs on one CPU thread by default so policies reproduce; a GPU (`--device`) is opt-in
  and gives near-copies.

## Where things go

- A default picked without asking: add it to `docs/judgment_calls.md` (numbers are stable; next
  is 73).
- A new result: `docs/results.md`, with the plan it ran under. Keep the README's "Where things
  stand" short.
- Survey answers (`surveys/`), fitted models (`models/`), runs (`runs/`) and caches (`cache/`)
  are git-ignored.

## Fast paths that copy slower reference code

These are checked against the reference by tests. If you change one side, change the other.

- `render/rl_features.py::_fill_rl_row` hard-codes the columns of `rl_obs`; `tests/test_rl.py`
  keeps the original encoder as the reference.
- `rl/rollout.py::run_episode` runs the model directly and repeats `rl/env.py`'s reward
  crediting; `tests/test_rl.py::_env_episode` is the env-driven original.
- `backends/behavioral_models.py::_gbt_raw_predict` uses scikit-learn's private `_raw_predict`;
  `tests/test_behavioral.py` checks that it is taken and matches the public API.
- `Traffic.clear_vehicles()` is the only way to empty the road; it keeps the active-car list in
  step.
