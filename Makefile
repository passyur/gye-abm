.PHONY: install test test-slow lint typecheck check config schema noop gif run sanity planted facts fit fit-premium recovery llm-demo train-rl rl-eval train-human scorecard human-tradeoff scorecard-figure experiments pilot figures train-rerun experiments-rerun figures-rerun reach tourists teton map jackson fires calibrate jackson-cal calibrate2 jackson-cal2 run-sweep fire-history fit-runs blowups clean

install:
	uv sync

test:
	uv run pytest

test-slow:
	uv run pytest -m slow

lint:
	uv run ruff check src tests analysis fit train
	uv run ruff format --check src tests analysis fit train

typecheck:
	uv run mypy

check: lint typecheck test

# Regenerate configs/base.yaml from the pydantic defaults.
config:
	uv run python -c "from gye_abm.config import dump_defaults_yaml; open('configs/base.yaml','w').write(dump_defaults_yaml())"

# Regenerate the survey JSON Schema from the pydantic row models.
schema:
	uv run python -c "from gye_abm.truth.schema import write_json_schema; write_json_schema()"

noop:
	uv run gye-run --noop --out runs

gif:
	uv run python -m gye_abm.world.render --out analysis/figures/fire.gif

run:
	uv run gye-run -c configs/base.yaml --out runs

sanity:
	uv run python analysis/policy_sanity.py

# M4 acceptance: every flipped stylized fact must be caught.
planted:
	uv run python analysis/planted_error.py --seeds 0 1 2 --mode flipped
	uv run python analysis/planted_error.py --seeds 0 1 2 --mode off

# Which stylized facts each backend reproduces on held-out respondents.
facts:
	uv run python analysis/stylized_facts.py --backends rules random

# M5: fit the behavioral backend (MNL + GBT) on the truth's fit split.
fit:
	uv run python fit/fit_behavioral.py --seed 0

# The same, from a survey that also asks about premiums, so the insurance discount works.
# Kept apart: the M8 runs and the human-like RL policies belong to truth_s0.
fit-premium:
	uv run python fit/fit_behavioral.py --seed 0 -o truth.premium_question=true \
		--out models/behavioral/premium_s0

# M5 acceptance: fitted MNL recovers truth signs on held-out respondents.
recovery:
	uv run python analysis/behavioral_recovery.py --seeds 0 1 2

# M6: 1-year LLM run on a laptop (Ollama). Run twice: the second is served from cache.
llm-demo:
	uv run gye-run -c configs/experiments/llm_laptop_1yr.yaml --out runs/llm

# M7: train the RL policy, one run per training seed (on HPC: hpc/train_rl.slurm).
train-rl:
	for s in 0 1 2; do uv run python train/train_rl.py -c configs/train/ppo_small.yaml --train-seed $$s; done

# M7 acceptance: trained policies vs rules on held-out eval seeds, plus training-seed spread.
rl-eval:
	uv run python analysis/rl_eval.py -c configs/train/ppo_small.yaml

# Human-regularised RL: one policy per penalty strength ($ per nat) and training seed.
train-human:
	for k in 100 1000 3000 10000; do for s in 0 1 2; do \
		uv run python train/train_rl.py -c configs/train/ppo_human.yaml \
			-o name=rl_human_k$$k -o human.kl_dollars=$$k --train-seed $$s; done; done

# Reward against human-likeness by penalty strength (reads the scorecard).
human-tradeoff:
	uv run python analysis/human_tradeoff.py

# Cross-paradigm scorecard: every backend on the same axes, seeds and world (cached cells).
scorecard:
	uv run python analysis/scorecard.py -c configs/scorecard/default.yaml

# The scorecard as a figure, with its tables copied where git keeps them.
scorecard-figure:
	uv run python analysis/scorecard_figure.py

# M8: every raw output the analysis needs (hours; resumes where it stopped). On a cluster use
# hpc/grid.slurm. LLM probes are separate: they need `ollama serve` and qwen3:4b.
experiments: scorecard
	uv run python analysis/decision_quality.py
	for g in main quality sensitivity; do uv run gye-grid configs/grids/$$g.yaml || exit 1; done

# M8 pilot: seeds per cell and cost per 1,000 decisions. Never prints which policy did better.
pilot:
	uv run gye-grid configs/grids/pilot.yaml
	uv run python analysis/power.py

# M8 acceptance: rebuild every figure and table from raw run outputs.
figures:
	uv run python analysis/make_figures.py

# RQ3 again after the insurance gap was closed (analysis/plan2.md): new seeds, a behavioral
# model fitted with the premium question, RL retrained on it.
train-rerun: fit-premium
	for s in 0 1 2; do for c in ppo_human_premium ppo_policies; do \
		uv run python train/train_rl.py -c configs/train/$$c.yaml --train-seed $$s || exit 1; \
	done; done

experiments-rerun:
	for g in rl_seeds main2 sensitivity2; do uv run gye-grid configs/grids/$$g.yaml || exit 1; done

figures-rerun:
	uv run python analysis/make_figures.py --rerun

# Follow-up: warnings that reach few people, and a realistic discount (analysis/plan_reach.md)
reach:
	for g in reach reach_low; do uv run gye-grid configs/grids/$$g.yaml || exit 1; done
	uv run python analysis/reach.py

# Follow-up: other numbers of tourists, and other shares of them warned (analysis/plan_tourists.md)
tourists:
	uv run gye-grid configs/grids/tourists.yaml
	uv run python analysis/tourists.py

# Follow-up: the same policies in a town with Teton County's people (analysis/plan_teton.md).
TETON = uv run gye-grid configs/grids/teton.yaml
SMALL = configs/experiments/rl_small.yaml
QUIET = output.decision_log=none,output.agent_snapshots=false
teton:
	$(TETON)
	$(TETON) -o name=teton_default -o "configs=[$(SMALL)]"
	$(TETON) -o name=teton_default_tourists -o "configs=[$(SMALL)]" \
		-o "overrides=[$(QUIET),population.valley_town.tourist_ratio=0.81]"
	$(TETON) -o name=teton_signups -o "overrides=[$(QUIET),warnings.reach.homeowner=0.27,warnings.reach.renter=0.27,warnings.reach.second_home=0.27]"
	uv run python analysis/teton.py

# Jackson's real land from the files in cache/downloads (docs/teton_county.md has the links).
map:
	uv run python fit/prepare_map.py

# Follow-up: the same policies on that land (analysis/plan_jackson.md). About two hours on 14 cores.
JACKSON = uv run gye-grid configs/grids/jackson.yaml
TETON_YAML = configs/communities/teton_county.yaml
TEN = time.years=10,event.ignitions_per_season=1,$(QUIET)
jackson:
	$(JACKSON)
	$(JACKSON) -o name=jackson_land -o "configs=[$(TETON_YAML)]" \
		-o "overrides=[$(TEN),landscape.n_residences=1200,landscape.map_file=configs/communities/jackson_map.npz]"
	$(JACKSON) -o name=jackson_survey -o "overrides=[$(TEN),landscape.map_file=null]"
	$(JACKSON) -o name=jackson_madeup -o "configs=[$(TETON_YAML)]" \
		-o "overrides=[$(TEN),landscape.n_residences=1200]"
	uv run python analysis/jackson.py

# Fire spread against real fires (analysis/plan_fire_calibration.md). Maps from cache/downloads
# (docs/fire_calibration.md has the links); the calibration takes about five minutes on 14 cores.
fires:
	uv run python fit/prepare_fires.py

# Regional fire history cut to the Greater Yellowstone box (docs/fire_history.md has the links).
fire-history:
	uv run python -I fit/prepare_fire_history.py
calibrate:
	uv run python analysis/calibrate_fire.py

# The Jackson comparison again with calibrated fire spread: two setups, about an hour on 14 cores.
CAL = configs/fire/calibrated.yaml
CALPLAN = -o plan=analysis/plan_fire_calibration.md
jackson-cal:
	$(JACKSON) -o name=jackson_cal $(CALPLAN) \
		-o "configs=[$(TETON_YAML),configs/communities/jackson.yaml,$(CAL)]"
	$(JACKSON) -o name=jackson_madeup_cal $(CALPLAN) -o "configs=[$(TETON_YAML),$(CAL)]" \
		-o "overrides=[$(TEN),landscape.n_residences=1200]"
	uv run python analysis/jackson_calibrated.py

# Second calibration: speed rises with wind, burn duration and moisture of extinction fitted too.
calibrate2:
	uv run python analysis/calibrate_fire2.py

CAL2 = configs/fire/calibrated2.yaml
CAL2PLAN = -o plan=analysis/plan_fire_calibration2.md
jackson-cal2:
	$(JACKSON) -o name=jackson_cal2 $(CAL2PLAN) \
		-o "configs=[$(TETON_YAML),configs/communities/jackson.yaml,$(CAL2)]"
	$(JACKSON) -o name=jackson_madeup_cal2 $(CAL2PLAN) -o "configs=[$(TETON_YAML),$(CAL2)]" \
		-o "overrides=[$(TEN),landscape.n_residences=1200]"
	uv run python analysis/jackson_calibrated.py --second

# How common must runs be before policies pay? Placeholder run events, three grids, ~1.5 h.
RUNS = configs/fire/runs_placeholder.yaml
SWEEPPLAN = -o plan=analysis/plan_run_sweep.md
run-sweep:
	for q in 10 30 100; do \
		p=$$(printf '%d.%02d' $$((q / 100)) $$((q % 100))); \
		$(JACKSON) -o name=jackson_runs_q$$q $(SWEEPPLAN) \
			-o "configs=[$(TETON_YAML),configs/communities/jackson.yaml,$(CAL2),$(RUNS)]" \
			-o "overrides=[$(TEN),event.run_probability.dry=$$p,event.run_probability.extreme=$$p]"; \
	done
	uv run python analysis/run_sweep.py

# Rare blow-up fires sized from regional fire history (analysis/plan_blowups.md): the fit, then
# the Jackson comparison with fitted runs (Jackson and made-up land) and q at half and double.
FITRUNS = configs/fire/runs_fitted.yaml
BLOWPLAN = -o plan=analysis/plan_blowups.md
JACKSON_FIT = $(TETON_YAML),configs/communities/jackson.yaml,$(CAL2),$(FITRUNS)
fit-runs:
	uv run python analysis/fit_runs.py
blowups:
	$(JACKSON) -o name=jackson_fitruns $(BLOWPLAN) -o "configs=[$(JACKSON_FIT)]"
	$(JACKSON) -o name=jackson_madeup_fitruns $(BLOWPLAN) \
		-o "configs=[$(TETON_YAML),$(CAL2),$(FITRUNS)]" \
		-o "overrides=[$(TEN),landscape.n_residences=1200]"
	for k in half double; do \
		$(JACKSON) -o name=jackson_fitruns_$$k $(BLOWPLAN) \
			-o "configs=[$(JACKSON_FIT),configs/fire/runs_fitted_q_$$k.yaml]"; \
	done
	uv run python analysis/blowups.py

clean:
	rm -rf runs .pytest_cache .mypy_cache .ruff_cache
