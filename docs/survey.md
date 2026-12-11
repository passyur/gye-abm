# Using a real survey

Put the survey in a folder under `surveys/` (git-ignored, so answers are never committed) and run:

```bash
uv run python fit/fit_behavioral.py --survey surveys/my_town        # fit
uv run python analysis/survey_score.py --survey surveys/my_town     # score on held-out people
uv run gye-run -o backend.name=behavioral -o backend.behavioral.model_dir=models/behavioral/survey_my_town_s0 --out runs
```

To see the layout and try the commands before there is real data, write a made-up survey:

```bash
uv run python fit/example_survey.py surveys/example
```

## The files

Three tables, CSV or Parquet. Yes/no columns accept true/false, yes/no or 1/0. An empty cell or
`NA` means missing. Names, emails and addresses have no column and are refused: use a number for
each person.

**`respondents`**: one row per person.

| column | values |
|---|---|
| `id` | a whole number, unique |
| `tenure` | `own`, `rent`, `second_home`, `visitor` |
| `years_in_area` | 0 or more |
| `prior_fire_exp` | has lived through a wildfire nearby: yes/no |
| `income_band` | 1–5, matching `costs.income_by_band` in the config (see below) |
| `hh_size` | 1–20; for visitors, the size of the group |
| `mobility_limit` | anyone who would need help leaving: yes/no |
| `risk_perception_1to5` | 1 (not worried) to 5 |
| `insured` | home or contents insurance: yes/no |
| `has_vehicle`, `familiarity_1to5` | optional |
| `weight` | optional survey weight, any scale; give it for everyone or no one |

**`mitigation_actions`**: one row per person, year and *option*, **including options they did not
take**. Leave an option out if it did not apply, for example because the home already had it.

| column | values |
|---|---|
| `id`, `year` | |
| `action` | owners: `ds_basic`, `ds_full` (defensible space), `harden`, `go_bag` (not second homes); renters: `go_bag`, `ask_landlord` |
| `taken` | yes/no |
| `neighbors_mitigated_pct` | optional: share of neighbors who had done something |
| `cost_usd` | optional: price before any subsidy |
| `subsidy_pct` | optional: share a program would pay |
| `premium_saving_usd` | optional: how much their yearly premium would fall; 0 if nothing |

An optional column must be filled in for every row or left out.

**`vignettes`**: "imagine this situation, what would you do?", several per person.

| column | values |
|---|---|
| `id`, `vignette_id` | |
| `warning_level` | `none`, `ready`, `set`, `go` |
| `cues` | `none`, `smoke`, `flames` |
| `neighbors_left_pct` | 0–100 |
| `choice` | `prepare`, `evacuate_official`, `evacuate_own`, `wait_and_see`, `defend`, `shelter_in_place`, `leave_early` (visitors only) |
| `stated_delay_min` | if they would wait or prepare: minutes until they would leave |

**Optional: `insurance_choices`**: "would you buy home (or contents) insurance for the coming
year at this price?" Not for visitors.

| column | values |
|---|---|
| `id`, `question_id` | |
| `premium_usd` | the yearly price quoted |
| `buy` | yes/no |

**Optional: `moving_choices`**: "would you move away from the area because of this?" Owners and
renters only.

| column | values |
|---|---|
| `id`, `question_id` | |
| `situation` | `none`, `fire_nearby` (a fire came close this year), `home_lost` (it burned down) |
| `move` | yes/no |

Say "because of this": the simulation already adds ordinary moves for jobs or family.

**Optional: `alert_reached`** (yes/no, in `respondents`): "The last time officials sent a wildfire
warning for where you were, did you get it?" Leave it empty for people who were never in a
warned area.

## What to ask, and what is lost if you don't

A model cannot respond to something its survey never varied. That is how the first experiments
(M8) went wrong: nobody was asked about premiums, so the insurance discount did nothing.

| to study | ask, and vary between people |
|---|---|
| subsidies | cost *and* share paid (`cost_usd`, `subsidy_pct`) |
| insurance discounts | premium cut (`premium_saving_usd`) |
| neighbors' influence | `neighbors_mitigated_pct`, `neighbors_left_pct` |
| warnings | all four warning levels, crossed with cues |
| going without insurance | `insurance_choices`, with prices from cheap to more than they would pay |
| moving away | `moving_choices`, all three situations |
| early warnings and tourist alerts | `alert_reached`, from visitors too |
| tourists | enough visitors; without them, tourists act like homeowners |

Varying matters as much as asking. If richer people are also the ones quoted bigger savings,
the model cannot tell the two apart: assign the numbers at random.

Both commands print what the survey at hand cannot teach the model, and the fitted model's
`manifest.json` keeps that list.

**If you skip the optional ones,** the rule backend's guesses decide who buys insurance and who
moves, and alert reach stays a placeholder.

**Alert reach is never applied for you.** It describes the place, not one model of its people, so
`fit_behavioral.py` prints it as `-o warnings.reach...` settings to add to *every* run you compare.
The printed numbers are smaller than the survey's share on purpose. The model gives each person a
separate chance to hear each of three warning levels, so 65% hearing *something* is 0.30 per level.
This assumes all three levels were issued.
Groups with fewer than 30 answers are left out. Two cautions: people who never knew they were
warned will leave the question empty, which makes reach look too high, and memory fades.

## Reading the score

30% of people (`truth.test_share`) are held out. Every backend answers the questions they were
asked, each year starting from the person's actual home.

- **`people`** compares the fit group with the held-out group. Its distances are what chance
  alone leaves between two groups of real people, so they are the practical best.
- **`event logloss`**: how surprised the model is by held-out choices; lower is better. It
  should beat `shares_only`, which ignores the situation.
- **`insurance logloss`, `moving logloss`**: the same for those two questions, if asked. Here
  `shares_only` is the share of people who said yes.
- **`same …`**: share of single answers equal to the person's own. Never near 100%, because
  people in the same situation differ. Compare rows with each other.
- **`effects`**: of the effects the held-out people show clearly, how many have the same sign in
  the backend's answers. Nobody knows a real survey's true effects, so there is no list of
  known signs as in the synthetic tests.
- **`facts`**: the six stylized facts. If `people` fails one, the survey does not show it, and a
  backend that "passes" it is not more realistic.

Use the same `--seed` for both commands. Scoring refuses a model that may have seen the held-out
people. If you change the model after looking at the score, it is no longer a held-out score.

## Before trusting it

- **Income bands.** Pass the survey's own bands to both commands and to the simulation, for
  example `-o 'costs.income_by_band=[25000,45000,70000,110000,180000]'` (a typical income for
  each band). The defaults are placeholders.
- **Stated is not actual.** People say what they would do. The model inherits any gap.
- **One place.** The model describes the people surveyed, in that year.
- Weights correct for who answered, only as well as the weights themselves.
- Synthetic-only results (the scorecard's survey axis, `make recovery`) say nothing about a real
  survey's model.
