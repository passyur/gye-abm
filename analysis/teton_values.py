# %% [markdown]
# # Where the Teton County values come from
#
# Turns published figures into the model's inputs and writes
# `configs/communities/teton_county.yaml` (the people, on made-up land) and
# `configs/communities/jackson.yaml` (goes on top: Jackson's real land and the local survey).
# Sources and caveats: `docs/teton_county.md`.
#
#     uv run python analysis/teton_values.py            # show the derivations
#     uv run python analysis/teton_values.py --write    # rewrite the setup file

# %%
from __future__ import annotations

import argparse
import itertools
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from scipy.stats import norm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from gye_abm.config import Config

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "configs" / "communities" / "teton_county.yaml"
OUT_JACKSON = OUT.with_name("jackson.yaml")
MAP = "configs/communities/jackson_map.npz"

# ---- published figures (letters: source list in docs/teton_county.md)
OWNED, RENTED, SEASONAL_HOMES = 5656, 3875, 2282  # [A] homes, ACS 2017-2021
SIZE_RENTED = 2.28  # [A] persons per rented home, ACS 2017-2021
RESIDENTS = 23_838  # [A] county's 2022 figure
OVERNIGHT_VISITORS = 19_209  # [A] on an average summer day (June-September) 2022
SEASONAL_WORKERS = 2_980  # [A] on an average summer day 2021, same year as the homes
MEDIAN_INCOME, MEAN_INCOME = 94_498, 159_027  # [A] households, ACS 2017-2021
MEDIAN_OWNER, MEDIAN_RENTER = 119_375, 71_445  # [B] same survey
WALKING_DIFFICULTY = 0.02  # [C] share of people, ACS 2015-2019
MEDIAN_NIGHTS = 4.0  # [D] visitors, nights in Jackson Hole
ALONE, COUPLE = 0.074, 0.286  # [D] type of group
CAMPING = 0.149 + 0.129 + 0.051  # [D] car, RV, backpacking
ALL_LODGING = CAMPING + 0.385 + 0.164 + 0.079 + 0.027 + 0.105  # [D] people could tick several
OWN_RISK_HIGH = 0.41  # [E] residents rating their own risk high, very high or extreme

# ---- [E] again, from the full report: figures the abstract does not give
OWN_RISK = [0.13, 0.46, 0.31, 0.09, 0.01]  # fig. 2: low, moderate, high, very high, extreme
CLEAR_FEET = [0.30, 0.31, 0.31, 0.09]  # fig. 10, assessed: under 5, 5-29, 30-100, over 100 feet
EVACUATED = 0.30  # fig. 21: have evacuated because of a wildfire
MOVED_IN, SURVEYED = 2001, 2021  # average move-in year; answers in by July 2021
SPARE_SITES = 64  # home cells left empty, so that lodging can take a shared cell and seeds differ


@dataclass(frozen=True)
class Value:
    path: str
    value: Any
    how: str


def _income_bands(median: float) -> list[float]:
    """Shares per band from a lognormal with the county's overall mean-to-median ratio."""
    sd = math.sqrt(2 * math.log(MEAN_INCOME / MEDIAN_INCOME))
    b = Config().costs.income_by_band
    edges = [math.sqrt(lo * hi) for lo, hi in itertools.pairwise(b)]
    cdf = [0.0, *(float(norm.cdf(math.log(e / median) / sd)) for e in edges), 1.0]
    return _shares([hi - lo for lo, hi in itertools.pairwise(cdf)])


def _shares(p: list[float]) -> list[float]:
    """Rounded to 3 decimals and still adding up to 1."""
    out = [round(x / sum(p), 3) for x in p]
    i = out.index(max(out))
    out[i] = round(out[i] + 1 - sum(out), 3)
    return out


def values() -> list[Value]:
    base = Config().population["valley_town"]
    homes = OWNED + RENTED + SEASONAL_HOMES
    own, rent, second = _shares([OWNED / homes, RENTED / homes, SEASONAL_HOMES / homes])
    rp = base.homeowner.risk_perception_p
    low, high = sum(rp[:2]), sum(rp[2:])
    risk = _shares(
        [x * (1 - OWN_RISK_HIGH) / low for x in rp[:2]] + [x * OWN_RISK_HIGH / high for x in rp[2:]]
    )
    g = base.tourist.group_size_p
    rest = 1 - ALONE - COUPLE
    group = _shares([ALONE, COUPLE, *(rest * x / sum(g[2:]) for x in g[2:])])
    size = sum((i + 1) * p for i, p in enumerate(base.homeowner.hh_size_p))
    mobility = round(1 - (1 - WALKING_DIFFICULTY) ** size, 2)
    renters = RENTED * SIZE_RENTED
    stay = round((MEDIAN_NIGHTS - 0.5) / math.log(2), 1)  # the model draws 0.5 + exponential
    pop = "population.valley_town"
    tenure = "owner, renter and seasonal homes; other empty homes left out [A]"
    income = "lognormal: median by tenure [B], spread from the county's mean and median [A]"
    walk = "chance that someone in an average household has trouble walking [C]"
    rated = "41% rate their own risk high or worse [E]; shape within each side unchanged"
    return [
        Value("landscape.template", "valley_town", "closest of the three; not a map of Jackson"),
        Value("landscape.n_exits", 3, "north, south, and west over Teton Pass"),
        Value(f"{pop}.owner_share", own, tenure),
        Value(f"{pop}.renter_share", rent, tenure),
        Value(f"{pop}.second_home_share", second, tenure),
        Value(
            f"{pop}.tourist_ratio",
            round(OVERNIGHT_VISITORS / RESIDENTS, 2),
            "overnight visitors per resident, average summer day 2022 [A]; no day visitors",
        ),
        Value(f"{pop}.homeowner.income_band_p", _income_bands(MEDIAN_OWNER), income),
        Value(f"{pop}.homeowner.mobility_limit_p", mobility, walk),
        Value(f"{pop}.homeowner.risk_perception_p", risk, rated),
        Value(f"{pop}.renter.income_band_p", _income_bands(MEDIAN_RENTER), income),
        Value(f"{pop}.renter.mobility_limit_p", mobility, walk),
        Value(
            f"{pop}.renter_extra.seasonal_p",
            round(SEASONAL_WORKERS / (SEASONAL_WORKERS + renters), 2),
            "summer seasonal workers against people in rented homes [A]",
        ),
        Value(f"{pop}.second_home.risk_perception_p", risk, rated),
        Value(f"{pop}.tourist.stay_days_mean", stay, "gives the surveyed median of 4 nights [D]"),
        Value(f"{pop}.tourist.group_size_p", group, "alone 7%, couples 29% [D]; 5 means 5 or more"),
        Value(
            f"{pop}.tourist.lodging_share",
            round(1 - CAMPING / ALL_LODGING, 2),
            "all but car, RV and backcountry camping [D]",
        ),
    ]


def jackson_values() -> list[Value]:
    """Added on top of :func:`values`: the real map, and what only the full survey report has."""
    with np.load(ROOT / MAP, allow_pickle=False) as z:
        sites = int((z["homes"] > 0).sum())
    pop = "population.valley_town"
    own = "owners' own rating of their property, low to extreme [E, fig. 2]"
    past = "have evacuated because of a wildfire [E, fig. 21]"
    clear = [CLEAR_FEET[0] + CLEAR_FEET[1], CLEAR_FEET[2], CLEAR_FEET[3]]
    return [
        Value("landscape.map_file", MAP, "terrain, fuels, roads and buildings; fit/prepare_map.py"),
        Value(
            "landscape.n_residences",
            sites - SPARE_SITES,
            "nearly every 50 m cell with a home; a cell holds one household",
        ),
        Value(
            f"{pop}.initial_ds_p",
            _shares(clear),
            "assessed clear space: under 30 feet, 30-100, over 100 [E, fig. 10]",
        ),
        Value(f"{pop}.homeowner.prior_fire_exp_p", EVACUATED, past),
        Value(f"{pop}.homeowner.risk_perception_p", OWN_RISK, own),
        Value(
            f"{pop}.homeowner.years_in_area_mean",
            float(SURVEYED - MOVED_IN),
            "average move-in year 2001, surveyed 2021 [E]",
        ),
        Value(f"{pop}.second_home.prior_fire_exp_p", EVACUATED, past),
        Value(f"{pop}.second_home.risk_perception_p", OWN_RISK, own),
    ]


HEADER = """\
# Teton County, Wyoming (Jackson). Generated: uv run python analysis/teton_values.py --write
# Values from published figures; everything not listed here is still the placeholder in base.yaml.
# Letters: sources in docs/teton_county.md. The LAND IS STILL MADE UP: this is a generic valley
# town with Teton County's people in it, not a map of Jackson.
#   uv run gye-run -c configs/communities/teton_county.yaml --out runs
"""
HEADER_JACKSON = """\
# Jackson, Wyoming on its real land. Generated: uv run python analysis/teton_values.py --write
# Goes on top of teton_county.yaml. Sources and caveats: docs/teton_county.md. Campgrounds, road
# capacities, bottlenecks and everything else not listed in either file are still placeholders.
#   uv run gye-run -c configs/communities/teton_county.yaml -c configs/communities/jackson.yaml
"""


def to_yaml(vals: list[Value], header: str = HEADER) -> str:
    lines = [header.rstrip()]
    open_: list[str] = []
    for v in vals:
        *parents, leaf = v.path.split(".")
        same = 0
        while same < min(len(open_), len(parents)) and open_[same] == parents[same]:
            same += 1
        lines += ["  " * d + f"{parents[d]}:" for d in range(same, len(parents))]
        open_ = parents
        pad = "  " * len(parents)
        text = yaml.safe_dump(v.value, default_flow_style=True, width=1000).split("\n")[0]
        lines += [f"{pad}# {v.how}", f"{pad}{leaf}: {text}"]
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--write", action="store_true")
    base = Config().model_dump(mode="json")
    for v in values() + jackson_values():
        node: Any = base
        for k in v.path.split("."):
            node = node[k]
        print(f"{v.path}\n    {node}  ->  {v.value}\n    {v.how}")
    if ap.parse_args().write:
        OUT.write_text(to_yaml(values()))
        OUT_JACKSON.write_text(to_yaml(jackson_values(), HEADER_JACKSON))
        print(f"wrote {OUT.relative_to(ROOT)} and {OUT_JACKSON.name}")


if __name__ == "__main__":
    main()
