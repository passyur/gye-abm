from __future__ import annotations

import pytest
from pydantic import ValidationError

from gye_abm.config import Config, dump_defaults_yaml, load_config, parse_override
from tests.conftest import CONFIGS


def test_defaults_validate() -> None:
    cfg = Config()
    assert cfg.landscape.rows == 200
    assert cfg.pop_spec is cfg.population["valley_town"]


def test_base_yaml_is_in_sync_with_defaults() -> None:
    """configs/base.yaml is generated; regenerate with `make config` if this fails."""
    assert (CONFIGS / "base.yaml").read_text() == dump_defaults_yaml()


def test_base_yaml_round_trips() -> None:
    assert load_config([CONFIGS / "base.yaml"]) == Config()


def test_placeholders_are_marked() -> None:
    text = dump_defaults_yaml()
    for key in ("tourist_ratio", "ember_k", "ignition_rate", "reach", "cell_size_m"):
        idx = text.index(f"{key}:")
        assert "[PLACEHOLDER]" in text[max(0, idx - 200) : idx], key


def test_override_parsing() -> None:
    assert parse_override("a.b.c=3") == {"a": {"b": {"c": 3}}}
    assert parse_override("x=[1, 2]") == {"x": [1, 2]}


def test_partial_override_of_dict_entry_keeps_other_fields() -> None:
    cfg = load_config(overrides=["fire.weather_presets.dry.moisture=0.2"])
    assert cfg.fire.weather_presets["dry"].moisture == 0.2
    assert (
        cfg.fire.weather_presets["dry"].wind_speed_ms
        == Config().fire.weather_presets["dry"].wind_speed_ms
    )


def test_unknown_keys_rejected() -> None:
    with pytest.raises(ValidationError):
        load_config(overrides=["landscape.nonsense=1"])


def test_bad_warning_order_rejected() -> None:
    with pytest.raises(ValidationError):
        load_config(overrides=["warnings.go_dist=100"])


@pytest.mark.parametrize("path", sorted((CONFIGS / "policies").glob("*.yaml")))
def test_policy_files_validate(path) -> None:  # type: ignore[no-untyped-def]
    cfg = load_config([path])
    assert cfg.policy.name == path.stem


def test_experiment_files_validate() -> None:
    for p in (CONFIGS / "experiments").glob("*.yaml"):
        load_config([p])


def test_teton_county_setup_matches_its_derivation() -> None:
    """Regenerate with `uv run python analysis/teton_values.py --write` if this fails."""
    from analysis.teton_values import (
        HEADER_JACKSON,
        OUT,
        OUT_JACKSON,
        jackson_values,
        to_yaml,
        values,
    )

    assert OUT.read_text() == to_yaml(values())
    assert OUT_JACKSON.read_text() == to_yaml(jackson_values(), HEADER_JACKSON)
    on_top = {v.path for v in jackson_values()}
    cfg = load_config([OUT, OUT_JACKSON])
    for v in [v for v in values() if v.path not in on_top] + jackson_values():
        node = cfg.model_dump(mode="json")
        for k in v.path.split("."):
            node = node[k]
        assert node == v.value, v.path


def test_teton_county_shares_add_up() -> None:
    from analysis.teton_values import jackson_values, values

    for v in values() + jackson_values():
        if v.path.endswith("_p") and isinstance(v.value, list):
            assert sum(v.value) == pytest.approx(1.0), v.path
            assert min(v.value) > 0
