"""Configuration schema.

Every tunable number in the model lives here. Values whose description starts
with ``[PLACEHOLDER]`` are stand-ins from the spec that must be calibrated or
swept; nothing downstream may hard-code them.

The pydantic defaults are the single source of truth. ``configs/base.yaml`` is
generated from them (``make config``) and a test keeps the two in sync.
"""

from __future__ import annotations

import copy
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Literal, cast

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

PH = "[PLACEHOLDER] "

TemplateName = Literal["valley_town", "resort_corridor", "park_edge_campground"]
WeatherName = Literal["normal", "dry", "extreme"]
AgentTypeName = Literal["homeowner", "renter", "second_home", "tourist"]
AGENT_TYPES: tuple[AgentTypeName, ...] = ("homeowner", "renter", "second_home", "tourist")
FUEL_NAMES: tuple[str, ...] = (
    "nonburnable",
    "grass",
    "sagebrush",
    "lodgepole",
    "mixed_conifer",
    "developed",
)


class _Base(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


# --------------------------------------------------------------------------- world


class LandscapeConfig(_Base):
    template: TemplateName = Field("valley_town", description="Landscape template name.")
    map_file: str | None = Field(
        None,
        description="Real map to use in place of the template's land (made by fit/prepare_map.py). "
        "rows, cols and cell_size_m must match it; the template still picks the population.",
    )
    rows: int = Field(200, ge=40, description="Grid rows.")
    cols: int = Field(200, ge=40, description="Grid columns.")
    cell_size_m: float = Field(50.0, gt=0, description=PH + "Cell edge length in metres.")
    n_residences: int = Field(600, ge=1, description=PH + "Residential structures.")
    n_lodging: int = Field(30, ge=0, description=PH + "Lodging structures (hotels, motels).")
    n_campsites: int = Field(40, ge=0, description=PH + "Campground cells.")
    n_exits: int = Field(2, ge=1, le=3, description="Road exits (1-3).")
    n_bottlenecks: int = Field(1, ge=0, description="Bridge/canyon bottleneck edges per exit road.")
    elevation_relief_m: float = Field(600.0, description=PH + "Valley floor to ridge relief.")
    noise_smoothing_cells: float = Field(6.0, description="Gaussian sigma for terrain noise.")
    road_capacity_local: int = Field(
        100, description=PH + "Vehicles per event tick on a local road edge."
    )
    road_capacity_highway: int = Field(
        150, description=PH + "Vehicles per event tick on a highway edge."
    )
    road_capacity_bottleneck: int = Field(
        50, description=PH + "Vehicles per event tick across a bridge/canyon bottleneck."
    )


class FuelParams(_Base):
    base_p: float = Field(ge=0, le=1)
    burn_ticks: int = Field(ge=1)
    moisture_offset: float = 0.0


def _default_fuels() -> dict[str, FuelParams]:
    return {
        "nonburnable": FuelParams(base_p=0.0, burn_ticks=1, moisture_offset=0.0),
        "grass": FuelParams(base_p=0.58, burn_ticks=1, moisture_offset=-0.02),
        "sagebrush": FuelParams(base_p=0.50, burn_ticks=2, moisture_offset=0.0),
        "lodgepole": FuelParams(base_p=0.45, burn_ticks=4, moisture_offset=0.03),
        "mixed_conifer": FuelParams(base_p=0.40, burn_ticks=4, moisture_offset=0.04),
        "developed": FuelParams(base_p=0.38, burn_ticks=3, moisture_offset=0.02),
    }


class WeatherPreset(_Base):
    wind_speed_ms: float
    wind_dir_deg: float = Field(45.0, description="Direction the wind blows TOWARD (0 = north).")
    wind_dir_sd_deg: float = 30.0
    moisture: float = Field(description="Dead fuel moisture fraction.")
    spot_mult: float = 1.0
    ignition_rate_mult: float = 1.0
    spread_substeps: int = Field(
        1, ge=1, description="[PLACEHOLDER] CA iterations per event tick (sets max spread rate)."
    )


def _default_weather() -> dict[str, WeatherPreset]:
    return {
        "normal": WeatherPreset(wind_speed_ms=4.0, moisture=0.17, spot_mult=0.5),
        "dry": WeatherPreset(
            wind_speed_ms=7.0,
            moisture=0.12,
            spot_mult=1.0,
            ignition_rate_mult=1.5,
            spread_substeps=2,
        ),
        "extreme": WeatherPreset(
            wind_speed_ms=11.0,
            moisture=0.07,
            spot_mult=2.0,
            ignition_rate_mult=2.0,
            spread_substeps=3,
        ),
    }


class RunSettings(_Base):
    """Spread settings during a run event (see ``EventConfig.run_probability``)."""

    p_scale: float = Field(1.0, ge=0, description=PH + "Multiplier on every fuel's base_p.")
    burn_scale: int = Field(1, ge=1, description=PH + "Multiplier on every fuel's burn_ticks.")
    wind_c2: float | None = Field(None, description="Wind directionality; None keeps fire's.")
    moisture_extinction: float | None = Field(None, description="None keeps fire's.")
    spread_rate_per_ms: float | None = Field(None, description="None keeps fire's.")


class FireConfig(_Base):
    fuels: dict[str, FuelParams] = Field(
        default_factory=_default_fuels, description=PH + "Fuel classes and spread parameters."
    )
    weather_presets: dict[str, WeatherPreset] = Field(default_factory=_default_weather)
    wind_c1: float = Field(0.045, description="Wind speed coefficient (Alexandridis 2008).")
    wind_c2: float = Field(0.131, description="Wind direction coefficient (Alexandridis 2008).")
    slope_a: float = Field(0.078, description="Slope coefficient per degree.")
    moisture_extinction: float = Field(0.30, description="Moisture at which spread stops.")
    spread_rate_per_ms: float | None = Field(
        None,
        ge=0,
        description="When set, CA iterations per event tick = 1 + this x wind speed (m/s), "
        "carried fractionally between ticks, in place of the preset's spread_substeps: top "
        "speed rises with wind. None keeps the preset's fixed spread_substeps.",
    )
    spread_rate_max: float = Field(
        8.0, ge=1, description="Most CA iterations per event tick when spread_rate_per_ms is set."
    )
    ds_factor: dict[str, float] = Field(
        default_factory=lambda: {"none": 1.0, "basic": 0.55, "full": 0.3},
        description=PH + "Spread multiplier into a structure cell and buffer by defensible space.",
    )
    ds_buffer_radius: int = Field(1, description=PH + "Defensible-space buffer radius (cells).")
    harden_factor: float = Field(
        0.5, description=PH + "Spread multiplier into a hardened structure cell."
    )
    defend_factor: float = Field(
        0.7, description=PH + "Spread multiplier while a household defends the structure."
    )
    ember_k: int = Field(6, description=PH + "Max ember spotting distance downwind (cells).")
    ember_p: float = Field(0.004, description=PH + "Per burning cell per tick spotting chance.")
    ember_min_wind_ms: float = Field(3.0, description="No spotting below this wind speed.")
    scar_factor: float = Field(
        0.1, description=PH + "Spread multiplier in freshly burned cells (fuel consumed)."
    )
    scar_recovery_years: int = Field(
        15, description=PH + "Years for burned fuel to recover to full receptivity."
    )
    road_factor: float = Field(
        0.35, description=PH + "Spread multiplier on road cells (verges burn; pavement does not)."
    )
    run: RunSettings = Field(
        default_factory=RunSettings,
        description="Spread settings during a run event: an established fire making a big push.",
    )


class EventConfig(_Base):
    tick_minutes: float = Field(5.0, description=PH + "Event step length in minutes.")
    max_ticks: int = Field(144, description=PH + "Max event length in ticks.")
    ignition_rate: float = Field(
        1.0, description=PH + "Mean ignitions per fire season (Poisson), before weather multiplier."
    )
    ignitions_per_season: int | None = Field(
        None, description="Fixed ignitions per season (overrides the Poisson draw when set)."
    )
    ignition_min_dist_cells: int = Field(15, description=PH + "Min ignition distance from town.")
    ignition_max_dist_cells: int = Field(70, description=PH + "Max ignition distance from town.")
    run_probability: dict[str, float] = Field(
        default_factory=dict,
        description=PH + "Chance, by weather preset, that a fire event is a run: an established "
        "fire (a burned patch) spreading with fire.run settings. Empty: no runs.",
    )
    run_start_radius_cells: int = Field(
        8, ge=1, description=PH + "Radius of the established fire a run starts from (cells)."
    )
    run_start_ha: list[float] = Field(
        default_factory=list,
        description=PH + "Sizes (ha) a run's established fire is drawn from, equally likely. When "
        "set, the fire is a disk of that area whose near edge is at the ignition point and which "
        "lies away from town, clipped at the map edge and kept out of the gap around development. "
        "Empty: a disk of run_start_radius_cells centred on the ignition point.",
    )
    run_cleared_cells: int = Field(
        6,
        ge=0,
        description=PH + "People within this many cells of a run's established fire have left "
        "before the run starts: the fire has been burning for hours.",
    )
    decide_only_when_aware: bool = Field(
        True,
        description="Agents with no cue at all (no smoke, warning or evacuating neighbours) "
        "skip event decisions and stay put. Applies identically to every backend.",
    )
    smoke_radius: int = Field(40, description=PH + "Smoke visible within r cells.")
    flame_radius: int = Field(6, description=PH + "Flames visible within r cells.")
    harm_radius: int = Field(1, description="Fire within this many cells counts as arrival.")
    prep_delay_ticks: int = Field(
        3, description=PH + "Extra departure delay if not prepared beforehand."
    )
    mobility_delay_ticks: int = Field(4, description=PH + "Extra delay with a mobility limit.")
    no_vehicle_delay_ticks: int = Field(6, description=PH + "Extra delay without a vehicle.")
    vehicle_speed_cells: int = Field(60, description=PH + "Free-flow cells per tick.")


class SocialConfig(_Base):
    radius: int = Field(4, description=PH + "Neighbour radius in cells for social cues.")
    long_ties: int = Field(
        0, description=PH + "Random long-range ties per agent (small-world option)."
    )


class WarningConfig(_Base):
    zone_size: int = Field(20, description="Warning zone edge in cells.")
    ready_dist: float = Field(60, description=PH + "Fire front distance (cells) for READY.")
    set_dist: float = Field(35, description=PH + "Fire front distance (cells) for SET.")
    go_dist: float = Field(20, description=PH + "Fire front distance (cells) for GO.")
    reach: dict[str, float] = Field(
        default_factory=lambda: {
            "homeowner": 0.85,
            "renter": 0.75,
            "second_home": 0.8,
            "tourist": 0.4,
        },
        description=PH + "Probability that each warning level reaches an agent, by type.",
    )


class TimeConfig(_Base):
    years: int = Field(1, ge=1, description="Yearly steps in the run.")


# ---------------------------------------------------------------------- population


class HouseholdDist(_Base):
    income_band_p: list[float] = Field(default_factory=lambda: [0.2, 0.25, 0.25, 0.2, 0.1])
    hh_size_p: list[float] = Field(
        default_factory=lambda: [0.3, 0.35, 0.15, 0.15, 0.05], description="Sizes 1..5."
    )
    mobility_limit_p: float = 0.08
    risk_perception_p: list[float] = Field(
        default_factory=lambda: [0.1, 0.25, 0.35, 0.2, 0.1], description="Levels 1..5."
    )
    years_in_area_mean: float = 12.0
    prior_fire_exp_p: float = 0.25
    insured_p: float = 0.8
    vehicle_p: float = 0.97


class RenterExtra(_Base):
    lease_years_mean: float = 1.5
    seasonal_p: float = Field(0.4, description="Share of renters who are seasonal workforce.")
    n_landlords: int = 40


class SecondHomeExtra(_Base):
    share_present_alpha: float = 2.0
    share_present_beta: float = 5.0
    property_manager_p: float = 0.5


class TouristDist(_Base):
    stay_days_mean: float = 3.0
    familiarity_p: list[float] = Field(
        default_factory=lambda: [0.5, 0.3, 0.12, 0.06, 0.02], description="Levels 1..5."
    )
    group_size_p: list[float] = Field(
        default_factory=lambda: [0.15, 0.4, 0.15, 0.2, 0.1], description="Sizes 1..5."
    )
    vehicle_p: float = 0.9
    lodging_share: float = Field(0.6, description="Share in lodging; the rest camp.")
    risk_perception_p: list[float] = Field(default_factory=lambda: [0.2, 0.3, 0.3, 0.15, 0.05])


class PopulationSpec(_Base):
    owner_share: float = Field(0.5, description=PH + "Share of residences owner-occupied.")
    renter_share: float = Field(0.25, description=PH + "Share of residences rented.")
    second_home_share: float = Field(0.25, description=PH + "Share of residences second homes.")
    tourist_ratio: float = Field(
        3.0, description=PH + "Summer tourists (persons) per resident person."
    )
    owner_turnover: float = Field(0.04, description=PH + "Exogenous owner turnover per year.")
    renter_turnover: float = Field(0.25, description=PH + "Exogenous renter turnover per year.")
    initial_ds_p: list[float] = Field(
        default_factory=lambda: [1.0, 0.0, 0.0],
        description=PH + "Share of homes that start with no, basic and full defensible space.",
    )
    homeowner: HouseholdDist = Field(default_factory=HouseholdDist)
    renter: HouseholdDist = Field(
        default_factory=lambda: HouseholdDist(
            income_band_p=[0.35, 0.35, 0.2, 0.08, 0.02],
            years_in_area_mean=3.0,
            prior_fire_exp_p=0.15,
            insured_p=0.35,
            vehicle_p=0.92,
        )
    )
    second_home: HouseholdDist = Field(
        default_factory=lambda: HouseholdDist(
            income_band_p=[0.02, 0.08, 0.2, 0.35, 0.35],
            years_in_area_mean=8.0,
            prior_fire_exp_p=0.15,
            insured_p=0.85,
        )
    )
    renter_extra: RenterExtra = Field(default_factory=RenterExtra)
    second_home_extra: SecondHomeExtra = Field(default_factory=SecondHomeExtra)
    tourist: TouristDist = Field(default_factory=TouristDist)

    @model_validator(mode="after")
    def _shares_sum(self) -> PopulationSpec:
        s = self.owner_share + self.renter_share + self.second_home_share
        if abs(s - 1.0) > 1e-6:
            raise ValueError(f"tenure shares must sum to 1, got {s}")
        ds = self.initial_ds_p
        if len(ds) != 3 or min(ds) < 0 or abs(sum(ds) - 1.0) > 1e-6:
            raise ValueError(f"initial_ds_p needs three shares that sum to 1, got {ds}")
        return self


def _default_population() -> dict[str, PopulationSpec]:
    return {
        "valley_town": PopulationSpec(),
        "resort_corridor": PopulationSpec(
            owner_share=0.35, renter_share=0.2, second_home_share=0.45, tourist_ratio=4.0
        ),
        "park_edge_campground": PopulationSpec(
            owner_share=0.45, renter_share=0.35, second_home_share=0.2, tourist_ratio=5.0
        ),
    }


# --------------------------------------------------------------- economics & actors


class CostConfig(_Base):
    income_by_band: list[float] = Field(
        default_factory=lambda: [30_000.0, 50_000.0, 80_000.0, 120_000.0, 200_000.0],
        description=PH + "Annual household income by band 1..5.",
    )
    ds_basic: float = Field(3_000, description=PH + "Defensible space, basic.")
    ds_full: float = Field(10_000, description=PH + "Defensible space, full (from none).")
    harden: float = Field(25_000, description=PH + "Home hardening.")
    go_bag: float = Field(150, description=PH + "Go-bag and plan.")
    remote_mult_with_pm: float = Field(
        1.15, description=PH + "Cost multiplier for second-home owners with a property manager."
    )
    remote_mult_without_pm: float = Field(
        1.5, description=PH + "Cost multiplier for second-home owners without one."
    )
    structure_value: float = Field(450_000, description=PH + "Replacement value of a residence.")
    contents_value_renter: float = Field(40_000, description=PH + "Renter contents value.")
    evacuation_cost: float = Field(500, description=PH + "Private cost of one evacuation.")
    move_cost: dict[str, float] = Field(
        default_factory=lambda: {"homeowner": 40_000.0, "renter": 5_000.0},
        description=PH + "Private cost of moving away, by agent type (sale, search, moving).",
    )


class InsurerConfig(_Base):
    base_premium: float = Field(1_800, description=PH + "Annual homeowner premium at zero risk.")
    risk_loading: float = Field(4.0, description=PH + "Premium multiplier slope on cell risk.")
    renters_premium: float = Field(220, description=PH + "Annual renters insurance premium.")
    nonrenewal_threshold: float = Field(
        0.75, description=PH + "Cell risk above which unmitigated homes are non-renewed."
    )
    mitigated_level: str = Field("basic", description="DS level that counts as mitigated.")
    coverage: float = Field(
        1.0, ge=0, le=1, description=PH + "Share of an insured loss the insurer pays."
    )


class LandManagerConfig(_Base):
    cells_per_year: int = Field(300, description=PH + "Cells treated per year.")
    placement: Literal["random", "town_buffer"] = "town_buffer"
    treatment_factor: float = Field(0.5, description=PH + "Spread multiplier in treated cells.")
    treatment_years: int = Field(10, description=PH + "Years a treatment lasts.")
    buffer_width: int = Field(12, description="Town buffer width (cells) for placement.")


class LandlordConfig(_Base):
    compliance_p: float = Field(
        0.3, description=PH + "Chance a landlord mitigates when a tenant asks."
    )
    subsidy_compliance_boost: float = Field(
        0.3, description=PH + "Added compliance when landlords are subsidy-eligible."
    )


class AdaptationConfig(_Base):
    experience_radius: int = Field(
        25, description=PH + "Fire within r cells of home counts as experienced."
    )
    rp_bump_nearby: float = Field(0.8, description=PH + "Risk perception bump after nearby fire.")
    rp_bump_warned: float = Field(0.3, description=PH + "Bump after receiving a warning.")
    rp_decay: float = Field(0.15, description=PH + "Yearly decay toward baseline risk perception.")
    memory_len: int = Field(10, description="Entries kept in agent memory.")


# --------------------------------------------------------------------------- policy


class SubsidyPolicy(_Base):
    share: float = Field(0.0, ge=0, le=1, description="Share of mitigation cost covered.")
    eligibility: Literal["owners", "owners_and_landlords"] = "owners"
    income_cap_band: int = Field(5, description="Highest income band eligible (1..5).")


class CodePolicy(_Base):
    required_ds: Literal["none", "basic", "full"] = "none"
    enforcement_p: float = Field(0.0, ge=0, le=1)
    applies_to_rentals: bool = Field(
        False, description=PH + "Whether code enforcement reaches landlord-owned rentals."
    )
    inspection_cost: float = Field(150, description=PH + "Public cost per inspection.")


class InsuranceDiscountPolicy(_Base):
    discount: float = Field(0.0, ge=0, le=1, description="Premium discount when mitigated.")
    nonrenewal_threshold: float | None = Field(
        None, description="Overrides insurer threshold when set."
    )


class WarningPolicy(_Base):
    trigger_dist_mult: float = Field(1.0, description="Multiplier on READY/SET/GO distances.")
    reach_add: dict[str, float] = Field(
        default_factory=dict, description="Added reach per agent type (clipped to 1)."
    )
    program_cost: float = Field(0.0, description=PH + "Public cost per year.")


class TouristAlertPolicy(_Base):
    tourist_reach: float | None = Field(None, description="Overrides tourist reach when set.")
    lodging_briefing: bool = False
    briefing_familiarity_add: int = Field(
        1, description=PH + "Familiarity bump for briefed lodging guests."
    )
    program_cost: float = Field(0.0, description=PH + "Public cost per year.")


class LandlordRequirementPolicy(_Base):
    share_covered: float = Field(0.0, ge=0, le=1)
    required_ds: Literal["basic", "full"] = "basic"


class PolicyConfig(_Base):
    name: str = "baseline"
    subsidy: SubsidyPolicy = Field(default_factory=SubsidyPolicy)
    code: CodePolicy = Field(default_factory=CodePolicy)
    insurance: InsuranceDiscountPolicy = Field(default_factory=InsuranceDiscountPolicy)
    warnings: WarningPolicy = Field(default_factory=WarningPolicy)
    tourist_alerts: TouristAlertPolicy = Field(default_factory=TouristAlertPolicy)
    landlord: LandlordRequirementPolicy = Field(default_factory=LandlordRequirementPolicy)


# -------------------------------------------------------------------------- backend


class RulesConfig(_Base):
    """Parameters of the PMT / PADM baseline. All [PLACEHOLDER]."""

    # PMT mitigation
    threat_exp_w: float = Field(0.5, description=PH + "Threat boost from prior fire experience.")
    threat_recent_w: float = Field(0.5, description=PH + "Threat boost from a fire in memory.")
    threat_social_w: float = Field(0.6, description=PH + "Threat boost from neighbour mitigation.")
    efficacy: dict[str, float] = Field(
        default_factory=lambda: {
            "ds_basic": 0.55,
            "ds_full": 0.75,
            "harden": 0.7,
            "go_bag": 0.5,
            "ask_landlord": 0.35,
        },
        description=PH + "Perceived efficacy by mitigation action.",
    )
    mit_threshold: float = Field(0.35, description=PH + "Base PMT threshold.")
    mit_cost_k: float = Field(8.0, description=PH + "Threshold growth per unit cost/income.")
    mit_noise_sd: float = Field(0.05, description=PH + "Per-decision threshold noise.")
    insurance_horizon_years: float = Field(5, description=PH + "Years of premium savings counted.")
    # insurance
    insure_threshold: float = Field(0.35, description=PH + "Threat above which to buy insurance.")
    # tenure
    move_threshold: float = Field(1.6, description=PH + "Threat above which households move.")
    move_p: float = Field(0.3, description=PH + "Chance to move once above threshold.")
    move_after_loss_p: float = Field(
        0.3, description=PH + "Chance a household leaves after losing its home."
    )
    # PADM evacuation
    warn_w: dict[str, float] = Field(
        default_factory=lambda: {"none": 0.0, "ready": 0.3, "set": 0.6, "go": 1.0}
    )
    smoke_w: float = 0.15
    flame_w: float = 0.7
    social_w: float = 0.5
    proximity_w: float = Field(0.4, description="Weight on 1 - dist/smoke_radius.")
    exp_w: float = Field(0.15, description="Cue boost from prior fire experience.")
    evac_threshold: dict[str, float] = Field(
        default_factory=lambda: {
            "homeowner": 0.65,
            "renter": 0.6,
            "second_home": 0.6,
            "tourist": 0.8,
        },
        description=PH + "PADM cue threshold by type.",
    )
    prepare_frac: float = Field(
        0.5, description="Prepare once cues exceed this share of threshold."
    )
    mean_delay_ticks: dict[str, float] = Field(
        default_factory=lambda: {
            "homeowner": 4.0,
            "renter": 3.0,
            "second_home": 3.0,
            "tourist": 6.0,
        },
        description=PH + "Mean wait-and-see delay (ticks) once threshold is crossed, by type.",
    )
    flame_delay_mult: float = Field(0.3, description="Delay multiplier when flames are visible.")
    defend_p: float = Field(0.1, description=PH + "Chance an able owner with full DS defends.")
    shelter_when_trapped: bool = True
    official_route_p_resident: float = Field(0.6, description=PH + "Resident follows official.")
    official_route_p_tourist: float = Field(0.9, description=PH + "Tourist follows official.")
    leave_early_threshold: float = Field(0.35, description=PH + "Tourist leaves early above this.")


class BehavioralConfig(_Base):
    """Behavioral backend (M5): loads model files written by ``fit/fit_behavioral.py``."""

    model_dir: str = Field(
        "models/behavioral/truth_s0", description="Directory of a fitted behavioral model."
    )
    variant: Literal["mnl", "gbt"] = Field(
        "mnl", description="mnl (primary, interpretable) | gbt (flexible check)."
    )
    reevaluate_on_escalation: bool = Field(
        True,
        description="Redraw the event choice when the warning or cue level rises "
        "(the delay deadline can only move earlier).",
    )


class PromptConfig(_Base):
    """Prompt rendering (M6). The template version is fixed in code; these switch
    the robustness variants that feed the consistency and bias metrics."""

    persona: bool = Field(True, description="Describe the agent's attributes (off = no persona).")
    persona_extra: str = Field(
        "",
        description="Sentence added to every persona. Only for counterfactual bias probes "
        "(analysis/decision_quality.py); leave empty in runs.",
    )
    shuffle_options: bool = Field(
        True, description="Shuffle the order of allowed actions per decision (agent RNG)."
    )
    paraphrase: int = Field(
        -1,
        ge=-1,
        le=2,
        description="Template paraphrase 0-2, or -1 to draw one per decision (agent RNG).",
    )
    ask_rationale: bool = Field(True, description="Ask for a one-sentence rationale (logged only).")
    rationale_max_chars: int = Field(200, ge=20)
    time_bin_min: float = Field(
        15.0,
        gt=0,
        description="Event prompts show elapsed time rounded to this many minutes, so an "
        "unchanged situation renders the same prompt and its decision can be reused.",
    )
    distance_bin_km: float = Field(
        0.5, gt=0, description="Distance to fire is shown in these steps."
    )
    share_bin_pct: float = Field(
        10.0, gt=0, description="Neighbour shares are shown in these steps."
    )


class LLMConfig(_Base):
    """LLM backend (M6): local open-weight model behind an OpenAI-compatible API."""

    client: Literal["openai", "mock"] = Field(
        "openai", description="openai = any OpenAI-compatible server (Ollama, vLLM); mock = tests."
    )
    base_url: str = Field(
        "http://localhost:11434/v1", description="Ollama default; vLLM: :8000/v1."
    )
    api_key_env: str = Field(
        "OPENAI_API_KEY", description="Env var holding an API key, if the server needs one."
    )
    model: str = Field("qwen3:30b-a3b", description=PH + "Model ID as the server names it.")
    quantization: str = Field("Q4_K_M", description=PH + "Recorded in the manifest.")
    temperature: float = Field(0.7, ge=0, description=PH + "Sampling temperature.")
    seed_mode: Literal["per_call", "fixed"] = Field(
        "per_call",
        description="per_call: each request's sampling seed is drawn from the agent's RNG "
        "(heterogeneous, reproducible); fixed: every request uses `seed`.",
    )
    seed: int = Field(0, description="Sampling seed when seed_mode is fixed.")
    max_tokens: int = Field(160, ge=16)
    response_format: Literal["json_schema", "guided_json", "json_object", "none"] = Field(
        "json_schema",
        description="Constrained decoding: json_schema (Ollama, vLLM), guided_json (older "
        "vLLM extra_body), json_object, or none.",
    )
    extra_body: dict[str, Any] = Field(
        default_factory=lambda: {"reasoning_effort": "none"},
        description="Merged into every request body. The default turns off qwen3's thinking "
        "mode on Ollama, which otherwise spends the token budget before answering.",
    )
    timeout_s: float = Field(180.0, gt=0)
    concurrency: int = Field(8, ge=1, description="Requests in flight per batch.")
    retries: int = Field(1, ge=0, description="Retries after an unparseable reply (spec: once).")
    cache_path: str = Field(
        "cache/llm.sqlite", description="Response cache; archive it with the results."
    )
    cache_mode: Literal["readwrite", "readonly", "off"] = Field(
        "readwrite",
        description="readonly replays a cache without a server; a miss falls back (counted).",
    )
    max_calls_per_run: int | None = Field(
        50_000, description=PH + "Model calls allowed per run; beyond it decisions fall back."
    )
    reuse_unchanged: bool = Field(
        True,
        description="Reuse an agent's last decision when its rendered prompt is unchanged "
        "(same event or year). Logged as decision_source=reuse.",
    )
    default_action: dict[str, str] = Field(
        default_factory=lambda: {
            "mitigation": "no_action",
            "insurance": "keep",
            "tenure": "stay",
            "event": "wait_and_see",
        },
        description=PH + "Fallback action per decision kind ('keep' = current insurance "
        "status). Every fallback is counted and logged.",
    )
    prompt: PromptConfig = Field(default_factory=PromptConfig)


class RLConfig(_Base):
    """RL backend (M7): loads a policy written by ``train/train_rl.py``.

    RL is a *normative* benchmark: it learns what is optimal under the reward,
    not what people do.
    """

    model_dir: str = Field("models/rl/rl_small_s0", description="Directory of a trained policy.")
    deterministic: bool = Field(
        False,
        description="Take the most likely allowed action instead of sampling from the policy.",
    )


class RLHumanConfig(_Base):
    """Human-regularised RL backend: a learned adjustment to the behavioral model."""

    model_dir: str = Field(
        "models/rl/rl_human_k10000_s0", description="Directory of a policy trained with `human`."
    )
    anchor_dir: str | None = Field(
        None,
        description="Where the behavioral model it was trained against lives now "
        "(null = the path recorded in training). Must be the same model version.",
    )


class OracleConfig(_Base):
    """Clairvoyant reference (RQ2): knows the event's true fire path."""

    base: Literal["rules", "random", "behavioral", "rl", "rl_human"] = Field(
        "rules", description="Backend that makes the yearly decisions, which the oracle does not."
    )


class BackendConfig(_Base):
    name: str = Field(
        "rules",
        description="Decision backend: rules | random | behavioral | llm | rl | rl_human | oracle.",
    )
    rules: RulesConfig = Field(default_factory=RulesConfig)
    behavioral: BehavioralConfig = Field(default_factory=BehavioralConfig)
    llm: LLMConfig = Field(default_factory=LLMConfig)
    rl: RLConfig = Field(default_factory=RLConfig)
    rl_human: RLHumanConfig = Field(default_factory=RLHumanConfig)
    oracle: OracleConfig = Field(default_factory=OracleConfig)


class RewardConfig(_Base):
    """Per-household reward, computed in every run whatever the backend (M7).

    reward = -(w_structure * uninsured structure/contents loss + w_harm * harm
               + w_mitigation * out-of-pocket mitigation + w_evacuation * evacuation cost
               + w_premium * premiums + w_move * moving cost)
             - risk_aversion * (event loss)^2 / income

    All money is in dollars. RL trains on it; every backend is scored on it.
    """

    harm_per_person: float = Field(
        1_000_000,
        description=PH + "Dollar weight of one person caught in place or entrapped (harm proxy).",
    )
    w_structure: float = Field(1.0, description=PH + "Weight on uninsured structure/contents loss.")
    w_harm: float = Field(1.0, description=PH + "Weight on the harm proxy.")
    w_mitigation: float = Field(1.0, description=PH + "Weight on out-of-pocket mitigation spend.")
    w_evacuation: float = Field(1.0, description=PH + "Weight on evacuation cost.")
    w_premium: float = Field(1.0, description=PH + "Weight on insurance premiums paid.")
    w_move: float = Field(1.0, description=PH + "Weight on the cost of moving away.")
    risk_aversion: float = Field(
        0.0,
        ge=0,
        description=PH + "Optional risk-aversion term: rho * (event loss in $)^2 / income.",
    )


# ----------------------------------------------------------------------------- run


class OutputConfig(_Base):
    decision_log: Literal["none", "changes", "all"] = Field(
        "changes",
        description="Decisions to log: all yearly ones plus event decisions only when an "
        "agent's action changes ('changes'), every event tick ('all'), or none.",
    )
    agent_snapshots: bool = Field(True, description="Write per-year agent snapshots.")
    fire_frames: bool = Field(False, description="Keep per-tick fire frames (for GIFs).")
    oracle_regret: bool = Field(
        False,
        description="Replay every event with the clairvoyant oracle deciding and record each "
        "household's excess cost (regret.parquet). Roughly doubles run time.",
    )


# ---------------------------------------------------------------------- truth (M4)

FactState = Literal["on", "off", "flipped"]
STYLIZED_FACTS: tuple[str, ...] = (
    "experience",
    "renters_mitigate_less",
    "tourists_later_worse_routes",
    "social_influence",
    "cost_income_subsidy",
    "vivid_cues_shrink_delay",
)


def _mit_coefs() -> dict[str, float]:
    return {
        "alpha_ds_basic": -1.0,
        "alpha_ds_full": -2.0,
        "alpha_harden": -2.6,
        "alpha_go_bag": -0.8,
        "alpha_ask_landlord": -1.2,
        "risk_perception": 0.35,
        "prior_fire_exp": 0.6,
        "renter": -0.7,
        "second_home": -0.2,
        "neighbors_mitigated": 1.0,
        "cost_share": -4.0,
        "cost_share_x_subsidy": 4.0,
        # a dollar off the yearly premium counts like five dollars off the price
        "premium_saving": 20.0,
    }


def _evac_coefs() -> dict[str, float]:
    return {
        "alpha_evacuate": -1.5,
        "alpha_prepare": -0.5,
        "alpha_leave_early": -1.0,
        "alpha_defend": -2.5,
        "alpha_shelter": -2.5,
        "warn_ready": 0.5,
        "warn_set": 1.2,
        "warn_go": 2.5,
        "cue_smoke": 0.4,
        "cue_flames": 1.8,
        "neighbors_left": 1.2,
        "prior_fire_exp": 0.5,
        "tourist": -0.8,
        "risk_perception": 0.2,
        "official_route": 0.8,
        "tourist_official_route": -1.0,
        "mobility_shelter": 1.5,
        "mobility_defend": -1.0,
    }


def _delay_coefs() -> dict[str, float]:
    return {
        "intercept_log_min": 4.1,
        "warn_ready": -0.2,
        "warn_set": -0.5,
        "warn_go": -1.0,
        "cue_smoke": -0.3,
        "cue_flames": -1.2,
        "prior_fire_exp": -0.3,
        "tourist": 0.5,
        "neighbors_left": -0.5,
        "person_sd": 0.3,
        "noise_sd": 0.6,
    }


class TruthConfig(_Base):
    """Hidden data-generating process. Never visible to behavioral or LLM backends.

    Coefficients are given with the sign the WUI literature implies; a fact set to
    ``flipped`` negates its coefficients, ``off`` zeroes them. All magnitudes are
    [PLACEHOLDER] and are meant to be swept in sensitivity runs.
    """

    n_respondents: int = Field(
        4000, ge=50, description=PH + "Synthetic respondents (test split must keep power)."
    )
    tenure_shares: dict[str, float] = Field(
        default_factory=lambda: {"own": 0.4, "rent": 0.25, "second_home": 0.1, "visitor": 0.25},
        description=PH + "Respondent tenure mix.",
    )
    recall_years: int = Field(3, ge=1, description="Years of mitigation history per respondent.")
    n_vignettes: int = Field(8, ge=1, description="Evacuation vignettes per respondent.")
    premium_question: bool = Field(
        False,
        description="Also ask how a lower insurance premium would change mitigation. Without it a "
        "model fitted to the survey cannot respond to the insurance discount.",
    )
    test_share: float = Field(0.3, gt=0, lt=1, description="Share of respondents held out.")
    facts: dict[str, FactState] = Field(
        default_factory=lambda: {f: cast(FactState, "on") for f in STYLIZED_FACTS},
        description="Stylized-fact switches: on | off | flipped.",
    )
    scenario_sd: float = Field(
        0.2, description=PH + "Relative SD of the per-scenario draw of each coefficient."
    )
    heterogeneity_sd: float = Field(
        0.3, description=PH + "Log-SD of person-level random slope multipliers."
    )
    person_sd: float = Field(0.8, description=PH + "SD of person random intercepts (logit).")
    mitigation: dict[str, float] = Field(
        default_factory=_mit_coefs, description=PH + "Mitigation utility coefficients."
    )
    evacuation: dict[str, float] = Field(
        default_factory=_evac_coefs, description=PH + "Evacuation choice utility coefficients."
    )
    delay: dict[str, float] = Field(
        default_factory=_delay_coefs, description=PH + "Log stated-delay (minutes) coefficients."
    )
    bootstrap_reps: int = Field(200, ge=20, description="Cluster-bootstrap replicates.")
    ci_level: float = Field(0.95, gt=0, lt=1)
    delay_probe_ticks: int = Field(
        72,
        ge=2,
        description="Max repeated decisions when probing a backend's wait-and-see delay "
        "(72 x 5 min = 6 h; longer waits are recorded as censored).",
    )

    @model_validator(mode="after")
    def _check(self) -> TruthConfig:
        if set(self.facts) != set(STYLIZED_FACTS):
            raise ValueError(f"truth.facts must name exactly {STYLIZED_FACTS}")
        if set(self.tenure_shares) != {"own", "rent", "second_home", "visitor"}:
            raise ValueError("truth.tenure_shares needs own, rent, second_home, visitor")
        if abs(sum(self.tenure_shares.values()) - 1.0) > 1e-6:
            raise ValueError("truth.tenure_shares must sum to 1")
        for name, d, ref in (
            ("mitigation", self.mitigation, _mit_coefs()),
            ("evacuation", self.evacuation, _evac_coefs()),
            ("delay", self.delay, _delay_coefs()),
        ):
            if set(d) != set(ref):
                raise ValueError(f"truth.{name} must have keys {sorted(ref)}")
        return self


class Config(_Base):
    seed: int = Field(0, description="Master seed for the run.")
    weather: WeatherName = "normal"
    time: TimeConfig = Field(default_factory=TimeConfig)
    landscape: LandscapeConfig = Field(default_factory=LandscapeConfig)
    fire: FireConfig = Field(default_factory=FireConfig)
    event: EventConfig = Field(default_factory=EventConfig)
    social: SocialConfig = Field(default_factory=SocialConfig)
    warnings: WarningConfig = Field(default_factory=WarningConfig)
    population: dict[str, PopulationSpec] = Field(default_factory=_default_population)
    costs: CostConfig = Field(default_factory=CostConfig)
    insurer: InsurerConfig = Field(default_factory=InsurerConfig)
    land_manager: LandManagerConfig = Field(default_factory=LandManagerConfig)
    landlords: LandlordConfig = Field(default_factory=LandlordConfig)
    adaptation: AdaptationConfig = Field(default_factory=AdaptationConfig)
    policy: PolicyConfig = Field(default_factory=PolicyConfig)
    backend: BackendConfig = Field(default_factory=BackendConfig)
    reward: RewardConfig = Field(default_factory=RewardConfig)
    output: OutputConfig = Field(default_factory=OutputConfig)
    truth: TruthConfig = Field(default_factory=TruthConfig)

    @model_validator(mode="after")
    def _check(self) -> Config:
        missing = set(FUEL_NAMES) - set(self.fire.fuels)
        if missing:
            raise ValueError(f"fire.fuels missing classes {sorted(missing)}")
        if self.landscape.template not in self.population:
            raise ValueError(f"no PopulationSpec for template {self.landscape.template}")
        w = self.warnings
        if not (w.go_dist <= w.set_dist <= w.ready_dist):
            raise ValueError("warning distances must satisfy go <= set <= ready")
        return self

    @property
    def pop_spec(self) -> PopulationSpec:
        return self.population[self.landscape.template]

    @property
    def weather_preset(self) -> WeatherPreset:
        return self.fire.weather_presets[self.weather]


# ------------------------------------------------------------------ load / merge


def deep_merge(base: dict[str, Any], over: dict[str, Any]) -> dict[str, Any]:
    out = copy.deepcopy(base)
    for k, v in over.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def parse_override(expr: str) -> dict[str, Any]:
    """``a.b.c=value`` -> ``{"a": {"b": {"c": value}}}``; value parsed as YAML."""
    if "=" not in expr:
        raise ValueError(f"override must look like key.path=value, got {expr!r}")
    key, raw = expr.split("=", 1)
    value: Any = yaml.safe_load(raw)
    for part in reversed(key.strip().split(".")):
        value = {part: value}
    assert isinstance(value, dict)
    return value


_DEFAULT_CONFIG_DICT: dict[str, Any] | None = None
_YAML_CACHE_LIMIT = 128
_YAML_CACHE: dict[tuple[str, int, int], dict[str, Any]] = {}


def _merge_inplace(dst: dict[str, Any], src: Mapping[str, Any]) -> None:
    for k, v in src.items():
        if isinstance(v, Mapping) and isinstance(dst.get(k), dict):
            _merge_inplace(dst[k], v)
        else:
            dst[k] = copy.deepcopy(v) if isinstance(v, (dict, list)) else v


def _load_yaml_cached(path: str | Path) -> dict[str, Any]:
    p = Path(path).resolve()
    st = p.stat()
    key = (str(p), st.st_mtime_ns, st.st_size)
    cached = _YAML_CACHE.get(key)
    if cached is not None:
        return cached
    data = yaml.safe_load(p.read_text()) or {}
    if not isinstance(data, dict):
        raise ValueError(f"{path}: top level must be a mapping")
    if len(_YAML_CACHE) >= _YAML_CACHE_LIMIT:
        _YAML_CACHE.clear()
    _YAML_CACHE[key] = data
    return data


def load_yaml(path: str | Path) -> dict[str, Any]:
    return copy.deepcopy(_load_yaml_cached(path))


def load_config(
    paths: Sequence[str | Path] | None = None, overrides: Sequence[str] | None = None
) -> Config:
    """Merge YAML files left to right onto the defaults, then ``key=value`` overrides.

    Merging onto the full default tree means a partial override such as
    ``fire.weather_presets.dry.moisture=0.1`` keeps the preset's other fields.
    """
    global _DEFAULT_CONFIG_DICT
    if _DEFAULT_CONFIG_DICT is None:
        _DEFAULT_CONFIG_DICT = Config().model_dump(mode="json")
    data: dict[str, Any] = copy.deepcopy(_DEFAULT_CONFIG_DICT)
    for p in paths or []:
        _merge_inplace(data, _load_yaml_cached(p))
    for o in overrides or []:
        _merge_inplace(data, parse_override(o))
    return Config.model_validate(data)


# --------------------------------------------------------------- YAML dump


def _emit(model: BaseModel, indent: int, lines: list[str]) -> None:
    pad = "  " * indent
    fields = type(model).model_fields
    for name, info in fields.items():
        value = getattr(model, name)
        if info.description:
            lines.append(f"{pad}# {info.description}")
        if isinstance(value, BaseModel):
            lines.append(f"{pad}{name}:")
            _emit(value, indent + 1, lines)
        elif (
            isinstance(value, dict) and value and isinstance(next(iter(value.values())), BaseModel)
        ):
            lines.append(f"{pad}{name}:")
            for k, v in value.items():
                lines.append(f"{pad}  {k}:")
                _emit(v, indent + 2, lines)
        else:
            dumped = yaml.safe_dump(value, default_flow_style=True, width=10_000).strip()
            if dumped.endswith("\n..."):
                dumped = dumped[: -len("\n...")]
            dumped = dumped.removesuffix("...").strip()
            lines.append(f"{pad}{name}: {dumped}")


def dump_defaults_yaml() -> str:
    lines = [
        "# GENERATED from gye_abm.config defaults by `make config`. Do not edit by hand.",
        "# Values whose comment starts with [PLACEHOLDER] must be calibrated or swept.",
        "",
    ]
    _emit(Config(), 0, lines)
    return "\n".join(lines) + "\n"
