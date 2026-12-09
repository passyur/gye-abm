"""Policy levers as they apply to one agent: eligibility, prices, context."""

from __future__ import annotations

from gye_abm.agents.actions import Action
from gye_abm.agents.observation import PolicyContext
from gye_abm.config import CostConfig, PolicyConfig

OWNER_TYPES = ("homeowner", "second_home")
SUBSIDISED = (Action.DS_BASIC, Action.DS_FULL, Action.HARDEN)


def subsidy_eligible(agent_type: str, income_band: int, policy: PolicyConfig) -> bool:
    s = policy.subsidy
    return s.share > 0 and agent_type in OWNER_TYPES and income_band <= s.income_cap_band


def landlords_eligible(policy: PolicyConfig) -> bool:
    return policy.subsidy.share > 0 and policy.subsidy.eligibility == "owners_and_landlords"


def policy_context(policy: PolicyConfig, agent_type: str, income_band: int) -> PolicyContext:
    return PolicyContext(
        name=policy.name,
        subsidy_share=policy.subsidy.share,
        subsidy_eligible=subsidy_eligible(agent_type, income_band, policy),
        code_required_ds=policy.code.required_ds,
        code_enforcement_p=policy.code.enforcement_p,
        insurance_discount=policy.insurance.discount,
        landlord_requirement_share=policy.landlord.share_covered,
        tourist_alerts=(
            policy.tourist_alerts.tourist_reach is not None
            or policy.tourist_alerts.lodging_briefing
        ),
    )


def gross_prices(
    agent_type: str, ds_level: int, property_manager: bool | None, costs: CostConfig
) -> dict[str, float]:
    mult = 1.0
    if agent_type == "second_home":
        mult = costs.remote_mult_with_pm if property_manager else costs.remote_mult_without_pm
    full = costs.ds_full - (costs.ds_basic if ds_level >= 1 else 0.0)
    return {
        str(Action.NO_ACTION): 0.0,
        str(Action.DS_BASIC): costs.ds_basic * mult,
        str(Action.DS_FULL): max(full, 0.0) * mult,
        str(Action.HARDEN): costs.harden * mult,
        str(Action.GO_BAG): costs.go_bag,
        str(Action.ASK_LANDLORD): 0.0,
    }


def net_prices(gross: dict[str, float], eligible: bool, policy: PolicyConfig) -> dict[str, float]:
    if not eligible:
        return dict(gross)
    share = policy.subsidy.share
    return {
        k: v * (1 - share) if k in {str(a) for a in SUBSIDISED} else v for k, v in gross.items()
    }


def cost_to_upgrade(from_level: int, to_level: int, costs: CostConfig) -> float:
    """Cost of raising a structure's defensible space (used by enforcement and landlords)."""
    price = {0: 0.0, 1: costs.ds_basic, 2: costs.ds_full}
    return max(price[to_level] - price[from_level], 0.0)
