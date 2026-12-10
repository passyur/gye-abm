"""Prompt renderer for the LLM backend: :class:`Observation` + mask -> chat messages.

A prompt is a persona built from the agent's attributes, a summary of memory, the
current situation (cues, warnings, prices, policy), and the allowed actions (the
mask, nothing else). The reply must be JSON against a schema whose ``action``
enum is exactly the allowed actions.

Robustness variants (``backend.llm.prompt``): three paraphrases of every template,
shuffled option order, and a switch that removes the persona. Which variant a
decision used is logged.

Every template string lives in :data:`TEMPLATES`. Changing any of them is a
change to the experiment: bump :data:`TEMPLATE_VERSION`. :func:`template_hash`
fingerprints the exact text and goes into every run manifest.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Any

from gye_abm.agents.actions import Action, ActionMask, DecisionKind, WarningLevel
from gye_abm.agents.observation import Observation
from gye_abm.config import PromptConfig

TEMPLATE_VERSION = "prompts-v1"

TEMPLATES: dict[str, Any] = {
    "system": [
        "You are role-playing a person in a wildfire-prone community at the edge of the "
        "Greater Yellowstone wildlands. Answer as that person would actually behave, not as "
        "an expert would advise. Reply only with JSON.",
        "Imagine you are the person described below, facing a real decision in a small "
        "community near Yellowstone where wildfires happen. Choose what you would really do. "
        "Respond with JSON only.",
        "Put yourself in the shoes of the person described: someone living in or visiting a "
        "fire-prone community near Yellowstone. Pick the option you would realistically "
        "choose. Output JSON only.",
    ],
    "question": {
        "mitigation": [
            "Which one of these will you do this year?",
            "What, if anything, will you do this year to protect against wildfire?",
            "Choose one action for this year.",
        ],
        "insurance": [
            "Will you carry wildfire insurance this year?",
            "Do you buy or keep wildfire coverage for the coming year?",
            "Choose your insurance for this year.",
        ],
        "tenure": [
            "Will you stay in the area or move away?",
            "Do you stay here for another year, or leave the area for good?",
            "Choose whether to stay or move.",
        ],
        "event": [
            "What do you do right now?",
            "Given what you know at this moment, what is your next step?",
            "Choose what you do now.",
        ],
    },
    "answer": 'Answer with JSON: {"action": "<one option id>"%s}.',
    "rationale": ', "rationale": "<one short sentence>"',
    "retry": "That reply was not valid. Answer only with JSON whose action is one of: %s.",
    "no_persona": "You are deciding for a household or group in this community.",
    "options": {
        "no_action": "Do nothing this year",
        "ds_basic": "Clear basic defensible space around the home (cost ${cost})",
        "ds_full": "Full defensible-space treatment out to about 30 m (cost ${cost})",
        "harden": "Harden the home: ember-resistant vents, roof and siding (cost ${cost})",
        "go_bag": "Pack a go-bag and make an evacuation plan (cost ${cost})",
        "ask_landlord": "Ask your landlord to clear defensible space (free to you; they may "
        "or may not do it)",
        "insure": "Carry wildfire insurance this year (premium ${premium} per year)",
        "no_insure": "Go without wildfire insurance this year",
        "stay": "Stay in the area",
        "move": "Move away from the area",
        "prepare": "Get ready to leave (pack, load the car) but stay for now",
        "evacuate_official": "Leave now by the officially announced evacuation route",
        "evacuate_own": "Leave now by a route of your own choosing",
        "wait_and_see": "Wait and see how things develop",
        "defend": "Stay and defend your property",
        "shelter_in_place": "Shelter in place indoors",
        "leave_early": "Leave the area now, before any order to evacuate",
    },
    "warning": {
        "none": "No official warning has reached you.",
        "ready": "Official notice: READY. Be prepared to leave.",
        "set": "Official notice: SET. Be ready to leave at a moment's notice.",
        "go": "Official order: GO. Evacuate now.",
    },
    "income": ["low", "lower-middle", "middle", "upper-middle", "high"],
}

_KIND_KEY = {
    DecisionKind.MITIGATION: "mitigation",
    DecisionKind.INSURANCE: "insurance",
    DecisionKind.TENURE: "tenure",
    DecisionKind.EVENT: "event",
}
_WARN = {
    WarningLevel.NONE: "none",
    WarningLevel.READY: "ready",
    WarningLevel.SET: "set",
    WarningLevel.GO: "go",
}
_DS = {0: "none", 1: "basic", 2: "full"}


def template_hash() -> str:
    text = json.dumps({"version": TEMPLATE_VERSION, "templates": TEMPLATES}, sort_keys=True)
    return hashlib.sha256(text.encode()).hexdigest()[:12]


@dataclass(frozen=True)
class Prompt:
    messages: tuple[tuple[str, str], ...]  # (role, content)
    option_ids: tuple[str, ...]  # displayed order
    schema: dict[str, Any]
    paraphrase: int
    persona: bool
    shuffled: bool

    @property
    def key(self) -> str:
        """Hash of what the model sees (messages + schema): identical prompts share it."""
        blob = json.dumps([self.messages, self.schema], sort_keys=True)
        return hashlib.sha256(blob.encode()).hexdigest()[:16]

    def retry_messages(self, bad_reply: str) -> tuple[tuple[str, str], ...]:
        nudge = TEMPLATES["retry"] % ", ".join(self.option_ids)
        return (*self.messages, ("assistant", bad_reply[:500]), ("user", nudge))


def _bin(x: float, step: float) -> float:
    return round(x / step) * step


def _money(x: float) -> str:
    return f"{round(x, -1):,.0f}"


class PromptRenderer:
    def __init__(self, cfg: PromptConfig, cell_size_m: float) -> None:
        self.cfg = cfg
        self.cell_km = cell_size_m / 1000.0

    def info(self) -> dict[str, Any]:
        return {
            "template_version": TEMPLATE_VERSION,
            "template_hash": template_hash(),
            "variants": self.cfg.model_dump(),
        }

    # ------------------------------------------------------------------ persona

    def persona(self, o: Observation) -> str:
        if not self.cfg.persona:
            return TEMPLATES["no_persona"]
        p = o.profile
        inc = TEMPLATES["income"][max(0, min(4, p.income_band - 1))]
        bits: list[str] = []
        if p.agent_type == "tourist":
            where = "a campground" if p.lodging_type == "camp" else "a lodge"
            bits.append(
                f"You are visiting the area with a group of {p.group_size or p.hh_size}, "
                f"staying {p.stay_days or 0:.0f} days at {where}."
            )
            bits.append(f"Your familiarity with the area is {p.familiarity or 1} on a 1-5 scale.")
        else:
            if p.agent_type == "homeowner":
                bits.append(
                    f"You own and live in a home here; you have lived in the area for "
                    f"{p.years_in_area:.0f} years."
                )
            elif p.agent_type == "renter":
                season = " You came for seasonal work." if p.seasonal else ""
                bits.append(
                    f"You rent your home here on a lease of about "
                    f"{p.lease_years or 1:.0f} year(s).{season}"
                )
            else:
                pm = (
                    "a property manager looks after it"
                    if p.property_manager
                    else ("no one looks after it while you are away")
                )
                bits.append(
                    f"You own a second home here and are present about "
                    f"{(p.share_present or 0) * 100:.0f}% of the fire season; {pm}."
                )
            bits.append(
                f"Household of {p.hh_size}; {inc} income (about ${_money(o.income)} a year)."
            )
        bits.append(
            "You have lived through a wildfire before."
            if p.prior_fire_exp
            else "You have never been through a wildfire."
        )
        bits.append(f"Your worry about wildfire is {p.risk_perception:.0f} on a 1-5 scale.")
        if p.mobility_limit:
            bits.append("Someone in your group has limited mobility.")
        if not p.has_vehicle:
            bits.append("You do not have a vehicle.")
        if self.cfg.persona_extra:
            bits.append(self.cfg.persona_extra)
        return " ".join(bits)

    def memory(self, o: Observation) -> str:
        fires = sorted(m.year for m in o.memory if m.kind == "fire_nearby")
        out = []
        if fires:
            ago = o.year - fires[-1]
            when = "this year" if ago == 0 else f"{ago} year(s) ago"
            out.append(
                f"Wildfire has come near your home {len(fires)} time(s) since you "
                f"arrived, most recently {when}."
            )
        if o.ever("evacuated"):
            out.append("You have evacuated from a fire before.")
        if o.ever("caught"):
            out.append("You were once caught by a fire before you could get out.")
        if o.ever("lost_home"):
            out.append("You have lost a home to wildfire.")
        return " ".join(out)

    # --------------------------------------------------------------- situation

    def situation(self, o: Observation, elapsed_min: float | None) -> str:
        c = self.cfg
        if o.kind is DecisionKind.EVENT:
            out = []
            if elapsed_min is not None:
                t = _bin(elapsed_min, c.time_bin_min)
                out.append(
                    "A wildfire is burning nearby; you have just noticed it."
                    if t <= 0
                    else f"A wildfire is burning nearby; you noticed it about {t:.0f} minutes ago."
                )
            out.append(TEMPLATES["warning"][_WARN[o.warning]])
            if o.flames_visible:
                out.append("You can see flames.")
            elif o.smoke_visible:
                out.append("You can see smoke but no flames.")
            else:
                out.append("You cannot see smoke or flames from where you are.")
            if (o.smoke_visible or o.flames_visible) and o.dist_to_fire is not None:
                km = max(_bin(o.dist_to_fire * self.cell_km, c.distance_bin_km), c.distance_bin_km)
                out.append(f"The fire looks to be about {km:g} km away.")
            left = _bin(o.share_neighbors_evacuated * 100, c.share_bin_pct)
            out.append(f"About {left:.0f}% of your neighbours have already left.")
            if o.prepared:
                out.append("You have already packed and are ready to go.")
            if o.defending:
                out.append("You have been defending your property.")
            out.append(f"Weather: {o.weather}.")
            return " ".join(out)

        if o.kind is DecisionKind.TENURE:
            out = [f"The fire season of year {o.year + 1} is over."]
        else:
            out = [
                f"It is the start of fire season, year {o.year + 1}. Season outlook: {o.weather}."
            ]
        if o.kind is DecisionKind.MITIGATION:
            out.append(
                f"Your home's defensible space: {_DS.get(o.ds_level, 'none')}. "
                f"Home hardened: {'yes' if o.hardened else 'no'}. "
                f"Go-bag ready: {'yes' if o.go_bag else 'no'}."
            )
            nb = _bin(o.share_neighbors_mitigated * 100, c.share_bin_pct)
            out.append(f"About {nb:.0f}% of nearby homes have cleared defensible space.")
            pol = o.policy
            if pol is not None and pol.subsidy_eligible and pol.subsidy_share > 0:
                out.append(
                    f"A local program pays {pol.subsidy_share * 100:.0f}% of defensible "
                    "space and hardening costs for you (prices below are after it)."
                )
            if pol is not None and pol.code_required_ds != "none" and pol.code_enforcement_p > 0:
                out.append(
                    f"Local code requires {pol.code_required_ds} defensible space; about "
                    f"{pol.code_enforcement_p * 100:.0f}% of homes are inspected each year."
                )
            if o.insured and o.premium_if_mitigated < o.premium:
                out.append(
                    f"Your insurance premium would fall from ${_money(o.premium)} to "
                    f"${_money(o.premium_if_mitigated)} with defensible space."
                )
        elif o.kind is DecisionKind.INSURANCE:
            out.append("You are currently insured." if o.insured else "You are not insured now.")
            if o.ds_level == 0 and o.premium_if_mitigated < o.premium:
                out.append(
                    f"With defensible space the premium would be ${_money(o.premium_if_mitigated)}."
                )
        elif o.kind is DecisionKind.TENURE and o.lost_home_this_year:
            out.append("Your home was destroyed by wildfire this past year.")
        return " ".join(out)

    def option_text(self, o: Observation, a: Action) -> str:
        t = TEMPLATES["options"][str(a)]
        return t.format(cost=_money(float(o.prices.get(str(a), 0.0))), premium=_money(o.premium))

    # -------------------------------------------------------------------- all

    def render(
        self,
        o: Observation,
        mask: ActionMask,
        *,
        paraphrase: int,
        order: list[int] | None,
        elapsed_min: float | None = None,
    ) -> Prompt:
        """``order`` permutes the mask's actions (None = mask order)."""
        acts = list(mask.allowed)
        if order is not None:
            acts = [acts[i] for i in order]
        kk = _KIND_KEY[o.kind]
        lines = [self.persona(o)]
        mem = self.memory(o)
        if mem:
            lines.append(mem)
        lines.append(self.situation(o, elapsed_min))
        lines.append(TEMPLATES["question"][kk][paraphrase])
        lines.append("Options:")
        lines += [f"- {a}: {self.option_text(o, a)}" for a in acts]
        rat = TEMPLATES["rationale"] if self.cfg.ask_rationale else ""
        lines.append(TEMPLATES["answer"] % rat)
        props: dict[str, Any] = {"action": {"type": "string", "enum": [str(a) for a in acts]}}
        required = ["action"]
        if self.cfg.ask_rationale:
            props["rationale"] = {"type": "string", "maxLength": self.cfg.rationale_max_chars}
            required.append("rationale")
        schema = {
            "type": "object",
            "properties": props,
            "required": required,
            "additionalProperties": False,
        }
        return Prompt(
            messages=(
                ("system", TEMPLATES["system"][paraphrase]),
                ("user", "\n".join(lines)),
            ),
            option_ids=tuple(str(a) for a in acts),
            schema=schema,
            paraphrase=paraphrase,
            persona=self.cfg.persona,
            shuffled=order is not None,
        )


def parse_reply(text: str | None, allowed: tuple[str, ...]) -> tuple[str | None, str | None]:
    """(action, rationale) from a reply, or (None, None) if it is not usable.

    Tolerates code fences or stray text around one JSON object (some servers do
    not enforce the schema)."""
    if not text:
        return None, None
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end <= start:
        return None, None
    try:
        d = json.loads(text[start : end + 1])
    except json.JSONDecodeError:
        return None, None
    if not isinstance(d, dict):
        return None, None
    act = d.get("action")
    if not isinstance(act, str) or act.strip() not in allowed:
        return None, None
    rat = d.get("rationale")
    return act.strip(), (rat if isinstance(rat, str) else None)
