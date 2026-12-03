"""Validate bounded sales follow-ups and sign the state held by Streamlit."""

import base64
import hmac
import json
import os
from copy import deepcopy
from dataclasses import dataclass
from time import time
from typing import Annotated, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, model_validator
from sqlalchemy.engine import Connection

from conversation import SalesConversation
from localization import Language

from .analytics_engine import find_entity_candidates
from .analytics_plan import (
    MAX_ADDITIONAL_ANALYSES, AnalysisPlan, AnalysisResult, AnalysisStep, AnalyzeIntent, CanonicalPlan, CanonicalStep,
    ClarificationReason, ClarifyIntent, Label, LabelDimension,
)
from .deployment import is_production
from .sales_semantics import LABEL_DIMENSIONS, MEASURES

MAX_STEPS = 1 + MAX_ADDITIONAL_ANALYSES
MAX_CHOICES = 4
STATE_SECONDS = 1800
ScopeField = Literal[
    "measures", "dimensions", "label_filters", "numeric_filters", "period",
    "order_by", "limit", "reference", "comparison", "anomaly_measure",
]
Steps = Annotated[list[CanonicalStep], Field(max_length=MAX_STEPS)]
ChoiceNumber = Annotated[int, Field(strict=True, ge=1, le=MAX_CHOICES)]
CLARIFICATION_FIELDS = {
    "ranking_metric_required": {"measures", "order_by", "reference", "anomaly_measure"},
    "product_ranking_metric_required": {"measures", "order_by", "reference", "anomaly_measure"},
    "metric_required": {"measures", "order_by", "reference", "anomaly_measure"},
    "period_required": {"period", "comparison"},
    "comparison_targets_required": {"comparison", "period", "dimensions"},
    "denominator_required": {"reference", "label_filters", "dimensions", "limit", "order_by"},
    "entity_required": {"label_filters", "comparison", "reference"},
}


class FollowUp(BaseModel):
    model_config = ConfigDict(extra="forbid")

    source: Annotated[int, Field(strict=True, ge=1, le=MAX_STEPS)]
    inherit: Annotated[list[ScopeField], Field(min_length=1, max_length=10)]

    @model_validator(mode="after")
    def unique_fields(self) -> Self:
        if len(set(self.inherit)) != len(self.inherit):
            raise ValueError("Inherit each scope field at most once.")
        return self


class ClarificationOption(BaseModel):
    model_config = ConfigDict(extra="forbid")

    label: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=100)]
    step: CanonicalStep


Options = Annotated[list[ClarificationOption], Field(min_length=2, max_length=MAX_CHOICES)]


class TurnDirective(BaseModel):
    """Optional context operations alongside the versioned plan."""

    model_config = ConfigDict(extra="forbid")

    follow_up: FollowUp | None = None
    choice: ChoiceNumber | None = None
    options: Options | None = None


class PendingClarification(BaseModel):
    model_config = ConfigDict(extra="forbid")

    reason: ClarificationReason
    options: Options
    before: Steps = Field(default_factory=list)
    after: Steps = Field(default_factory=list)

    @model_validator(mode="after")
    def validate_options(self) -> Self:
        if len(self.before) + len(self.after) >= MAX_STEPS:
            raise ValueError("Too many analysis steps.")
        labels = {choice.label.casefold() for choice in self.options}
        if len(labels) != len(self.options):
            raise ValueError("Clarification choices must have distinct labels.")
        fields = CLARIFICATION_FIELDS[self.reason]
        first = self.options[0].step.model_dump(exclude=fields)
        if any(option.step.model_dump(exclude=fields) != first for option in self.options[1:]):
            raise ValueError("Options must keep the rest of the analysis scope fixed.")
        if len({option.step.model_dump_json() for option in self.options}) != len(self.options):
            raise ValueError("Clarification choices must lead to distinct analyses.")
        return self


class SalesState(BaseModel):
    model_config = ConfigDict(extra="forbid")

    prior: Steps = Field(default_factory=list)
    references: Annotated[
        list[Annotated[list[dict[LabelDimension, Label]], Field(max_length=MAX_CHOICES)]],
        Field(max_length=MAX_STEPS),
    ] = Field(default_factory=list)
    pending: PendingClarification | None = None

    @model_validator(mode="after")
    def validate_references(self) -> Self:
        if len(self.references) != len(self.prior):
            raise ValueError("References must correspond to executed steps.")
        return self


class SignedState(BaseModel):
    model_config = ConfigDict(extra="forbid")

    version: Literal["1"] = "1"
    expires: int
    state: SalesState


@dataclass(frozen=True)
class PlannedTurn:
    plan: AnalysisPlan | CanonicalPlan
    continues: bool = False
    pending: PendingClarification | None = None
    notices: tuple[AnalysisStep, ...] = ()


def ranking_choices(step: CanonicalStep, language: Language) -> list[ClarificationOption]:
    """Turn a scoped ranking draft into comparable catalog-backed choices."""
    if (
        step.limit is None or len(step.order_by) != 1 or step.order_by[0].key not in step.measures
        or step.reference or step.comparison or step.anomaly_measure
    ):
        raise ValueError("A ranking draft needs a grouping, one sort direction and a limit.")
    fields = step.model_dump(exclude={"measures", "order_by"})
    choices = []
    for name in ("revenue", "units_sold"):
        measure = MEASURES[name]
        choices.append(ClarificationOption(
            label=measure.turkish if language == "tr" else measure.english,
            step=CanonicalStep.model_validate({
                **fields, "measures": [name],
                "order_by": [{"key": name, "direction": step.order_by[0].direction}],
            }),
        ))
    return choices


class SalesStateConfigurationError(RuntimeError):
    """The backend cannot safely issue production conversation state."""


class ExpiredSalesClarification(ValueError):
    """A pending choice can no longer be used."""


def _signing_key() -> bytes:
    app_key = os.environ["APP_ACCESS_KEY"]
    key = os.getenv("SALES_STATE_SIGNING_KEY", "")
    if not key and not is_production():
        return app_key.encode("ascii")
    if (
        len(key) < 43 or not key.isascii()
        or any(not (character.isalnum() or character in "-_") for character in key)
        or hmac.compare_digest(key, app_key)
    ):
        raise SalesStateConfigurationError
    return key.encode("ascii")


def _signature(key: bytes, session: SalesConversation, encoded: bytes) -> str:
    return hmac.digest(key, b"sales-chat/v1." + session.session_id.bytes + encoded, "sha256").hex()


def read_sales_state(session: SalesConversation) -> SalesState:
    """Accept only backend-authored state bound to the requesting browser session."""
    key = _signing_key()
    if session.token is None:
        return SalesState()
    encoded, _, signature = session.token.partition(".")
    data = encoded.encode("ascii")
    if not hmac.compare_digest(_signature(key, session, data).encode("ascii"), signature.encode("ascii")):
        raise ValueError("Invalid sales conversation state.")
    signed = SignedState.model_validate_json(base64.urlsafe_b64decode(data))
    if signed.expires > int(time()):
        return signed.state
    if signed.state.pending is not None:
        raise ExpiredSalesClarification
    return SalesState()


def issue_sales_state(session: SalesConversation, state: SalesState) -> str:
    """Return a short-lived, backend-authored continuation token."""
    signed = SignedState(expires=int(time()) + STATE_SECONDS, state=state)
    encoded = base64.urlsafe_b64encode(signed.model_dump_json(exclude_none=True).encode("utf-8"))
    return f"{encoded.decode('ascii')}.{_signature(_signing_key(), session, encoded)}"


def match_choice(question: str, pending: PendingClarification) -> int | None:
    """Recognize displayed option numbers and exact option names without a model call."""
    numeric = question.isdecimal()
    ordinal = int(question) if numeric and len(question) <= 2 else 0
    if 1 <= ordinal <= len(pending.options):
        return ordinal
    normalized = question.casefold()
    return next((
        number for number, option in enumerate(pending.options, 1)
        if option.label.casefold() == normalized
    ), ordinal if numeric else None)


def choose_option(
    pending: PendingClarification, choice: int, language: Language,
) -> PlannedTurn:
    if not 1 <= choice <= len(pending.options):
        plan = CanonicalPlan(
            version="1", language=language, intent=ClarifyIntent(reason=pending.reason),
        )
        return PlannedTurn(plan, continues=True, pending=pending)
    step = pending.options[choice - 1].step
    plan = CanonicalPlan(
        version="1", language=language,
        intent=AnalyzeIntent(steps=[*pending.before, step, *pending.after]),
    )
    return PlannedTurn(plan, continues=True)


def _update_period(previous: dict, current: dict) -> dict:
    if not current or {"start_date", "end_date"} & (previous.keys() | current.keys()):
        return current
    merged = previous.copy()
    if {"month", "quarter", "half_year"} & current.keys():
        for field in ("month", "quarter", "half_year"):
            merged.pop(field, None)
    return merged | current


def apply_follow_up(raw_plan: dict, follow_up: FollowUp, state: SalesState) -> None:
    """Copy only named fields into the first step, with explicit values taking precedence."""
    intent = raw_plan.get("intent")
    if (
        follow_up.source > len(state.prior) or not isinstance(intent, dict)
        or intent.get("kind") != "analyze" or not isinstance(intent.get("steps"), list)
        or not intent["steps"] or not isinstance(intent["steps"][0], dict)
    ):
        raise ValueError("A follow-up needs a valid source step and an analysis.")
    current = intent["steps"][0]
    previous = state.prior[follow_up.source - 1].model_dump(mode="json", exclude_none=True)
    period = current.get("period")
    # A relative calendar subperiod on a declared follow-up keeps its year
    # unless the plan supplies a new year (including null for all years).
    if (
        "period" not in follow_up.inherit and isinstance(period, dict) and "year" not in period
        and any(period.get(field) is not None for field in ("month", "quarter", "half_year"))
        and not {"start_date", "end_date"} & period.keys()
        and "year" in previous["period"]
    ):
        period["year"] = previous["period"]["year"]
    for field in follow_up.inherit:
        if field not in current:
            if field in previous:
                current[field] = previous[field]
        elif field == "period" and isinstance(current[field], dict):
            current[field] = _update_period(previous[field], current[field])
        elif field == "label_filters" and isinstance(current[field], dict):
            merged = previous[field] | current[field] if current[field] else {}
            current[field] = {key: value for key, value in merged.items() if value != []}


def directive_from_payload(payload: dict) -> TurnDirective:
    values = {field: payload.pop(field) for field in TurnDirective.model_fields if field in payload}
    return TurnDirective.model_validate_json(json.dumps(values))


def _set_label(data: dict, path: tuple[str | int, ...], label: str) -> None:
    container = data
    for key in path[:-1]:
        container = container[key]
    container[path[-1]] = label


def resolve_entities(
    connection: Connection, steps: list[CanonicalStep],
) -> tuple[list[CanonicalStep], PendingClarification | None]:
    """Resolve typed labels and pause on the first ambiguous entity before aggregating."""
    resolved: list[CanonicalStep] = []
    cache: dict[tuple[LabelDimension, str], list[str]] = {}
    for index, step in enumerate(steps):
        data = step.model_dump()
        slots: list[tuple[LabelDimension, str, tuple[str | int, ...]]] = []
        for dimension, labels in step.label_filters.items():
            for offset, label in enumerate(labels):
                slots.append((dimension, label, ("label_filters", dimension, offset)))
        comparison = step.comparison
        if comparison and comparison.dimension and comparison.values:
            slots.extend(
                (comparison.dimension, label, ("comparison", "values", offset))
                for offset, label in enumerate(comparison.values)
            )
        if step.reference and step.reference.region:
            slots.append(("region", step.reference.region, ("reference", "region")))

        for dimension, label, path in slots:
            key = (dimension, label)
            if key not in cache:
                cache[key] = find_entity_candidates(connection, dimension, label, MAX_CHOICES)
            candidates = cache[key]
            if len(candidates) > 1:
                options = []
                for candidate in candidates:
                    alternative = deepcopy(data)
                    _set_label(alternative, path, candidate)
                    options.append(ClarificationOption(
                        label=candidate, step=CanonicalStep.model_validate(alternative),
                    ))
                return [], PendingClarification(
                    reason="entity_required", before=resolved, after=steps[index + 1:], options=options,
                )
            if candidates:
                _set_label(data, path, candidates[0])
        resolved.append(CanonicalStep.model_validate(data))
    return resolved, None


def executed_state(steps: list[CanonicalStep], results: list[AnalysisResult]) -> SalesState:
    """Keep executed scopes and only the displayed, bounded label references."""
    prior = []
    references = []
    for step, result in zip(steps, results, strict=True):
        data = step.model_dump(exclude={"reverse_rows", "label_grouping"})
        if step.label_grouping == "stored" or step.reverse_rows:
            data["order_by"] = [sort for sort in data["order_by"] if sort["key"] in MEASURES][:1]
        if step.label_grouping == "stored" and step.reference and step.reference.selection != "each_group":
            data["measures"] = ["revenue_share"]
            sorts = [sort for sort in data["order_by"] if sort["key"] in MEASURES]
            if sorts:
                sorts[0]["key"] = "revenue_share"
            data["order_by"] = sorts[:1]
        prior.append(CanonicalStep.model_validate(data))
        labels = [
            {dimension: value for dimension, column in LABEL_DIMENSIONS.items()
             if (value := row.get(column)) and len(value) <= 100}
            for row in result.rows[:MAX_CHOICES]
        ]
        references.append([row for row in labels if row])
    return SalesState(prior=prior, references=references)
