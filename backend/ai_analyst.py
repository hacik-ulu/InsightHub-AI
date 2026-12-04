"""Classify sales questions and answer them with read-only database queries."""

import json
import os
import re
from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from random import uniform
from time import sleep
from typing import Never, Self, get_args

from dotenv import dotenv_values
from fastapi import APIRouter, Depends, HTTPException
from google import genai
from google.genai import types
from pydantic import BaseModel, Field, ValidationError, model_validator
from sqlalchemy.exc import DBAPIError, SQLAlchemyError, TimeoutError as SQLAlchemyTimeout

from conversation import ConversationContext, QuestionText, SalesConversation
from localization import (
    ANALYSIS_SEPARATOR, DEFAULT_LANGUAGE, Language, canonical_label, clarification_message, format_analysis_answer,
    intent_message, translate,
)

from . import database
from .ai_rate_limit import enforce_ai_rate_limit
from .analysis_runtime import (
    GEMINI_TIMEOUT_MS, REPAIR_MIN_MS, AnalysisDeadline, AnalystRoute, execute_analysis_select,
    analysis_request_id, logger, measure_phase, phase_timeout,
)
from .analytics_engine import build_query as _sales_query
from .analytics_engine import build_evidence, format_result, read_date_coverage, use_sales_source
from .analytics_plan import (
    AnalysisPlan, AnalysisResult, AnalysisSpec,
    AnalysisStep, AnalyzeIntent, CanonicalPlan, CanonicalStep, ClarificationReason, ClarifyIntent, PlanComparison,
    PlanIssue, TimeScope,
    adapt_analysis_plan, plan_issues, project_analysis_steps,
)
from .authentication import require_app_access, require_sales_dataset
from .sales_storage import DatasetUnavailable, sales_source
from .bi_provider import ProviderCall, ProviderFailure
from .deployment import is_production
from .missing_sales_metrics import missing_metric_language
from .sales_conversation import (
    MAX_STEPS, ExplicitScope, ExpiredSalesClarification, PendingClarification, PlannedTurn, SalesState,
    SalesStateConfigurationError, apply_follow_up, calendar_only_edit, choose_option, directive_from_payload,
    executed_state, explicit_scope, independent_question, issue_sales_state, match_choice, ranking_choices,
    read_sales_state, resolve_entities, scoped_month_total, verify_scope,
)
from .sales_intent import INTENT_INSTRUCTION, QueryIntent, SalesIntent, compile_intent, provider_schema as _provider_schema
from .sales_semantics import LABEL_GROUP_TERMS, planner_catalog

GEMINI_MODEL = "gemini-3.5-flash-lite"
MAX_PLAN_BYTES = 32768
RETRY_MIN_MS = 3000
EXPLICIT_YEAR = re.compile(r"(?<!\w)(?:19|20|21)\d{2}(?!\d)")
EXPLICIT_DATE = re.compile(r"(?<!\d)\d{4}-\d{2}-\d{2}(?!\d)")
VAGUE_RANK = re.compile(r"\b(?:best|worst|strongest|weakest|en iyi|en kötü|en başarılı)\b")
RANK_TARGET = re.compile(r"\b(?:product\w*|categor\w*|region\w*|ürün\w*|kategori\w*|bölge\w*)\b")
RANK_METRIC = re.compile(
    r"\b(?:revenues?|turnover|units?|quantit\w*|order\w*|profits?|value|sold|"
    r"selling|ciro\w*|gelir\w*|adet\w*|sipariş\w*|tutar\w*|k[aâ]r\w*|satan|satılan)\b",
)
COMPARISON_REQUEST = re.compile(
    r"\b(?:compar\w*|versus|vs|by how much|karşılaştır\w*|kıyasla\w*|arasındaki fark)\b",
)
PERCENT_CHANGE_REQUEST = re.compile(
    r"(?=.*(?:\bpercent\w*\b|\byüzde\w*\b|%))"
    r"(?=.*\b(?:chang\w*|increas\w*|decreas\w*|grow\w*|declin\w*|değiş\w*|art\w*|düş\w*|azal\w*)\b)",
)
router = APIRouter(route_class=AnalystRoute)


class AnalystQuestion(BaseModel):
    question: QuestionText
    language: Language | None = None
    context: ConversationContext = Field(default_factory=list, exclude_if=lambda questions: not questions)
    conversation: SalesConversation | None = None

    @model_validator(mode="after")
    def one_context(self) -> Self:
        if self.conversation is not None and self.context:
            raise ValueError("Use one conversation format.")
        return self


class ClarificationReply(BaseModel):
    reason: str
    options: list[str]


class AnalystReply(BaseModel):
    question: str
    answer: str
    analysis: AnalysisResult
    additional_analyses: list[AnalysisResult] = Field(
        default_factory=list, exclude_if=lambda results: not results,
    )
    conversation_token: str | None = Field(default=None, exclude_if=lambda value: value is None)
    clarification: ClarificationReply | None = Field(default=None, exclude_if=lambda value: value is None)


class AnalystError(Exception):
    """An application error with client-safe text."""

    def __init__(
        self, status_code: int, message: str, *, outcome: str = "temporary_service_error",
        code: str = "provider_error", stage: str = "gemini", path: str | None = None,
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.outcome = outcome
        self.code = code
        self.stage = stage
        self.path = path


def _invalid_plan(issue: PlanIssue, *, after_repair: bool = False) -> AnalystError:
    message = (
        "I could not prepare this analysis. Try specifying the measures, grouping, and dates."
        if after_repair else "The AI service returned an invalid analysis plan."
    )
    return AnalystError(502, message, code=issue.code, stage=issue.stage, path=issue.path)


def _preserves_explicit_dates(question: str, analyses: Sequence[AnalysisSpec]) -> bool:
    """Prevent a provider from silently broadening an explicit numeric date scope."""
    if any(item.operation in {"clarify", "unsupported"} for item in analyses):
        return True
    scopes: list[TimeScope] = []
    labels: list[str] = []
    for item in analyses:
        semantic_comparison = item.semantic.comparison if item.semantic is not None else None
        scopes.extend(item.periods or (semantic_comparison.periods if semantic_comparison else None) or [item])
        labels.extend([*(item.categories or []), *(item.products or []), *(item.regions or [])])
        if semantic_comparison is not None and semantic_comparison.values:
            labels.extend(semantic_comparison.values)
        if item.region is not None:
            labels.append(item.region)
    return _dates_match(question, scopes, labels)


def _canonical_dates_match(question: str, steps: Sequence[CanonicalStep]) -> bool:
    scopes: list[TimeScope] = []
    labels: list[str] = []
    for step in steps:
        comparison = step.comparison
        scopes.extend((comparison.periods if comparison else None) or [step.period])
        labels.extend(label for values in step.label_filters.values() for label in values)
        if comparison and comparison.values:
            labels.extend(comparison.values)
    return _dates_match(question, scopes, labels)


def _dates_match(question: str, scopes: list[TimeScope], labels: list[str]) -> bool:
    explicit_dates = set(EXPLICIT_DATE.findall(question))
    label_years = {year for label in labels for year in EXPLICIT_YEAR.findall(label)}
    requested_years = set(EXPLICIT_YEAR.findall(question)) - label_years
    plan_dates = {
        value.isoformat() for scope in scopes for value in (scope.start_date, scope.end_date)
        if value is not None
    }
    plan_years = {str(scope.year) for scope in scopes if scope.year is not None}
    plan_years.update(value[:4] for value in plan_dates)
    return explicit_dates <= plan_dates and requested_years <= plan_years


def _resolve_intent(question: str, plan: AnalysisPlan) -> AnalysisPlan:
    """Repair a lossy plan only when the request and existing parameters suffice."""
    if plan.operation == "clarify" or (plan.operation == "unsupported" and plan.reason not in {None, "other"}):
        return plan
    wording = question.casefold().replace("\u0307", "")
    target = RANK_TARGET.search(wording)
    if target and VAGUE_RANK.search(wording) and not RANK_METRIC.search(wording):
        reason = (
            "product_ranking_metric_required" if target[0].startswith(("product", "ürün"))
            else "ranking_metric_required"
        )
        return AnalysisPlan(operation="clarify", reason=reason, language=plan.language)
    if plan.additional_analyses:
        return plan
    if plan.operation == "period_comparison" and PERCENT_CHANGE_REQUEST.search(wording):
        return AnalysisPlan.model_validate({**plan.model_dump(), "operation": "percentage_change"})
    if PERCENT_CHANGE_REQUEST.search(wording) and (
        plan.operation == "monthly_revenue"
        or (plan.operation == "aggregate" and plan.group_by in {"month", "year"})
    ):
        raise _invalid_plan(PlanIssue("context", "plan_context_conflict", "plan.period"))
    if plan.operation not in {"aggregate", "revenue_by_category", "revenue_by_region"}:
        return plan
    group = {"revenue_by_category": "category", "revenue_by_region": "region"}.get(
        plan.operation, plan.group_by,
    )
    targets = {"category": plan.categories, "product": plan.products, "region": plan.regions}.get(group or "")
    if (
        COMPARISON_REQUEST.search(wording) and targets and len(targets) == 2
        and plan.metric != "revenue_share" and plan.sort is None
    ):
        return AnalysisPlan.model_validate({
            **plan.model_dump(), "operation": "group_comparison", "group_by": group,
            "metric": plan.metric or "revenue",
        })
    return plan


class InvalidSemanticPlan(ValueError):
    """An allowlisted plan with an incomplete or inconsistent composition."""

    def __init__(self, issue: PlanIssue, message: str) -> None:
        super().__init__(message)
        self.issue = issue


def _raise_plan_issues(error: ValidationError, *, allow_repair: bool, repair_literals: bool = False) -> Never:
    issues = plan_issues(error, repair_literals=repair_literals)
    issue = next((item for item in issues if not item.repairable), issues[0])
    if not allow_repair or not issue.repairable:
        raise _invalid_plan(issue) from None
    fields = ", ".join(dict.fromkeys(item.path for item in issues))
    raise InvalidSemanticPlan(issue, f"Review these incomplete or inconsistent fields: {fields}.") from None


def _validate_canonical_response(question: str, payload: str) -> CanonicalPlan:
    try:
        plan = CanonicalPlan.model_validate_json(payload)
    except ValidationError as error:
        _raise_plan_issues(error, allow_repair=True)
    if isinstance(plan.intent, AnalyzeIntent) and not _canonical_dates_match(question, plan.intent.steps):
        raise InvalidSemanticPlan(
            PlanIssue("context", "plan_context_conflict", "intent.steps.period"),
            "Restore the explicit date scope from the current question.",
        )
    return plan


def _validate_turn(question: str, decoded: dict, state: SalesState) -> PlannedTurn:
    path = "choice" if "choice" in decoded else "options" if "options" in decoded else "follow_up"
    try:
        directive = directive_from_payload(decoded)
        if directive.choice is not None:
            language = decoded.get("language")
            if (
                state.pending is None or directive.follow_up or directive.options
                or decoded.get("version") != "1" or language not in ("en", "tr")
                or set(decoded) != {"version", "language"}
            ):
                raise ValueError("A choice must refer only to the pending clarification.")
            return choose_option(state.pending, directive.choice, language)
        intent = decoded.get("intent")
        clarification = isinstance(intent, dict) and intent.get("kind") == "clarify"
        if directive.follow_up and independent_question(question):
            directive.follow_up = None
        if isinstance(intent, dict) and intent.get("kind") != "analyze" and intent.get("steps") == []:
            del intent["steps"]
        if directive.follow_up and not clarification:
            apply_follow_up(decoded, directive.follow_up, state)
        elif directive.follow_up and directive.follow_up.source > len(state.prior):
            raise ValueError("A clarification needs a valid source step.")
        ranking_draft = None
        if (
            clarification and intent.get("reason") in {"ranking_metric_required", "product_ranking_metric_required"}
            and not directive.options
        ):
            ranking = intent.pop("ranking", None)
            if not isinstance(ranking, dict) or ranking.keys() - {
                "dimensions", "direction", "limit", "period", "label_filters", "numeric_filters",
            }:
                raise InvalidSemanticPlan(
                    PlanIssue("business_rule", "ranking_draft_required", "intent.ranking"),
                    "Include intent.ranking with dimensions, direction, limit and requested scope. Leave steps empty.",
                )
            direction = ranking.pop("direction", None)
            draft = {
                **ranking, "measures": ["revenue"],
                "order_by": [{"key": "revenue", "direction": direction}],
            }
            if directive.follow_up:
                apply_follow_up(
                    {"intent": {"kind": "analyze", "steps": [draft]}}, directive.follow_up, state,
                )
            ranking_draft = CanonicalStep.model_validate_json(json.dumps(draft))
        plan = _validate_canonical_response(question, json.dumps(decoded))
        continues = directive.follow_up is not None
        if ranking_draft is not None:
            try:
                directive.options = ranking_choices(ranking_draft, plan.language)
            except ValueError:
                raise InvalidSemanticPlan(
                    PlanIssue("business_rule", "invalid_ranking_draft", "intent.ranking"),
                    "Use one ranked grouping, an explicit sort direction and a limit in the ranking draft.",
                ) from None
        if directive.options:
            if not isinstance(plan.intent, ClarifyIntent):
                raise ValueError("Only a clarification can have choices.")
            if directive.follow_up and ranking_draft is None:
                for option in directive.options:
                    draft = option.step.model_dump(mode="json", exclude_unset=True)
                    apply_follow_up(
                        {"intent": {"kind": "analyze", "steps": [draft]}}, directive.follow_up, state,
                    )
                    option.step = CanonicalStep.model_validate_json(json.dumps(draft))
            pending = PendingClarification(reason=plan.intent.reason, options=directive.options)
            for option in pending.options:
                if not _canonical_dates_match(question, [option.step]):
                    raise InvalidSemanticPlan(
                        PlanIssue("context", "plan_context_conflict", "options.step.period"),
                        "Preserve explicit dates in every clarification choice.",
                    )
            return PlannedTurn(plan, continues=continues, pending=pending,
                               source=directive.follow_up.source if directive.follow_up else None)
        return PlannedTurn(plan, continues=continues, source=directive.follow_up.source if directive.follow_up else None)
    except InvalidSemanticPlan:
        raise
    except ValidationError as error:
        _raise_plan_issues(error, allow_repair=True)
    except ValueError:
        raise InvalidSemanticPlan(
            PlanIssue("context", "plan_context_conflict", path),
            "Check the follow-up source and the pending choices.",
        ) from None


def _validate_provider_plan(
    question: str, payload: str, state: SalesState | None = None,
) -> AnalysisPlan | CanonicalPlan | PlannedTurn:
    if len(payload.encode("utf-8")) > MAX_PLAN_BYTES:
        raise _invalid_plan(PlanIssue("budget", "plan_budget_exceeded", "plan", repairable=False))
    try:
        decoded = json.loads(payload)
    except ValueError:
        raise _invalid_plan(PlanIssue("format", "provider_invalid_json", "plan", repairable=False)) from None
    if isinstance(decoded, dict) and decoded.get("version") == "2":
        try:
            current_state = state or SalesState()
            requested = explicit_scope(question, current_state)
            _normalize_unbounded_rank(decoded, requested)
            intent = SalesIntent.model_validate_json(json.dumps(decoded))
            if len(intent.queries) + len(intent.unresolved) > MAX_STEPS:
                raise _invalid_plan(PlanIssue("budget", "plan_budget_exceeded", "queries", repairable=False))
            intent = _restore_direct_intent(question, intent, current_state, requested)
            if intent.source is not None and (independent_question(question) or requested.all_groups and requested.sort_direction):
                intent = intent.model_copy(update={"source": None})
            if intent.action == "analyze" and (intent.unresolved or len(intent.queries) > 1):
                return _compile_partial_turn(question, intent, state or SalesState())
            native = compile_intent(intent, state or SalesState())
        except InvalidSemanticPlan:
            raise
        except ValidationError as error:
            _raise_plan_issues(error, allow_repair=True, repair_literals=True)
        except ValueError:
            raise InvalidSemanticPlan(
                PlanIssue("context", "plan_context_conflict", "queries"),
                "Check the action, source and fields explicitly changed by the user.",
            ) from None
        result = _validate_turn(question, native, state or SalesState())
        return replace(result, continues=result.continues or intent.source is not None, source=intent.source)
    if isinstance(decoded, dict) and ("version" in decoded or "intent" in decoded):
        if state is not None:
            return _validate_turn(question, decoded, state)
        return _validate_canonical_response(question, payload)

    # Accept existing provider payloads during migration.
    try:
        plan = _resolve_intent(question, AnalysisPlan.model_validate_json(payload))
    except ValidationError as error:
        rejected = decoded
        if (
            isinstance(rejected, dict) and rejected.get("operation") == "unsupported"
            and rejected.get("reason") == "net_profit" and rejected.get("language") in ("tr", "en")
        ):
            return AnalysisPlan(operation="unsupported", reason="net_profit", language=rejected["language"])
        _raise_plan_issues(
            error, allow_repair=isinstance(rejected, dict) and rejected.get("operation") == "semantic",
        )
    if _preserves_explicit_dates(question, [plan, *(plan.additional_analyses or [])]):
        return plan
    issue = PlanIssue("context", "plan_context_conflict", "plan.period")
    if plan.semantic is not None:
        raise InvalidSemanticPlan(issue, "Restore the explicit date scope from the current question.")
    raise _invalid_plan(issue)


def _normalize_unbounded_rank(decoded: dict, scope: ExplicitScope) -> None:
    """Remove a made-up provider limit before the explicit Top-N budget check."""
    queries = decoded.get("queries")
    if not scope.all_groups or not isinstance(queries, list) or len(queries) != 1:
        return
    query = queries[0]
    if not isinstance(query, dict) or query.get("share") == "combined_ranking":
        return
    dimensions = query.get("dimensions")
    if not isinstance(dimensions, list) or len(dimensions) != len(scope.all_groups) or not all(
        any(isinstance(dimension, str) and dimension.casefold() in LABEL_GROUP_TERMS[group] for dimension in dimensions)
        for group in scope.all_groups
    ):
        return
    ranking = query.get("ranking")
    if isinstance(ranking, dict) and (ranking.get("by") or ranking.get("direction") or scope.sort_direction):
        if scope.sort_direction:
            ranking.setdefault("direction", scope.sort_direction)
        if len(scope.measures) == 1:
            ranking.setdefault("by", next(iter(scope.measures)))
        ranking.pop("limit", None)
    elif query.get("sort_by") or query.get("sort"):
        query.pop("limit", None)


def _restore_direct_intent(question: str, intent: SalesIntent, state: SalesState, scope: ExplicitScope) -> SalesIntent:
    edit = calendar_only_edit(question) if state.prior else None
    if edit and intent.action in {"analyze", "clarify"} and not intent.unresolved and len(intent.queries) <= 1:
        if len(state.prior) != 1 or (state.prior[0].period.start_date and edit.year is None):
            reason = "metric_required" if len(state.prior) != 1 else "period_required"
            return SalesIntent(version="2", language=intent.language, action="clarify", reason=reason)
        if state.prior[0].comparison is not None:
            return SalesIntent(version="2", language=intent.language, action="clarify", reason="comparison_targets_required")
        return SalesIntent(
            version="2", language=intent.language, action="analyze", source=1, queries=[QueryIntent(period=edit)],
        )
    if intent.action in {"analyze", "clarify"} and not intent.unresolved:
        total = scoped_month_total(question, scope)
        if total is not None:
            return SalesIntent(
                version="2", language=intent.language, action="analyze",
                queries=[QueryIntent(measures=total.measures, period=total.period, filters=total.label_filters)],
            )
    if scope.same_period and not scope.months and len(state.prior) == 1 and len(intent.queries) <= 1:
        if intent.action == "analyze" or (intent.action == "clarify" and intent.reason == "period_required"):
            return intent.model_copy(update={
                "action": "analyze", "source": 1, "reason": None, "alternatives": None,
                "queries": intent.queries or [QueryIntent()],
            })
    if scope.comparison_targets and not scope.has_exclusion and scope.measures and len(intent.queries) <= 1:
        if intent.action == "analyze" or (intent.action == "clarify" and intent.reason == "entity_required"):
            dimension, labels = scope.comparison_targets
            query = intent.queries[0] if intent.queries else QueryIntent()
            if query.comparison is not None or query.share or query.ranking or query.sort or query.limit:
                return intent
            filters = dict(query.filters or {})
            if dimension in filters and {
                canonical_label(dimension, label) for label in filters[dimension]
            } - set(labels):
                return intent
            filters.pop(dimension, None)
            query = query.model_copy(update={
                "comparison": PlanComparison(dimension=dimension, values=labels, change="absolute"),
                "measures": sorted(set(query.measures or []) | scope.measures),
                "dimensions": [group for group in query.dimensions or [] if group != dimension],
                "filters": filters,
            })
            return intent.model_copy(update={
                "action": "analyze", "queries": [query], "reason": None, "alternatives": None,
            })
    return intent


def _compile_partial_turn(question: str, intent: SalesIntent, state: SalesState) -> PlannedTurn:
    clarifications = sum(item.reason in get_args(ClarificationReason) for item in intent.unresolved)
    if intent.reason or intent.option is not None or (intent.alternatives and clarifications != 1):
        raise ValueError("Attach each unresolved reason to its own query.")
    executable = intent.model_copy(update={"unresolved": [], "alternatives": None})
    notices = []
    pending = None
    for item in intent.unresolved:
        reason = item.reason
        clarify = reason in get_args(ClarificationReason)
        notice = AnalysisStep(operation="clarify" if clarify else "unsupported", language=intent.language, reason=reason)
        notices.append(notice)
        if pending is None and clarify and (
            intent.alternatives or reason in {"ranking_metric_required", "product_ranking_metric_required"}
        ):
            draft = executable.model_copy(update={
                "action": "clarify", "reason": reason, "source": item.source,
                "queries": [item.query] if item.query is not None else [],
                "alternatives": intent.alternatives,
            })
            pending = _validate_turn("", compile_intent(draft, state), state).pending
    if intent.queries:
        steps = []
        source = intent.source
        first_error = None
        for index, query in enumerate(intent.queries):
            single = executable.model_copy(update={"queries": [query], "source": intent.source if index == 0 else None})
            try:
                canonical = _validate_canonical_response("", json.dumps(compile_intent(single, state)))
            except (InvalidSemanticPlan, ValueError) as error:
                first_error = first_error or error
                notices.append(AnalysisStep(operation="unsupported", language=intent.language, reason="other"))
                if index == 0:
                    source = None
                continue
            assert isinstance(canonical.intent, AnalyzeIntent)
            steps.extend(canonical.intent.steps)
        if not steps:
            assert first_error is not None
            raise first_error
        canonical = CanonicalPlan(version="1", language=intent.language, intent=AnalyzeIntent(steps=steps))
        assert isinstance(canonical.intent, AnalyzeIntent)
        scopes = [*canonical.intent.steps]
        if pending:
            scopes.append(pending.options[0].step)
        if not _canonical_dates_match(question, scopes):
            raise InvalidSemanticPlan(
                PlanIssue("context", "plan_context_conflict", "intent.steps.period"),
                "Preserve the explicit dates of the requested analyses.",
            )
        return PlannedTurn(canonical, source is not None, pending, tuple(notices), source=source)
    first, *rest = notices
    if pending and any(not _canonical_dates_match(question, [option.step]) for option in pending.options):
        raise InvalidSemanticPlan(
            PlanIssue("context", "plan_context_conflict", "options.step.period"),
            "Preserve explicit dates in every clarification choice.",
        )
    return PlannedTurn(AnalysisPlan(**first.model_dump()), intent.source is not None, pending, tuple(rest))


def classify_question(
    question: str, *, context: list[str] | None = None,
    state: SalesState | None = None, answer_language: Language | None = None, personal: bool = False,
) -> AnalysisPlan | CanonicalPlan | PlannedTurn:
    """Ask Gemini for a constrained plan and validate it locally."""
    # Retain the unavailable-profit response for older API clients without
    # exposing their previous questions to the provider or the planner.
    missing_language = missing_metric_language(question, context) if state is None else None
    if missing_language is not None:
        return AnalysisPlan(operation="unsupported", reason="net_profit", language=missing_language)

    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key and not is_production():
        try:
            local_settings = dotenv_values(database.DOTENV_PATH, interpolate=False)
            api_key = (local_settings.get("GEMINI_API_KEY") or "").strip()
        except OSError:
            raise AnalystError(
                503, "The AI analyst configuration is unavailable.", code="provider_configuration",
            ) from None
    if not api_key:
        raise AnalystError(
            503, "The AI analyst requires GEMINI_API_KEY on the backend.", code="provider_configuration",
        )

    contents = question
    instructions = f"{INTENT_INSTRUCTION}\n{planner_catalog()}\nCalendar date (UTC): {datetime.now(UTC).date().isoformat()}."
    if state is not None:
        contents = json.dumps({
            "question": question, "answer_language": answer_language,
            "sales_scope": {
                "prior": [step.model_dump(
                    mode="json", exclude_defaults=True, exclude_none=True,
                    exclude={"label_filters", "comparison", "reference"} if personal else None,
                )
                          for step in state.prior],
                "references": [] if personal else state.references,
                **({"pending_options": [option.label for option in state.pending.options]}
                   if state.pending and not personal else {}),
            },
        }, ensure_ascii=False)

    transport = ProviderCall()
    try:
        retry = types.HttpRetryOptions(attempts=1)
        with genai.Client(
            api_key=api_key,
            enterprise=False,
            http_options=types.HttpOptions(
                timeout=GEMINI_TIMEOUT_MS, retry_options=retry,
                client_args={"event_hooks": {"request": [transport.attach_trace]}},
            ),
        ) as client:
            config = types.GenerateContentConfig(
                system_instruction=instructions,
                response_mime_type="application/json",
                response_json_schema=_provider_schema(
                    has_prior=bool(state and state.prior),
                    has_pending=bool(state and state.pending),
                ),
                thinking_config=types.ThinkingConfig(thinking_level=types.ThinkingLevel.LOW),
                max_output_tokens=2048,
            )
            extra_call_used = False
            try:
                payload = transport.generate(
                    client, model=GEMINI_MODEL, contents=contents, config=config,
                    phase="gemini", timeout_ms=phase_timeout("gemini", GEMINI_TIMEOUT_MS),
                )
            except ProviderFailure as failure:
                if not failure.retryable:
                    raise
                delay_ms = int(uniform(150, 300))
                try:
                    phase_timeout("retry", GEMINI_TIMEOUT_MS, minimum=RETRY_MIN_MS + delay_ms)
                    sleep(delay_ms / 1000)
                    budget = phase_timeout("retry", GEMINI_TIMEOUT_MS, minimum=RETRY_MIN_MS)
                except AnalysisDeadline:
                    logger.info(
                        "bi_provider request_id=%s recovery=retry_skipped_budget code=%s",
                        analysis_request_id(), failure.code,
                    )
                    raise failure from None
                extra_call_used = True
                payload = transport.generate(
                    client, model=GEMINI_MODEL, contents=contents, config=config,
                    phase="retry", timeout_ms=budget,
                )
            try:
                return _validate_provider_plan(question, payload, state)
            except InvalidSemanticPlan as error:
                if extra_call_used:
                    raise _invalid_plan(error.issue) from None
                repair_instruction = instructions + (
                    "\nRe-read the current question and correct the plan. " + str(error)
                    + " Preserve all independent requests, explicit scopes and ranking limits."
                )
                budget = phase_timeout("repair", GEMINI_TIMEOUT_MS, minimum=REPAIR_MIN_MS)
                logger.info(
                    "bi_provider request_id=%s recovery=repair validation_code=%s validation_path=%s",
                    analysis_request_id(), error.issue.code, error.issue.path,
                )
                payload = transport.generate(
                    client, model=GEMINI_MODEL, contents=contents,
                    config=config.model_copy(update={"system_instruction": repair_instruction}),
                    phase="repair", timeout_ms=budget,
                )
                try:
                    return _validate_provider_plan(question, payload, state)
                except InvalidSemanticPlan as invalid:
                    raise _invalid_plan(invalid.issue, after_repair=True) from None
                except AnalystError as invalid:
                    raise AnalystError(
                        502, "I could not prepare this analysis. Try specifying the measures, grouping, and dates.",
                        code=invalid.code, stage=invalid.stage, path=invalid.path,
                    ) from None
    except AnalystError:
        raise
    except AnalysisDeadline as error:
        raise AnalystError(
            504, "The AI service timed out. Try again.",
            code="repair_budget_exhausted" if error.phase == "repair" else "provider_timeout",
            stage="budget", path="plan",
        ) from None
    except ProviderFailure as error:
        raise AnalystError(error.status, str(error), code=error.code) from None
    except ValueError as error:
        logger.info(
            "bi_provider request_id=%s code=provider_protocol_error exception=%s",
            analysis_request_id(), type(error).__name__,
        )
        raise AnalystError(502, "The AI service could not analyze the question.", code="provider_protocol_error") from None

@dataclass
class SalesExecution:
    results: list[AnalysisResult]
    steps: list[CanonicalStep] = field(default_factory=list)
    pending: PendingClarification | None = None


def query_sales(
    plan: AnalysisPlan | CanonicalPlan, *, resolve_labels: bool = False,
    requested_scope: ExplicitScope | None = None, prior: CanonicalStep | None = None, restore_scope: bool = True,
    dataset: str | None = None,
) -> SalesExecution:
    """Resolve intent before querying and evaluate executable steps in one snapshot."""
    if isinstance(plan, AnalysisPlan):
        canonical = adapt_analysis_plan(plan)
        steps = [AnalysisStep.model_validate(plan.model_dump(exclude={"additional_analyses"}))]
        steps.extend(
            AnalysisStep(language=plan.language, **spec.model_dump())
            for spec in plan.additional_analyses or []
        )
    else:
        canonical = plan
        steps = [] if isinstance(plan.intent, AnalyzeIntent) else project_analysis_steps(plan)
    for step in steps:
        if step.operation == "unsupported":
            if step.reason == "invalid_parameters":
                raise AnalystError(
                    422, intent_message(step.reason, DEFAULT_LANGUAGE), outcome="invalid_request",
                    code="invalid_analysis_request", stage="business_rule", path="intent.reason",
                )
            return SalesExecution([AnalysisResult(
                plan=step, status="no_data", rows=[],
                outcome="missing_data" if step.reason == "net_profit" else "unsupported",
            )])
        if step.operation == "clarify":
            return SalesExecution([
                AnalysisResult(plan=step, status="no_data", rows=[], outcome="ambiguous"),
            ])

    assert isinstance(canonical.intent, AnalyzeIntent)
    executable = []
    notices = []
    pending = None
    checked = []
    output_steps = []
    for index, scope in enumerate(canonical.intent.steps):
        verified = scope
        if requested_scope is not None:
            scope_for_step = requested_scope
            if len(requested_scope.parts) == len(canonical.intent.steps) > 1 and all(
                part.measures or not (part.labels or part.months) for part in requested_scope.parts
            ):
                scope_for_step = requested_scope.parts[index]
                if not scope_for_step.matches_measures(scope):
                    notices.extend(_entity_clarification(plan.language, reason="metric_required").results)
                    continue
            elif requested_scope.parts and all(part.measures for part in requested_scope.parts):
                matches = [part for part in requested_scope.parts if part.matches_measures(scope)]
                if len(matches) == 1:
                    scope_for_step = matches[0]
            verified, ambiguity, reason = verify_scope(
                scope, scope_for_step, restore=restore_scope and len(canonical.intent.steps) == 1,
                prior=prior if index == 0 else None,
            )
            if verified is None:
                notices.extend(_entity_clarification(plan.language, reason=reason or "entity_required").results)
                pending = pending or ambiguity
                continue
        checked.append(verified)
        if isinstance(plan, AnalysisPlan):
            legacy_step = steps[index]
            if verified != scope:
                changed_filters = {
                    field: verified.label_filters.get(dimension)
                    for dimension, field in (("category", "categories"), ("product", "products"), ("region", "regions"))
                    if verified.label_filters.get(dimension) != scope.label_filters.get(dimension)
                }
                legacy_step = AnalysisStep.model_validate({
                    **legacy_step.model_dump(), **verified.period.model_dump(), **changed_filters,
                    **({"operation": "aggregate", "top_n": None}
                       if scope.limit and verified.limit is None and legacy_step.operation == "top_n" else {}),
                })
            output_steps.append(legacy_step)
    if not checked:
        return SalesExecution(notices, pending=pending)
    steps = output_steps
    try:
        phase_timeout("db", 1)
        with measure_phase("db"), database.get_engine().begin() as connection:
            phase_timeout("db", 1)
            if connection.dialect.name == "postgresql":
                connection.exec_driver_sql("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ, READ ONLY")
            with use_sales_source(sales_source(connection, dataset)):
                for scope in checked:
                    if resolve_labels and isinstance(plan, CanonicalPlan):
                        try:
                            resolved, ambiguity = resolve_entities(connection, [scope])
                        except ValidationError:
                            resolved, ambiguity = [], None
                        if not resolved:
                            notices.extend(_entity_clarification(plan.language).results)
                            pending = pending or ambiguity
                            continue
                        scope = resolved[0]
                    executable.append(scope)
                coverage = read_date_coverage(connection) if executable and (
                    resolve_labels or isinstance(plan, CanonicalPlan)
                ) else None
                records = [
                    execute_analysis_select(connection, _sales_query(scope)).mappings().all()
                    for scope in executable
                ]
                phase_timeout("db", 1)
    except DatasetUnavailable:
        raise HTTPException(410, "The personal dataset has expired or is unavailable.") from None
    except (AnalysisDeadline, SQLAlchemyTimeout):
        raise AnalystError(
            504, "The sales database timed out. Try again.", code="database_timeout", stage="db",
        ) from None
    except (database.DatabaseConfigurationError, SQLAlchemyError) as error:
        if isinstance(error, DBAPIError) and getattr(error.orig, "sqlstate", None) == "57014":
            raise AnalystError(
                504, "The sales database timed out. Try again.", code="database_timeout", stage="db",
            ) from None
        raise AnalystError(
            503, "Sales data is temporarily unavailable.", code="database_unavailable", stage="db",
        ) from None
    if executable and isinstance(plan, CanonicalPlan):
        steps = project_analysis_steps(plan.model_copy(update={"intent": AnalyzeIntent(steps=executable)}))
    results = []
    for step, scope, rows in zip(steps, executable, records, strict=True):
        result = format_result(step, rows)
        if coverage is not None:
            result.evidence = build_evidence(scope, rows, coverage)
        results.append(result)
    return SalesExecution([*results, *notices], executable, pending)


def _entity_clarification(
    language: Language, pending: PendingClarification | None = None,
    *, reason: ClarificationReason = "entity_required",
) -> SalesExecution:
    plan = AnalysisStep(operation="clarify", language=language, reason=reason)
    return SalesExecution(
        [AnalysisResult(plan=plan, status="no_data", rows=[], outcome="ambiguous")],
        pending=pending,
    )


@router.post(
    "/ai/ask",
    dependencies=[Depends(require_app_access), Depends(enforce_ai_rate_limit)],
    responses={
        401: {"description": "Missing or invalid application key"},
        429: {"description": "AI request limit exceeded"},
        503: {"description": "Application key, AI service, or sales data unavailable"},
    },
)
def ask_sales_question(request: AnalystQuestion, dataset: str | None = Depends(require_sales_dataset)) -> AnalystReply:
    """Return an answer grounded in the configured PostgreSQL sales table."""
    language = request.language or DEFAULT_LANGUAGE
    session = request.conversation
    state = SalesState()
    try:
        if session is not None:
            try:
                state = read_sales_state(session, dataset)
            except ExpiredSalesClarification:
                raise AnalystError(
                    422, "The clarification expired. Please ask the question again.",
                    outcome="invalid_request", code="sales_state_expired", stage="context",
                    path="conversation.token",
                ) from None
            except SalesStateConfigurationError:
                raise AnalystError(
                    503, "The sales conversation is temporarily unavailable.",
                    code="sales_state_configuration", stage="context", path="conversation",
                ) from None
            except ValueError:
                raise AnalystError(
                    422, "This sales conversation is invalid. Start a new chat.", outcome="invalid_request",
                    code="sales_state_invalid", stage="context", path="conversation.token",
                ) from None
            choice = match_choice(request.question, state.pending) if state.pending else None
            if choice is not None and state.pending is not None:
                classified = choose_option(state.pending, choice, language)
            else:
                classified = classify_question(
                    request.question, state=state, answer_language=request.language, personal=dataset is not None,
                )
        elif request.context:
            classified = classify_question(request.question, context=request.context)
        else:
            classified = classify_question(request.question)
        turn = classified if isinstance(classified, PlannedTurn) else PlannedTurn(classified)
        plan = turn.plan
        language = request.language or plan.language
        scope = explicit_scope(request.question, state)
        prior = state.prior[turn.source - 1] if turn.source else None
        if turn.pending and scope.labels and not scope.parts:
            label_scope = replace(scope, months=set(), measures=set(), same_period=False)
            options = []
            for option in turn.pending.options:
                verified, _, _ = verify_scope(option.step, label_scope, restore=not turn.notices, prior=prior)
                if verified is None:
                    break
                options.append(option.model_copy(update={"step": verified}))
            if len(options) == len(turn.pending.options):
                try:
                    pending_scope = PendingClarification.model_validate({
                        **turn.pending.model_dump(), "options": options,
                    })
                except ValidationError:
                    pending_scope = None
                turn = replace(turn, pending=pending_scope)
            else:
                turn = replace(turn, pending=None)
        execution = query_sales(
            plan, resolve_labels=session is not None, requested_scope=scope,
            prior=prior, restore_scope=not turn.notices, dataset=dataset,
        )
    except AnalystError as error:
        headers = {
            "X-Analysis-Outcome": error.outcome, "X-Analysis-Code": error.code,
            "X-Analysis-Stage": error.stage,
        }
        if error.path:
            headers["X-Analysis-Path"] = error.path
        raise HTTPException(
            error.status_code, translate(str(error), language),
            headers=headers,
        ) from None

    notices = [
        AnalysisResult(
            plan=step, rows=[], status="no_data",
            outcome="ambiguous" if step.operation == "clarify" else
            "missing_data" if step.reason == "net_profit" else "unsupported",
        )
        for step in turn.notices
    ]
    result, *additional = [*execution.results, *notices]
    pending = execution.pending or turn.pending
    clarification = None
    token = None
    if session is not None:
        if execution.steps:
            next_state = executed_state(execution.steps, execution.results[:len(execution.steps)])
            next_state = next_state.model_copy(update={"pending": pending})
        else:
            next_state = SalesState(
                prior=state.prior if turn.continues else [],
                references=state.references if turn.continues else [],
                pending=pending,
            )
        token = issue_sales_state(session, next_state, dataset)
    if pending is not None:
        clarification = ClarificationReply(
            reason=pending.reason, options=[option.label for option in pending.options],
        )
    answers = [
        format_analysis_answer(
            item.plan.model_dump(), item.rows, language, outcome=item.outcome,
            comparison=item.comparison.model_dump() if item.comparison is not None else None,
            changes={name: change.model_dump() for name, change in item.changes.items()} if item.changes else None,
            anomaly_status=item.anomaly_status,
            evidence=item.evidence.model_dump(mode="json") if item.evidence is not None else None,
            truncated=item.truncated,
        )
        for item in [result, *additional]
        if not (clarification and item.plan.operation == "clarify" and item.plan.reason == clarification.reason)
    ]
    if clarification:
        answers.append(clarification_message(clarification.reason, clarification.options, language))
    answer = ANALYSIS_SEPARATOR.join(answers)
    return AnalystReply(
        question=request.question,
        answer=answer,
        analysis=result,
        additional_analyses=additional,
        conversation_token=token,
        clarification=clarification,
    )
