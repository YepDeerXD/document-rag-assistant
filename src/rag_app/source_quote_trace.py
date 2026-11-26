"""Opt-in, access-minimized evidence-card hash observations.

Observing the selected cards before one writer is NOT proof that later recovery
or alternate routes used exactly those cards. Never claim prompt completeness,
semantic support, source authenticity, or retain raw unvalidated identifiers.
"""
from __future__ import annotations

from hashlib import sha256
import os
import re
from time import perf_counter

MAX_TRACE_ROWS = 256
SHA256 = re.compile(r"[a-fA-F0-9]{64}\Z")
SAFE_LOCATION = re.compile(
    r"(?:page:[0-9]{1,6}|block:[0-9]{1,8}(?:/[A-Za-z0-9_.-]{1,32}){0,3}|text)\Z"
)
STAGES = frozenset({
    "initial_selected", "linked_direct", "direct_table",
    "enumeration_retry", "recovery_rewrite", "recovery_search",
    "source_modality_rewrite", "source_outcome_rewrite", "source_actor_rewrite",
})

# Model-stage diagnostics are deliberately independent of quote/source text:
# nothing in a model-generated status, review, or claim is an entailment proof.
# They are opt-in only; all normal answer paths remain unchanged.
MAX_MODEL_STAGE_EVENTS = 128


def should_trace_model_stages(diagnostics: bool) -> bool:
    return diagnostics is True and os.environ.get(
        "RAG_MODEL_STAGE_TRACE_SHADOW", "0") == "1"


def _model_stage(schema) -> str:
    properties = schema.get("properties") if isinstance(schema, dict) else None
    if not isinstance(properties, dict):
        return "other"
    names = set(properties)
    if {"supported", "complete"} <= names:
        return "claim_reviewer"
    if "claims" in names:
        return "claim_writer"
    if "evidence_ids" in names:
        return "evidence_selector"
    return "other"


def _reported_count(value):
    return min(len(value), 10000) if isinstance(value, list) else None


class ModelStageTraceClient:
    """Delegate model calls unchanged, retaining only bounded shape metadata.

    No messages, original source excerpts, user identifiers, original document
    contents, raw model outputs, hashes of private prompts, or error strings are
    stored. The record is neither full-prompt provenance nor semantic review.
    """

    def __init__(self, client, *, max_events=MAX_MODEL_STAGE_EVENTS):
        if type(max_events) is not int or not 1 <= max_events <= 512:
            raise ValueError("invalid_model_trace_event_limit")
        self._client = client
        self._max_events = max_events
        self._total = 0
        self._events = []

    def __getattr__(self, attr):
        return getattr(self._client, attr)

    def generate(self, model, messages, schema, **options):
        self._total += 1
        stage = _model_stage(schema)
        event = dict(
            index=self._total, stage=stage, exception_class=None,
            output_claim_count=None, review_supported_count=None,
            review_complete_self_report=None,
            review_semantic_truth_proven=False,
        )
        began = perf_counter()
        try:
            response = self._client.generate(model, messages, schema, **options)
            if isinstance(response, dict):
                if stage == "claim_writer":
                    event["output_claim_count"] = _reported_count(response.get("claims"))
                elif stage == "claim_reviewer":
                    event["review_supported_count"] = _reported_count(response.get("supported"))
                    complete = response.get("complete")
                    event["review_complete_self_report"] = complete if type(complete) is bool else None
                elif stage == "evidence_selector":
                    event["selected_evidence_count"] = _reported_count(response.get("evidence_ids"))
            return response
        except Exception as exc:
            exception_class = type(exc).__name__
            event["exception_class"] = (exception_class if
                re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]{0,49}", exception_class) else "unknown")
            raise
        finally:
            event["elapsed_ms"] = min(round((perf_counter() - began) * 1000), 3600000)
            if len(self._events) < self._max_events:
                self._events.append(event)

    def snapshot(self):
        return dict(
            schema_version=1, observed_model_calls=self._total,
            recorded_model_calls=len(self._events),
            truncated=self._total > len(self._events),
            raw_model_output_recorded=False,
            raw_user_question_recorded=False,
            raw_source_text_recorded=False,
            complete_prompt_recorded=False,
            semantic_entailment_verified=False,
            completion_claims_are_untrusted=True,
            events=[dict(event) for event in self._events],
        )


def _sha_or_none(value):
    if isinstance(value, str) and SHA256.fullmatch(value):
        return value.lower()
    return None


def _fingerprint_or_none(value):
    if isinstance(value, str) and value:
        try:
            return sha256(value.encode("utf-8")).hexdigest()
        except UnicodeEncodeError:
            # Metadata from malformed external parsers must not make an
            # optional diagnostics path crash a successfully answered query.
            return None
    return None


def source_quote_trace(rows, *, part_index: int) -> dict:
    if type(part_index) is not int or part_index < 0:
        raise ValueError("invalid_trace_part_index")
    if not isinstance(rows,(list,tuple)):
        raise ValueError("invalid_trace_sources")
    entries=[]
    for number,row in enumerate(rows[:MAX_TRACE_ROWS],start=1):
        if not isinstance(row,dict):
            raise ValueError("non_mapping_quote_evidence")
        raw=row.get("text")
        if not isinstance(raw,str):
            raise ValueError("source_quote_text_unavailable")
        try:
            quote_digest=sha256(raw.encode("utf-8")).hexdigest()
        except UnicodeEncodeError:
            quote_digest=None
        original=row.get("content_hash")
        doc_id=row.get("doc_id")
        chunk_id=row.get("chunk_id")
        location=row.get("location")
        original_sha=_sha_or_none(original)
        doc_sha=_sha_or_none(doc_id)
        chunk_sha=_sha_or_none(chunk_id)
        safe_location=(location if isinstance(location,str) and
                       SAFE_LOCATION.fullmatch(location) else None)
        # Requiring SHA-shaped document/chunk identifiers and source revision
        # avoids serializing arbitrary user-controlled metadata (emails, names,
        # addresses) as raw keys. No source SHA is *authenticated* by this test.
        owned=all((original_sha,doc_sha,chunk_sha,safe_location))
        stage=row.get("_trace_stage","initial_selected")
        if not isinstance(stage,str) or stage not in STAGES:
            stage="unclassified"
        source_id=row.get("_trace_source_id",row.get("id"))
        card_id=row.get("_trace_card_id")
        entries.append(dict(
            index=number,
            phase=stage,
            source_id=source_id if type(source_id) is int and source_id > 0 else None,
            card_id=card_id if type(card_id) is int and card_id > 0 else None,
            source_doc_id=doc_sha,
            source_doc_id_sha256=_fingerprint_or_none(doc_id),
            source_revision_sha256=original_sha,
            chunk_id=chunk_sha,
            chunk_id_sha256=_fingerprint_or_none(chunk_id),
            location=safe_location,
            location_sha256=_fingerprint_or_none(location),
            quote_sha256=quote_digest,
            quote_chars=len(raw),
            quote_valid_utf8=quote_digest is not None,
            provenance_fields_present=bool(owned),
            source_bytes_authenticated_by_trace=False,
        ))
    return dict(
        part_index=part_index,
        observed_cards=len(rows),
        recorded_cards=len(entries),
        truncated=len(rows)>MAX_TRACE_ROWS,
        source_quotes_hashed_exact_utf8=all(
            item["quote_valid_utf8"] for item in entries) and len(entries)==len(rows),
        raw_quote_text_recorded=False,
        raw_unvalidated_identifiers_recorded=False,
        stage_records_are_not_complete_prompt_history=True,
        model_chain_of_thought_recorded=False,
        source_semantic_entailment_certified=False,
        entries=entries,
    )
