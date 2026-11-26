"""In-memory stage traces with an explicitly redacted export."""
from dataclasses import dataclass, field
from pathlib import Path


class RecordingSearch:
    """Delegate every actual retrieval once and retain only redacted stage details."""
    def __init__(self, engine):
        self.engine, self.calls = engine, []

    def __getattr__(self, name):
        return getattr(self.engine, name)

    def search(self, query, **kwargs):
        trace = self.engine.trace_search(query, **kwargs)
        self.calls.append(dict(document_ids=kwargs.get("document_ids"), trace=trace.redacted()))
        return trace.results


@dataclass
class SearchTrace:
    stages: dict[str, list[dict]] = field(default_factory=dict)
    timings_ms: dict[str, float] = field(default_factory=dict)

    @property
    def results(self):
        return self.stages.get("final", [])

    def redacted(self):
        stages = {}
        for name, rows in self.stages.items():
            stages[name] = []
            for rank, row in enumerate(rows, 1):
                item = dict(rank=rank, doc_id=row["doc_id"], chunk_id=row["chunk_id"])
                if "score" in row:
                    item["retrieval_score"] = float(row["score"])
                if "reranker_score" in row:
                    item["raw_reranker_logit"] = float(row["reranker_score"])
                stages[name].append(item)
        return dict(stages=stages, timings_ms=self.timings_ms,
                    counts={name: len(rows) for name, rows in self.stages.items()},
                    contains_query=False, contains_source_text=False, contains_filenames=False,
                    score_note="Reranker logits are not calibrated probabilities.")


def application_trace(engine, question, *, document_ids=None):
    """Follow the same title routing/context selection as the app, without calling an LLM."""
    from document_navigation import discover_documents, retrieve_for_answer, adjacent_context
    from answering import prepare_sources, evidence_catalog
    guard = getattr(engine, "_require_ready", None)
    if callable(guard):
        guard()
    calls = []

    class TracedView:
        chunks = engine.chunks

        def list_documents(self):
            reader = getattr(engine, "list_documents", None)
            if callable(reader):
                return reader()
            records = {}
            for chunk in self.chunks:
                records[chunk["doc_id"]] = dict(doc_id=chunk["doc_id"], source=chunk["source"],
                                                filename=Path(chunk["source"]).name)
            return list(records.values())

        def search(self, query, **kwargs):
            trace = engine.trace_search(query, **kwargs)
            calls.append(dict(document_ids=kwargs.get("document_ids"), trace=trace.redacted()))
            return trace.results

    view = TracedView()
    navigation = discover_documents(view, question, document_ids=document_ids)
    if navigation is not None:
        return dict(mode="document_discovery", llm_called=False, calls=[],
                    selected_doc_ids=[s["doc_id"] for s in navigation["sources"]], context_chars=0)
    selected = retrieve_for_answer(view, question, document_ids=document_ids)
    context = prepare_sources(adjacent_context(selected, engine.chunks))
    return dict(mode="answer_context", llm_called=False, calls=calls,
                selected_chunk_ids=[r["chunk_id"] for r in selected],
                context_chunk_ids=[r["chunk_id"] for r in context],
                context_chars=sum(len(r["text"]) for r in context),
                evidence_cards=len(evidence_catalog(context, question)))
