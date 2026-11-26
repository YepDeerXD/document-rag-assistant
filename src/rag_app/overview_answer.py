"""Bounded overview built from separate source-backed sections."""
import re
from collections import defaultdict

from answering import AnswerError
from document_navigation import terms
from document_sections import catalog
from ollama_client import OllamaError
from pdf_answer import synthesize
from pdf_context import page_key
from structured_answer import MESSAGES, context_for, merge_parts, question_event_dates


OVERVIEW = re.compile(r"^(?:(?:расскажи(?:те)?|напиши(?:те)?|объясни(?:те)?)\s+"
                      r"(?:мне\s+)?(?:вс[её]\b|подробно\b)|"
                      r"(?:(?:сделай|дай|подготовь|составь)(?:те)?\s+)?(?:подробн\w+\s+)?обзор\b)", re.I)
GROUP_CHUNKS = 6


def overview_topic(question):
    topic = OVERVIEW.sub("", question, count=1).strip(" ,.!?")
    return re.sub(r"^что\s+(?:есть|найдено|известно)\s+", "", topic, flags=re.I).strip(" ,.!?")


def overview_groups(store, question, hits, document_ids):
    keys = {hit["chunk_id"] for hit in hits}
    doc_ids = set(document_ids) if document_ids is not None else {row["doc_id"] for row in hits}
    topic = terms(overview_topic(question)) - terms("этот документ файл материал")
    focused_docs = {row["doc_id"] for row in hits if topic & terms(row["text"])}
    groups, covered = [], set()
    for section in catalog(store, question, hits, document_ids):
        if (section.doc_id not in doc_ids or section.origin == "tentative"
                or (section.origin == "label" and any(page_key(row) for row in section.rows))):
            continue
        title_match = bool(topic & terms(section.title))
        rows = list({(row["location"], row["text"]): row for row in section.rows}.values())
        matches = sum(row["chunk_id"] in keys for row in rows)
        if not rows or not (title_match or (matches and any(topic & terms(row["text"]) for row in rows))
                            or (document_ids is not None and not topic)):
            continue
        for start in range(0, len(rows), GROUP_CHUNKS):
            batch = rows[start:start + GROUP_CHUNKS]
            if not title_match and topic and not any(row["chunk_id"] in keys for row in batch):
                continue
            label = f"{section.title} · {section.source}"
            if len(rows) > GROUP_CHUNKS:
                label += f" · часть {start // GROUP_CHUNKS + 1}"
            groups.append((2 * title_match + sum(row["chunk_id"] in keys for row in batch), label, batch))
            covered.update(row["chunk_id"] for row in batch)
    pages = defaultdict(list)
    candidates = (row for row in getattr(store, "chunks", []) if row["doc_id"] in doc_ids) if (
        document_ids is not None and not topic) else hits
    for row in candidates:
        if row["chunk_id"] in covered:
            continue
        if focused_docs and row["doc_id"] not in focused_docs:
            continue
        page = page_key(row)
        group = (row["doc_id"], int(page[2][5:]) if page else 0)
        pages[group].append(row)
    for (_, page), rows in pages.items():
        label = rows[0]["source"] + (f" · стр. {page}" if page else "")
        for start in range(0, len(rows), GROUP_CHUNKS):
            title = label if len(rows) <= GROUP_CHUNKS else f"{label} · часть {start // GROUP_CHUNKS + 1}"
            batch = rows[start:start + GROUP_CHUNKS]
            groups.append((1 + any(topic & terms(row["text"]) for row in batch), title, batch))
    groups.sort(key=lambda group: -group[0])
    return groups


def answer_overview(store, client, model, question, document_ids, progress=None):
    query = overview_topic(question) or question
    hits = store.search(query, top_k=20, candidate_k=60, document_ids=document_ids)
    groups = overview_groups(store, question, hits, document_ids)
    calls, context, parts = 0, [], []
    for index, (_, title, rows) in enumerate(groups, 1):
        if progress is not None:
            progress(f"Составляю обзор · проверяю группу {index} из {len(groups)}…")
        sources, cards = context_for(query, rows, event_dates=question_event_dates(question),
                                     reranker=getattr(store, "reranker", None),
                                     chunks=getattr(store, "chunks", None))
        context.extend(sources)
        try:
            part = synthesize(client, model, f"{question}\nОбзор этой части: {title}", sources, cards,
                              detailed=True)
            calls += part.pop("synthesis_calls", 1)
            heading = part.pop("heading", None)
            if heading and " · стр. " in title:
                title = f"{heading} · {title}"
        except (AnswerError, OllamaError):
            calls += 1
            part = dict(status="insufficient", sources=[], claims=[], text=MESSAGES["insufficient"])
        parts.append((title, part))
    if not parts:
        return dict(status="insufficient", text="Подходящие разделы для обзора не найдены.",
                    sources=[], claims=[]), context, calls
    result = merge_parts(parts, answer_mode="automatic", overview=True)
    complete = sum(part["status"] == "answered" for _, part in parts)
    partial = sum(part["status"] == "partial" for _, part in parts)
    scope = "выбранном документе" if document_ids is not None else "библиотеке"
    result["overview_summary"] = (f"Обзор по найденным материалам в {scope}. "
                                  f"Проверено {len(parts)} из {len(groups)} отобранных групп. "
                                  f"Полностью подтверждено: {complete}, частично: {partial}, "
                                  f"без подтверждения: {len(parts) - complete - partial}.")
    result["text"] = result["overview_summary"] + "\n\n" + result["text"]
    return result, context, calls
