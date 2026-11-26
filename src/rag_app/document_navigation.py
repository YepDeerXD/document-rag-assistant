"""Application-level document discovery and adjacent context, without reindexing."""
from collections import defaultdict
from functools import lru_cache
import re


STOP = {"найти", "найди", "найдите", "показать", "покажи", "покажите", "искать", "ищу",
        "мне", "я", "нужно", "нужный", "нужен", "информация", "информацию", "документ", "файл",
        "список", "о", "об", "про", "по", "на", "в", "с", "и", "из", "весь", "все", "пожалуйста"}
STOP.update({"что", "кто", "как", "какой", "где", "когда", "рассказать", "расскажи", "есть",
             "известно", "это", "этот", "мой", "твой", "можно", "ли", "бы", "же", "чем"})


@lru_cache(maxsize=1)
def _morph():
    import pymorphy3
    return pymorphy3.MorphAnalyzer()


@lru_cache(maxsize=8192)
def _lemma(word):
    return _morph().parse(word)[0].normal_form


def terms(text):
    result = set()
    for word in re.findall(r"[^\W\d_]+", text.casefold()):
        word = _lemma(word)
        if word in STOP or len(word) < 3:
            continue
        if "кино" in word or word.startswith("фильм"):
            word = "фильм"
        elif word.startswith("стрим") or word.startswith("трансляц"):
            word = "стрим"
        result.add(word)
    return result


def exclusion_terms(words):
    """A conservative veto also considers inflected forms with ambiguous lemmas."""
    result = set()
    for word in words:
        result.update(terms(word))
        result.update(parse.normal_form for parse in _morph().parse(word.casefold())
                      if len(parse.normal_form) >= 3)
    return result


def is_discovery(question):
    question = question.strip()
    # "Что по стримам?" is often a shorthand request to find a file.
    # But "Что по примечанию ... делать, если ...?" asks for a factual
    # explanation: title overlap must never hijack it into file discovery.
    # Prefer answering uncertain long/conditional prompts. Explicit file
    # commands below retain their original unrestricted title matching.
    topical = re.match(r"^что\s+(?:по|насч[её]т)\b", question, re.IGNORECASE)
    if topical:
        rest = question[topical.end():].strip()
        words = re.findall(r"[^\W\d_]+", rest)
        substantive = re.search(
            r"\b(?:если|когда|как|какой|какая|какие|сколько|почему|зачем|"
            r"можно|нужно|надо|делать|следует|должен|должна|должны)\b",
            rest, re.IGNORECASE)
        return 0 < len(words) <= 4 and not substantive
    return bool(re.match(r"^(?:найди(?:те)?|найти|покажи(?:те)?|ищу|мне\s+(?:нуж\w*|надо))\b",
                         question, flags=re.IGNORECASE))


def discover_documents(store, question, document_ids=None):
    """Return reliable title matches; semantic/content search remains the fallback."""
    if not is_discovery(question):
        return None
    chunks = getattr(store, "chunks", None)
    if not isinstance(chunks, list) or not chunks:
        return None
    guard = getattr(store, "_require_ready", None)
    if callable(guard):
        guard()
    by_doc = defaultdict(list)
    for chunk in chunks:
        if document_ids is not None and chunk["doc_id"] not in document_ids:
            continue
        by_doc[chunk["doc_id"]].append(chunk)
    metadata_reader = getattr(store, "list_documents", None)
    metadata = metadata_reader() if callable(metadata_reader) else []
    filenames = {d["doc_id"]: d["filename"] for d in metadata} if isinstance(metadata, list) else {}
    query = terms(question)
    hits = []
    for doc_id, parts in by_doc.items():
        name = parts[0]["source"]
        overlap = query & terms(name + " " + filenames.get(doc_id, ""))
        if overlap or not query:
            hits.append((len(overlap), name, doc_id, parts))
    if not hits:
        return None
    hits.sort(key=lambda item: (-item[0], item[1].casefold()))
    sources, lines = [], []
    for _, name, doc_id, parts in hits[:10]:
        first = parts[0]
        number = len(sources) + 1
        source = dict(id=number, doc_id=doc_id, chunk_id=first["chunk_id"], source=name,
                      location=first.get("location", "text"), text=first["text"][:1500])
        # Discovery is also a persisted source citation in chat history. Keep
        # its exact original version hash so opening a later changed PDF/DOCX
        # cannot silently replace the version that appeared in this result.
        if "content_hash" in first:
            source["content_hash"] = first["content_hash"]
        sources.append(source)
        lines.append(f"{name} — фрагментов: {len(parts)} [{number}]")
    return dict(status="documents", text="Найдены документы по названию:\n\n" + "\n".join(lines)
                + "\n\nНажмите на источник и выберите «Открыть весь документ», чтобы прочитать полный текст. "
                "Это поиск файлов; содержимое списка не пересказывается моделью.", sources=sources, claims=[])


def topic_documents(store, question):
    """Strong title coverage is a routing hint, never a calibrated confidence."""
    query = terms(question)
    if not query:
        return []
    reader = getattr(store, "list_documents", None)
    metadata = reader() if callable(reader) else []
    if not isinstance(metadata, list):
        return []
    hits = []
    for doc in metadata:
        title = terms(doc["source"] + " " + doc["filename"])
        overlap = len(query & title)
        if overlap and overlap / len(query) >= 0.5:
            hits.append((overlap, doc["doc_id"]))
    hits.sort(key=lambda hit: -hit[0])
    return [doc_id for _, doc_id in hits[:3]]


def retrieve_for_answer(store, question, document_ids=None):
    if document_ids is not None:
        return store.search(question, top_k=8, candidate_k=40, document_ids=document_ids)
    if not isinstance(getattr(store, "chunks", None), list):
        return store.search(question, top_k=8)
    preferred = topic_documents(store, question)
    if not preferred:
        return store.search(question, top_k=8, candidate_k=40)
    focused = store.search(question, top_k=6, candidate_k=40, document_ids=preferred)
    general = store.search(question, top_k=8, candidate_k=40)
    seen = {item["chunk_id"] for item in focused}
    return focused + [item for item in general if item["chunk_id"] not in seen][:2]


def adjacent_context(results, chunks):
    if not isinstance(chunks, list):
        return results
    by_doc, positions = defaultdict(list), {}
    for chunk in chunks:
        positions[chunk["chunk_id"]] = len(by_doc[chunk["doc_id"]])
        by_doc[chunk["doc_id"]].append(chunk)
    expanded = []
    for result in results:
        if re.fullmatch(r"page:\d+", result.get("location", "")):
            expanded.append(result)  # PDF expansion uses verified spans on the same page.
            continue
        if result.get("segments"):
            expanded.append(result)  # Already carries section/table context; do not mix sibling sections.
            continue
        if result["chunk_id"] not in positions:
            expanded.append(result)
            continue
        parts = by_doc[result["doc_id"]]
        index = positions[result["chunk_id"]]
        # Long token windows already contain context; short DOCX rows benefit most.
        if len(result["text"]) >= 1000:
            expanded.append(result)
            continue
        previous = parts[index - 1] if index else None
        following = parts[index + 1] if index + 1 < len(parts) else None
        texts, included = [], []
        if previous:
            texts.append(previous["text"][-250:])
            included.append(previous)
        texts.append(result["text"])
        included.append(result)
        if following:
            texts.append(following["text"][:250])
            included.append(following)
        item = dict(result, text="\n".join(texts),
                    chunk_ids=[p["chunk_id"] for p in included])
        locations = [p.get("location", "text") for p in included]
        item["location"] = locations[0] if len(set(locations)) == 1 else f"{locations[0]} … {locations[-1]}"
        expanded.append(item)
    return expanded
