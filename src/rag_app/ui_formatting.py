"""Presentation helpers; internal identifiers stay in source snapshots."""
from hashlib import sha256
import re


def original_word_preview_link(result):
    """Validated original-DOCX navigation, never a fabricated retrieval card.

    The immutable answer snapshot already contains verbatim numbered paragraphs
    with exact Word block locations. Do not treat their locations as clickable
    retrieved citation IDs. Return None on any inconsistent/untrusted metadata.
    """
    if (not isinstance(result, dict)
            or result.get("shadow_source_review_only") is not True
            or result.get("status") != "partial"
            or result.get("claims") != []
            or result.get("sources") != []):
        return None
    doc_id = result.get("shadow_original_docx_doc_id")
    filename = result.get("shadow_original_docx_filename")
    digest = result.get("shadow_original_docx_sha256")
    items = result.get("shadow_original_Word_verbatim_items")
    if (not isinstance(doc_id, str) or not 1 <= len(doc_id) <= 256
            or not isinstance(filename, str) or not filename.lower().endswith(".docx")
            or not 1 <= len(filename) <= 256
            or not isinstance(digest, str) or re.fullmatch(r"[a-f0-9]{64}", digest) is None
            or not isinstance(items, list) or not 2 <= len(items) <= 40):
        return None
    locations = set()
    lines = []
    for item in items:
        if not isinstance(item, dict):
            return None
        location = item.get("original_location")
        text = item.get("original_text")
        source_digest = item.get("original_document_sha256")
        text_digest = item.get("original_text_sha256")
        if (not isinstance(location, str)
                or re.fullmatch(r"block:[1-9]\d+/paragraph", location) is None
                or location in locations or not isinstance(text, str)
                or not 8 <= len(text) <= 20000 or source_digest != digest
                or not isinstance(text_digest, str)
                or sha256(text.encode("utf8")).hexdigest() != text_digest):
            return None
        locations.add(location)
        lines.append(f"{location} — {text}")
    return {
        "doc_id": doc_id,
        "filename": filename,
        "content_hash": digest,
        "snapshot_text": (
            "Дословные пункты исходного DOCX на момент ответа. "
            "Проверяйте актуальность редакции и применимость.\n\n"
            + "\n\n".join(lines)),
    }


def location_label(location: str) -> str:
    line = re.fullmatch(r"line:(\d+)", location)
    if line:
        return "Строка " + line[1]
    pages = re.findall(r"page:(\d+)", location)
    if pages:
        return "Страница " + pages[0] if len(set(pages)) == 1 else f"Страницы {pages[0]}–{pages[-1]}"
    rows = re.findall(r"/row:(\d+)", location)
    if rows:
        return "Строка таблицы " + rows[0] if len(set(rows)) == 1 else f"Строки таблицы {rows[0]}–{rows[-1]}"
    blocks = re.findall(r"(?:block:|text:paragraph:)(\d+)", location)
    if blocks:
        return "Абзац " + blocks[0] if len(set(blocks)) == 1 else f"Абзацы {blocks[0]}–{blocks[-1]}"
    return "Фрагмент текста"


def short_title(text: str, limit: int = 62) -> str:
    return text if len(text) <= limit else text[:limit - 1] + "…"


def cited_page_number(location):
    match = re.fullmatch(r"page:([1-9]\d*)", location)
    return int(match[1]) if match else None


def quote_highlights(text, quotes):
    """Return exact displayed snippets even if the page wraps at different spaces."""
    matches = []
    for quote in quotes:
        tokens = quote.split()
        if tokens:
            match = re.search(r"\s+".join(map(re.escape, tokens)), text, re.IGNORECASE)
            if match:
                matches.append(match[0])
    return matches


_NUMERIC_LITERAL = re.compile(r"(?<![\w])\d+(?:[.,]\d+)*(?![\w])")


def missing_cited_numbers(result):
    """Find claim numbers not literally present in THAT claim's cited quotes.

    This is a conservative presentation diagnostic, not proof that a numeric
    statement is false. A source filename, a question, and another claim's
    unrelated citation cannot stand in for a claim's own source evidence.
    """
    missing, seen = [], set()
    for claim in result.get("claims", []) or []:
        if not isinstance(claim, dict):
            continue
        source_text = claim.get("quote") or ""
        for item in claim.get("supporting_evidence", []) or []:
            if isinstance(item, dict):
                source_text += "\n" + str(item.get("quote") or "")
        cited = set(_NUMERIC_LITERAL.findall(source_text))
        for token in _NUMERIC_LITERAL.findall(str(claim.get("text") or "")):
            if token not in cited and token not in seen:
                seen.add(token)
                missing.append(token)
    return missing


_EXCEPTION_SOURCE = re.compile(
    r"\b(?:за\s+исклю\s*чени[а-яё]*|кроме\s+|"
    r"не\s+распространя[а-яё]*\s+на|не\s+применя[а-яё]*\s+к)\b", re.I)
_EXCEPTION_ANSWER = re.compile(
    r"\b(?:исклю\s*чени[а-яё]*|кроме|не\s+распространя[а-яё]*|"
    r"не\s+применя[а-яё]*|не\s+требуется|не\s+нужно)\b", re.I)
_START_SOURCE = re.compile(r"\b(?:со?\s+дня|с\s+момента|после\s+получения|"
                           r"после\s+регистрации)\b", re.I)
_START_ANSWER = re.compile(r"\b(?:со?\s+дня|с\s+момента|после\s+получения|"
                           r"после\s+регистрации|отсч[её]т\s+начина[а-яё]*)\b", re.I)

_QUALIFIER_WORDS = re.compile(r"[A-Za-zА-Яа-яЁё]{6,}")
_QUALIFIER_NEGATED = re.compile(
    r"\b(?:никаких\s+исключени\w*|исключени\w*\s+(?:не\s+существ\w*|не\s+допуска\w*)|"
    r"не\s+(?:со?\s+дня|с\s+момента|после\s+получения|после\s+регистрации))\b", re.I)


def _qualifier_sibling_same_rule(quote, wording, category):
    """Conservative UI hint, not an actor/exception entailment validator.

    A repeated full paragraph may discuss unrelated subjects and procedures.
    Merely mentioning 'except' or 'from the day' in another claim is NOT proof
    that the sibling describes this source qualifier. Keep a warning on doubt.
    """
    source_rx = _EXCEPTION_SOURCE if category == "exception" else _START_SOURCE
    answer_rx = _EXCEPTION_ANSWER if category == "exception" else _START_ANSWER
    marker = source_rx.search(quote)
    if not marker or not answer_rx.search(wording) or _QUALIFIER_NEGATED.search(wording):
        return False
    # Only the SAME source sentence/cell owning the qualifier can supply a
    # lexical candidate. Later, separate sentences and other table cells
    # are not evidence for this particular exception or start trigger.
    tail = quote[marker.start():].split("|", 1)[0]
    tail = re.split(r"\.\s+(?=[A-ZА-ЯЁ])", tail, maxsplit=1)[0]
    source_stems = {m.group().casefold()[:7] for m in _QUALIFIER_WORDS.finditer(tail)}
    answer_stems = {m.group().casefold()[:7] for m in _QUALIFIER_WORDS.finditer(wording)}
    shared = source_stems & answer_stems
    # Require two independent distinctive lexical anchors from the actual
    # qualifier, not just an operator word such as 'исключение'.
    generic = {"исключ", "регист", "начина", "считает", "которы", "обращен"}
    shared -= generic
    return len(shared) >= 2


def missing_quoted_qualifiers(result):
    """Lexical caution about source qualifiers omitted from the cited claim.

    A missing phrase does NOT prove the answer is false; a paraphrased phrase
    does NOT prove the scope/actor, date or exception is semantically correct.
    Keep source quotes and stored answers byte-for-byte unchanged.
    """
    issues = []
    claims = [c for c in (result.get("claims", []) or []) if isinstance(c, dict)]
    source_rows = [r for r in (result.get("sources", []) or []) if isinstance(r, dict)]
    for claim in claims:
        if not isinstance(claim, dict):
            continue
        cited = str(claim.get("quote") or "")
        for item in claim.get("supporting_evidence", []) or []:
            if isinstance(item, dict):
                cited += "\n" + str(item.get("quote") or "")
        wording = str(claim.get("text") or "")
        # A full paragraph can contain multiple unrelated clauses. A sibling
        # is eligible only with the SAME source record and primary quote, AND
        # with distinctive anchors from the specific source qualifier clause.
        # This remains a UI caution heuristic, never semantic certification.
        owner = claim.get("source_id")
        primary = " ".join(str(claim.get("quote") or "").split()).casefold()
        source_matches = ([r for r in source_rows
                           if type(r.get("id")) is int and r.get("id") == owner]
                          if type(owner) is int else [])
        trustworthy_record = bool(
            len(source_matches) == 1 and primary
            and re.fullmatch(r"[0-9a-f]{64}",str(source_matches[0].get("content_hash") or ""))
            and str(source_matches[0].get("source") or "").strip()
            and re.fullmatch(r"page:[1-9]\d*|line:[1-9]\d*|text(?::\S+)?",
                             str(source_matches[0].get("location") or ""))
            and " ".join(str(source_matches[0].get("text") or "").split()).casefold() == primary)
        siblings = ([str(other.get("text") or "") for other in claims
                     if other is not claim and trustworthy_record
                     and other.get("source_id") == owner and primary
                     and " ".join(str(other.get("quote") or "").split()).casefold() == primary]
                    if primary else [])
        has_exception = (_EXCEPTION_ANSWER.search(wording) is not None
                         or any(_qualifier_sibling_same_rule(cited, x, "exception") for x in siblings))
        has_start = (_START_ANSWER.search(wording) is not None
                     or any(_qualifier_sibling_same_rule(cited, x, "start") for x in siblings))
        if _EXCEPTION_SOURCE.search(cited) and not has_exception:
            if "исключение" not in issues:
                issues.append("исключение")
        if _START_SOURCE.search(cited) and not has_start:
            if "начало отсчёта" not in issues:
                issues.append("начало отсчёта")
    return issues


def extractive_mode_hint(result):
    """Offer a source-only next step, never claim automatic retrieval failed globally."""
    if (result.get("answer_mode") == "automatic"
            and result.get("status") == "insufficient"):
        return ("Автоматический ответ не подтверждён. Чтобы посмотреть найденный "
                "текст источников, выберите в поле «Режим» вариант "
                "«Строгий режим · точные выдержки» и задайте вопрос ещё раз. "
                "Выдержки не являются проверенным готовым ответом и могут "
                "не содержать всех условий и исключений.")
    return ""


def present_answer(result):
    """Add presentation labels without changing the saved answer or citation IDs."""
    statuses = result.get("part_statuses") or result.get("diagnostics", {}).get("part_statuses", [])
    text = result["text"]
    blind_spots = []
    for record in result.get("index_warnings", []):
        if (not isinstance(record, dict) or not record.get("unindexed_pages")
                or not record.get("source")):
            continue
        numbers = ", ".join(map(str, record["unindexed_pages"]))
        blind_spots.append(
            f"{record['source']}: PDF проиндексирован не полностью "
            f"({record.get('indexed_pages', '?')} из {record.get('total_pages', '?')} стр.). "
            f"Не индексированы страницы оригинала: {numbers}; поиск по ним недоступен."
        )
    warning = ("ВНИМАНИЕ: поиск по библиотеке может быть неполным. " +
               " ".join(blind_spots)) if blind_spots else ""
    missing_numbers = missing_cited_numbers(result)
    number_warning = ""
    if missing_numbers:
        shown = ", ".join(missing_numbers[:6]) + ("…" if len(missing_numbers) > 6 else "")
        number_warning = ("Числа " + shown + " есть в ответе, но не обнаружены в цитатах "
                          "соответствующих утверждений. Проверьте источники.")
    qualifiers = missing_quoted_qualifiers(result)
    qualifier_warning = ("В цитатах есть условия (" + ", ".join(qualifiers) +
                         "), которые не отражены явно в соответствующих утверждениях. "
                         "Проверьте полный контекст источников.") if qualifiers else ""
    warnings = "\n".join(part for part in (warning, number_warning, qualifier_warning) if part)
    # Literal quote checks verify that words occur in a cited source; they do
    # not establish whether the cited rule applies to the question's actor,
    # exception, version, or circumstances. Do not label them as a semantic
    # proof of the answer in the user-facing UI.
    caveat = "Цитаты найдены. Проверьте применимость условий к вопросу."
    if len(statuses) < 2:
        with_quotes = (result.get("status") in {"answered", "partial"}
                       or any(s in {"answered", "partial"} for s in statuses))
        if with_quotes and result.get("sources"):
            return caveat + ("\n" + warnings if warnings else ""), text
        return warnings, text
    parts = list(re.finditer(r"(?m)^(\d+)\. [^\n]+\?$", text))
    if [int(part[1]) for part in parts] == list(range(1, len(statuses) + 1)):
        labels = {"answered": "Цитаты найдены", "partial": "Часть цитат найдена", "conflict": "Есть расхождение"}
        for part, status in reversed(list(zip(parts, statuses))):
            text = text[:part.end()] + "  ·  " + labels.get(status, "Недостаточно цитат") + text[part.end():]
    summary = f"Частей с подобранными цитатами: {statuses.count('answered')} из {len(statuses)}"
    if any(s in {"answered", "partial"} for s in statuses):
        summary += ". Проверьте применимость условий к вопросу."
    return summary + ("\n" + warnings if warnings else ""), text
