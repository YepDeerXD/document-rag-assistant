"""Bounded question-by-question retrieval and source-bound evidence selection."""
from copy import deepcopy
from datetime import date
import json
import os
import re

from answering import AnswerError, SELECT_SYSTEM, rank_evidence, validate_answer, _normalize
from document_navigation import adjacent_context, discover_documents, retrieve_for_answer, terms
from evidence_safety import evidence_prefix
from ollama_client import OllamaError
from search_diagnostics import RecordingSearch
from pdf_context import (adjacent_pages, same_page_siblings, page_key, page_passages, page_regions,
                         shortlist_pdf, complete_lettered_rule_passages,
                         complete_bulleted_rule_passages,
                         complete_decimal_rule_passages,
                         complete_cross_page_decimal_rule_passages,
                         complete_wrapped_numbered_provisions)


MAX_PARTS = 3
CARD_CHARS = 640
CARD_LIMIT = 12
RETRIEVAL_LIMIT = 8
QUESTIONS = (r"кто|что|где|когда|сколько|как(?:ой|ая|ое|ие)?|почему|зачем|каков(?:а|о|ы)?|"
             r"кому|кем|на\s+ком|у\s+кого|к\s+кому|за\s+сколько|в\s+каки\w+|"
             r"(?:да[её]т|нужно|допустимо|можно|сохраняется)\s+ли")
FOLLOW_UP = r"в\s+ч[её]м|чем|для\s+чего"
BOUNDARY = re.compile(
    rf"\?\s+|;\s*(?=(?:{QUESTIONS}|{FOLLOW_UP})\b)|"
    rf"\s+и\s+(?=(?:{QUESTIONS}|{FOLLOW_UP})\b)|,\s*(?=(?:{FOLLOW_UP})\b)", re.IGNORECASE)
PAST_EVENT = re.compile(
    r"\b(?:выдали|получили|подписали|отправили|оплатили|доставили|закрыли|утвердили|зарегистрировали|"
    r"выдан[аоы]?|получен[аоы]?|подписан[аоы]?|отправлен[аоы]?|оплачен[аоы]?|"
    r"доставлен[аоы]?|закрыт[аоы]?|утвержд[её]н[аоы]?|зарегистрирован[аоы]?)\b", re.IGNORECASE)
DATE = re.compile(r"(?<!\d)(?:(\d{1,2})[./](\d{1,2})[./](\d{4})|(\d{4})-(\d{2})-(\d{2}))(?!\d)")
VERSION = re.compile(r"\b(?:редакци\w*|верси\w*)\s+(\d{4})\b", re.IGNORECASE)
TITLE_VERSION = re.compile(r"\b(?:редакци\w*|верси\w*|архив\w*)\s+(\d{4})\b", re.IGNORECASE)
ARCHIVED = re.compile(r"\b(?:архив\w*|отмен[её]н\w*|утратил\w* силу)\b", re.IGNORECASE)
SOURCE_SCOPE = re.compile(r"\b(?:согласно|в соответствии с)\s+([^?;]+)", re.IGNORECASE)
QUANTITY = re.compile(r"\b\d+(?:[.,]\d+)?(?=\s+(?:рабоч\w*\s+|календарн\w*\s+)?"
                      r"(?:минут\w*|час\w*|д(?:ень|н\w*)|сут\w*|руб\w*|процент\w*|штук\w*)\b)", re.IGNORECASE)

SYSTEM = SELECT_SYSTEM + """
Для таблицы сопоставь роль и нужный столбец. Для события сверяй объект и дату записи.
Если несколько действующих документов задают разные значения при одинаковых условиях,
выбери обе выдержки. Учитывай явно запрошенный источник или редакцию."""

SCHEMA = dict(type="object", additionalProperties=False, required=["status", "evidence_ids"],
              properties=dict(status=dict(type="string", enum=["answered", "insufficient"]),
                              evidence_ids=dict(type="array", maxItems=4, uniqueItems=True,
                                                items=dict(type="integer"))))

MESSAGES = {
    "partial": "По части вопроса найдены подтверждающие выдержки.",
    "conflict": "В источниках найдены разные значения для одного правила. Сверьте условия и редакции документов.",
    "insufficient": "В найденных фрагментах недостаточно данных для ответа.",
    "evidence": "Не удалось получить проверенный выбор выдержек. Повторите запрос или откройте источники.",
}


def split_question(question):
    parts = [part.strip(" ,;?") for part in BOUNDARY.split(question)]
    if 2 <= len(parts) <= MAX_PARTS and all(len(part.split()) >= 3 for part in parts):
        return parts
    return [question]


def dates(text):
    found = set()
    for day, month, year, iso_year, iso_month, iso_day in DATE.findall(text):
        try:
            found.add(date(int(year or iso_year), int(month or iso_month), int(day or iso_day)))
        except ValueError:
            continue
    return found


def passages(text):
    for line in text.splitlines():
        start, line = 0, line.strip()
        while start < len(line):
            end = min(start + CARD_CHARS, len(line))
            if end < len(line):
                boundary = line.rfind(" ", start + CARD_CHARS // 2, end)
                if boundary >= 0:
                    end = boundary
            yield line[start:end].strip()
            if end == len(line):
                break
            boundary = line.find(" ", end - 96, end)
            start = boundary + 1 if boundary >= 0 else end


def scoped_results(question, results):
    """Narrow only when an explicitly requested source is identifiable by title."""
    version = VERSION.search(question)
    source_scope = SOURCE_SCOPE.search(question)
    if version:
        matching = [row for row in results if (match := TITLE_VERSION.search(row["source"]))
                    and match[1] == version[1]]
    elif source_scope and (scope := terms(source_scope[1])):
        matching = [row for row in results if scope <= terms(row["source"])]
    else:
        matching = []
    return matching or results


def context_for(question, results, *, event_dates, reranker, chunks=None, pdf_embedding=None,
                expand_pdf=False, protected_source_chunk_ids=None):
    """Rank intact local passages across full retrieved chunks before applying the prompt budget."""
    query = terms(question)
    candidates, seen = [], set()
    wrapped_candidate_keys = set()
    # A PDF page can have several independent tokenizer chunks. A table header
    # from one chunk may license wrapped rows in another ONLY on the same
    # physical page, document, version and named source (shadow flag only).
    same_physical_table_pages = set()
    if os.environ.get('RAG_PDF_DUAL_ROW_SHADOW', '0') == '1':
        same_physical_table_pages = {
            (page_key(chunk), chunk.get('source')) for chunk in (chunks or ())
            if page_key(chunk) and re.search(r'(?im)^\s*Таблица\s+\d',
                                              chunk.get('text',''))
        }
    # Isolated opt-in experiment: let evidence ranking SEE additional
    # original-PDF candidate chunks. The ordinary application still consumes
    # precisely 8 retrieval results; this flag alone never creates answers,
    # rewrites citations or changes the globally bounded card budget.
    experimental_retrieval_limit = (16 if
        (os.environ.get('RAG_CONTEXT_EXTRA_CANDIDATES_SHADOW', '0') == '1'
         or os.environ.get('RAG_PDF_SAME_PAGE_SIBLINGS_SHADOW', '0') == '1')
        else RETRIEVAL_LIMIT)
    results = results[:experimental_retrieval_limit]
    if os.environ.get('RAG_PDF_SAME_PAGE_SIBLINGS_SHADOW', '0') == '1':
        results = same_page_siblings(results, chunks)
    if expand_pdf:
        results = adjacent_pages(results, chunks)
    regions = page_regions(results, chunks)
    for result in results:
        pdf = page_key(result) is not None
        if pdf:
            text, chunk_ids = regions.get(result["chunk_id"], (result["text"], [result["chunk_id"]]))
            intact = evidence_prefix(text)
            original_passages = list(page_passages(intact))
            if expand_pdf:
                lettered_passages = list(complete_lettered_rule_passages(intact))
                passages_to_rank = list(complete_bulleted_rule_passages(intact))
                # Experimental, opt-in and source-literal-only: a row label
                # and its measurement can be split across two PDF text lines.
                # Never auto-answer or move a value to another physical owner.
                if (os.environ.get('RAG_PDF_WRAPPED_ROW_SHADOW', '0') == '1'
                        or os.environ.get('RAG_PDF_DUAL_ROW_SHADOW', '0') == '1'):
                    from tools.rag_source_owned_wrapped_table_rows_shadow_20261121 import (
                        source_owned_wrapped_rows)
                    verified_sibling_table = (
                        os.environ.get('RAG_PDF_DUAL_ROW_SHADOW', '0') == '1'
                        and (page_key(result), result.get('source')) in same_physical_table_pages)
                    wrapped = source_owned_wrapped_rows(
                        intact, question, physical_table_verified=verified_sibling_table)
                    # Prefer exact literal source newlines over a later prose
                    # block with normalized spaces for the same physical row.
                    # Otherwise whitespace dedup hides the proven row marker.
                    passages_to_rank = [*wrapped, *passages_to_rank]
                    wrapped_candidate_keys.update((page_key(result), quote) for quote in wrapped)
                # Open-ended plural information requests may need the entire
                # page-local numbered child list; ordinary individual excerpts
                # remain available for precise single-item questions.
                if re.match(r"^\s*какие(?:\s+\w+){0,3}\s+"
                            r"(?:вопросы|сведения|условия|пункты|требования|действия)\b",
                            question, re.I):
                    passages_to_rank.extend(complete_decimal_rule_passages(intact))
                if re.search(
                        r"\b(?:считается|после\s+каких|с\s+какого\s+момента|"
                        r"при\s+каком\s+событии)\b", question, re.I):
                    passages_to_rank.extend(complete_wrapped_numbered_provisions(intact))
                verified_groups = set(lettered_passages).difference(original_passages)
            else:
                passages_to_rank, verified_groups = original_passages, set()
            source = dict(result, chunk_ids=chunk_ids, _verified_lettered_quotes=verified_groups)
        else:
            source, passages_to_rank = result, passages(evidence_prefix(result["text"]))
        windows = []
        for quote in passages_to_rank:
            key = (page_key(result) if pdf else result["doc_id"], " ".join(quote.split()).casefold())
            if key in seen or (event_dates and not event_dates <= dates(quote)):
                continue
            seen.add(key)
            overlap = len(query & terms(quote))
            windows.append((overlap, source, quote))
        # A hard top-three *per text chunk* silently discarded independent
        # facts even when a short TXT/DOCX source fitted comfortably inside
        # the global context budget. Preserve all physically owned passages
        # of a genuinely small chunk, then let the ordinary global reranker
        # and prompt budget decide. Keep the old bound for long documents:
        # this does not blindly join unrelated paragraphs or editions.
        # OFF by default. A genuinely short TXT/DOCX chunk can contain more
        # than 24 separately wrapped lines while staying under the strict
        # 2400-character per-chunk budget. Retain at most 48 such passages to
        # compete in the existing globally bounded reranker/prompt stage;
        # never merge lines, create quotes or widen long physical sources.
        # This does not confer section relevance or answer correctness.
        passage_widen_shadow = (
            not pdf
            and os.environ.get('RAG_PASSAGE_WIDEN_SHADOW', '0') == '1'
            and len(windows) <= 48
            and sum(len(item[2]) for item in windows) <= 2400)
        if pdf or (len(windows) <= 10 and sum(len(item[2]) for item in windows) <= 1200) or passage_widen_shadow:
            candidates.extend(windows)
        else:
            candidates.extend(sorted(windows, key=lambda item: -item[0])[:3])
    # Locate proven child-list continuation over two adjacent physical pages.
    # Never concatenate their quotations into one falsely owned citation.
    if expand_pdf and re.match(r"^\s*какие\b", question, re.I):
        by_page = {}
        for row in results:
            key = page_key(row)
            if key:
                page_text = regions.get(row["chunk_id"], (row["text"], []))[0]
                if key not in by_page or len(page_text) > len(by_page[key][1]):
                    by_page[key] = (row, page_text)
        cross_page = []
        for (doc_id, version, location), (left_row, left_text) in by_page.items():
            current = int(location.split(":")[1])
            following = by_page.get((doc_id, version, f"page:{current + 1}"))
            if not following:
                continue
            right_row, right_text = following
            for first, second in complete_cross_page_decimal_rule_passages(left_text, right_text):
                # A valid *structure* need not be the requested *topic*.
                # Match the governing heading, not incidental terms in the
                # long list: otherwise a nearby handbook/schedule list may
                # eclipse the user's independently requested provision.
                heading_terms = terms(first.splitlines()[0])
                common = query & heading_terms
                if len(common) < 2 or len(common) * 4 < len(query):
                    continue
                rank_text = first + "\n" + second
                for row, quote in ((left_row, first), (right_row, second)):
                    cross_page.append((len(query & terms(quote)),
                                       dict(row, _rank_text=rank_text), quote))
        if cross_page:
            # Verified provenance candidates supersede duplicate ordinary
            # snippets, not existing unrelated page evidence.
            upgraded = {(page_key(source), " ".join(quote.split()).casefold())
                        for _, source, quote in cross_page}
            candidates = [(score, source, quote) for score, source, quote in candidates
                          if (page_key(source), " ".join(quote.split()).casefold()) not in upgraded]
            candidates.extend(cross_page)
    sources, cards = [], []
    wrapped_source_ids = set()
    grouped=[]
    if os.environ.get('RAG_STRUCTURAL_PDF','0')=='1' and any(page_key(r) for r in results):
        from source_structure import structural_candidates
        grouped=structural_candidates(results,chunks or results,whole_document=True)
        if grouped:
            # Keep ordinary passages as fallback candidates; structured units
            # compete in the same reranker without changing the persisted index.
            for unit in grouped:
                result=unit['source'];number=len(sources)+1
                source={key:result[key] for key in ('doc_id','chunk_id','source','content_hash','chunk_ids') if key in result}
                source.update(id=number,location=result['location'],text=unit['quote'])
                sources.append(source)
                dependencies=[]
                for extra in unit['contexts']:
                    row=extra['source'];other={key:row[key] for key in ('doc_id','chunk_id','source','content_hash','chunk_ids') if key in row}
                    other.update(id=len(sources)+1,location=row['location'],text=extra['quote'])
                    sources.append(other);dependencies.append(dict(source_id=other['id'],quote=other['text'],relation=extra['relation']))
                cards.append(dict(id=len(cards)+1,source_id=number,quote=unit['quote'],
                    rank_text=unit['rank_text'],context=dependencies,source_constraints=unit['constraints'],
                    unit_id=unit['unit_id'],obligations=unit['obligations'],owner_rules=unit['owner_rules'],
                    governing_rule=unit['governing_rule'],selection_details=unit['selection_details']))
    for number, (_, result, quote) in enumerate(candidates, 1):
        if os.environ.get('RAG_STRUCTURAL_PDF','0')=='1' and page_key(result) and grouped:
            from source_structure import source_sentences,HEADING
            pieces=[HEADING.sub('',s).strip() for s in source_sentences(quote) if len(s.strip())>=8]
            known=[(page_key(u['source']),u['quote']) for u in grouped]
            known.extend((page_key(c['source']),c['quote']) for u in grouped for c in u['contexts'])
            if pieces and all(any(key==page_key(result) and _normalize(piece) in _normalize(text)
                                 for key,text in known) for piece in pieces):continue
        source = {key: result[key] for key in ("doc_id", "chunk_id", "source", "content_hash", "chunk_ids")
                  if key in result}
        source.update(id=len(sources)+1, location=result.get("location", "text"), text=quote)
        if (pdf := page_key(result)) and quote in result.get('_verified_lettered_quotes', ()):
            source['verified_pdf_lettered_group'] = True
        sources.append(source)
        cards.append(dict(id=len(cards)+1, source_id=source['id'], quote=quote,
                          **({'rank_text':result['_rank_text']}
                             if result.get('_rank_text') else {})))
        if (page_key(result), quote) in wrapped_candidate_keys:
            wrapped_source_ids.add(source['id'])
    if pdf_embedding is not None and reranker is not None:
        cards = shortlist_pdf(cards, sources, question, pdf_embedding,
                              **({'preferred_pages':{page_key(r) for r in results if page_key(r)}} if grouped else {}))
    # Default OFF source-quote contrast experiment. Standard PDF passages can
    # split a two-line table row into a label and a numeric cell and the global
    # reranker may then drop BOTH fact owners. Only for an explicit comparison
    # with two unique original same-document/revision/physical-page row spans,
    # add the exact, unmodified literal quote cards as candidates. It does NOT
    # assert that a generated answer is correct, merge source citations or
    # change the normal route without user-enabled environment opt-in.
    contrast_pair_shadow = (os.environ.get('RAG_PDF_CONTRAST_PAIR_SHADOW', '0') == '1'
                            and expand_pdf and bool(chunks) and any(page_key(r) for r in results)
                            and os.environ.get('RAG_PDF_DUAL_ROW_SHADOW', '0') != '1'
                            and os.environ.get('RAG_PDF_WRAPPED_ROW_SHADOW', '0') != '1')
    if contrast_pair_shadow:
        from tools.rag_rank_comparison_quoted_pair_shadow_20261121 import (
            reconstruct_two_original_rows)
        for pair in reconstruct_two_original_rows(question, results, chunks):
            src, quote = pair['source'], pair['quote']
            if any(c['quote'] == quote
                   and sources[c['source_id'] - 1].get('chunk_id') == src['chunk_id']
                   for c in cards):
                continue
            source = dict(src, id=len(sources)+1)
            sources.append(source)
            cards.append(dict(id=len(cards)+1, source_id=source['id'], quote=quote))
    # Experimental generic evidence-set selection: unlike independent top-k
    # ranking, reward marginal coverage of distinct requested source facets.
    # This never constructs new quotes/claims and is disabled by default.
    coverage_set_shadow = (
        os.environ.get('RAG_COVERAGE_SET_SHADOW', '0') == '1'
        and not contrast_pair_shadow
        and os.environ.get('RAG_PDF_DUAL_ROW_SHADOW', '0') != '1'
        and os.environ.get('RAG_PDF_WRAPPED_ROW_SHADOW', '0') != '1')
    if coverage_set_shadow:
        from tools.rag_coverage_set_selector_20261121 import select_coverage_evidence
        ranked = select_coverage_evidence(
            cards, question, reranker, limit=CARD_LIMIT, budget=8400)
    else:
        ranked = rank_evidence(cards, question, reranker, limit=CARD_LIMIT)
    if contrast_pair_shadow:
        from tools.rag_rank_comparison_quoted_pair_shadow_20261121 import (
            promote_two_explicit_source_rows)
        ranked = promote_two_explicit_source_rows(
            question, cards, ranked, sources, chunks, limit=CARD_LIMIT)
    # SHADOW ONLY: both explicitly named, *different* wrapped measurement
    # rows of one authenticated physical page must survive context ranking
    # together. This does not synthesize a claim or approve its semantics.
    if (os.environ.get('RAG_PDF_DUAL_ROW_SHADOW', '0') == '1'
            and re.search(r'\b(?:сравн\w*|сопостав\w*|отлич\w*|разниц\w*)\b', question, re.I)
            and wrapped_source_ids):
        groups = {}
        for card in cards:
            if card['source_id'] in wrapped_source_ids:
                owner = sources[card['source_id']-1]
                key = page_key(owner)
                if key:
                    groups.setdefault(key, []).append(card)
        eligible = [group for group in groups.values()
                    if len(group) == 2 and len({x['quote'] for x in group}) == 2]
        if len(eligible) == 1:
            two = eligible[0]
            two_ids = {c['source_id'] for c in two}
            kept = [card for card in ranked if card['source_id'] not in two_ids]
            combined = kept[:max(0,CARD_LIMIT - 2)] + two
            ranked = [dict(card,id=i) for i,card in enumerate(combined,1)]
    # Generic, default-OFF original-physical-owner retention. This can only
    # retain two distinct source-owned literal passages supplied by the
    # separate provenance-bounded retrieval stage; it never synthesizes a
    # value, answers a question, or approves semantic entailment.
    if (os.environ.get('RAG_JOINT_PHYSICAL_CONTEXT_SHADOW','0') == '1'
            and protected_source_chunk_ids and expand_pdf and chunks
            and not contrast_pair_shadow
            and os.environ.get('RAG_PDF_DUAL_ROW_SHADOW','0') != '1'
            and os.environ.get('RAG_PDF_WRAPPED_ROW_SHADOW','0') != '1'):
        from tools.rag_joint_owner_card_reservation_20261121 import (
            reserve_joint_source_cards)
        sources,ranked = reserve_joint_source_cards(
            question,ranked,sources,chunks,protected_source_chunk_ids,
            limit=CARD_LIMIT,budget=8400)
    if regions or any(page_key(result) for result in results):
        budget, kept = 8400, []
        for card in ranked:
            cost=len(card['quote'])+sum(len(r['quote']) for r in card.get('context',[]))
            if cost <= budget:
                kept.append(card)
                budget -= cost
        ranked = kept
    # rank_evidence renumbers the card IDs while keeping the original source IDs.
    ranked_sources = [sources[card["source_id"] - 1] for card in ranked]
    used={r['id'] for r in ranked_sources}
    for card in ranked:
        card.pop('rank_text',None)
        for dependency in card.get('context',[]):
            if dependency['source_id'] not in used:
                ranked_sources.append(sources[dependency['source_id']-1]);used.add(dependency['source_id'])
    return ranked_sources, ranked


def has_conflict(claims, sources):
    """Flag differing quantities in otherwise identical clauses across documents."""
    by_id = {source["id"]: source for source in sources}
    clauses = {}
    for claim in claims:
        source = by_id[claim["source_id"]]
        doc_id = source["doc_id"]
        scope = source.get("source", "") + "\n" + claim["quote"]
        version = TITLE_VERSION.search(scope)
        applicability = (bool(ARCHIVED.search(scope)), version[1] if version else None)
        for clause in re.split(r"(?<=[.!?])\s+(?=[A-ZА-ЯЁ])", claim["quote"]):
            text = " ".join(clause.casefold().split()).rstrip(".")
            numbers = tuple(QUANTITY.findall(text))
            if not numbers:
                continue
            key = (applicability, QUANTITY.sub("#", text))
            for old_doc, old_numbers in clauses.get(key, []):
                if old_doc != doc_id and old_numbers != numbers:
                    return True
            clauses.setdefault(key, []).append((doc_id, numbers))
    return False


def choose_evidence(client, model, question, sources, cards):
    schema = deepcopy(SCHEMA)
    schema["properties"]["evidence_ids"]["items"]["enum"] = [card["id"] for card in cards]
    payload = dict(question=question, sources=[{key: source[key] for key in ("id", "source", "location")}
                                              for source in sources], evidence=cards)
    raw = client.generate(model, [{"role": "system", "content": SYSTEM},
                                  {"role": "user", "content": json.dumps(payload, ensure_ascii=False)}], schema)
    if not isinstance(raw, dict) or set(raw) != {"status", "evidence_ids"}:
        raise AnswerError("Некорректный выбор выдержек.")
    status, ids = raw["status"], raw["evidence_ids"]
    by_id = {card["id"]: card for card in cards}
    if (status not in ("answered", "insufficient") or not isinstance(ids, list) or len(ids) > 4
            or any(type(i) is not int or i not in by_id for i in ids) or len(set(ids)) != len(ids)):
        raise AnswerError("Некорректный выбор выдержек.")
    result = validate_answer(dict(status=status,
        claims=[dict(text=by_id[i]["quote"], quote=by_id[i]["quote"], source_id=by_id[i]["source_id"]) for i in ids]), sources)
    if has_conflict(result["claims"], result["sources"]):
        result["status"] = "conflict"
    return result


def question_event_dates(question):
    asks_event = PAST_EVENT.search(question) and (
        re.search(r"\bли\b", question, re.IGNORECASE)
        or re.match(r"^(?:когда|где|кто|во сколько)\b", question, re.IGNORECASE)
        or PAST_EVENT.match(question))
    return dates(question) if asks_event else set()


def answer_part(store, client, model, question, document_ids):
    results = retrieve_for_answer(store, question, document_ids=document_ids)
    result_chunks = adjacent_context(scoped_results(question, results), getattr(store, "chunks", None))
    sources, cards = context_for(question, result_chunks, event_dates=question_event_dates(question),
                                 reranker=getattr(store, "reranker", None), chunks=getattr(store, "chunks", None))
    if not cards:
        return dict(status="insufficient", sources=[], claims=[]), sources, False
    try:
        return choose_evidence(client, model, question, sources, cards), sources, True
    except (OllamaError, AnswerError) as exc:
        reason = "model_error" if isinstance(exc, OllamaError) else "evidence_validation"
        return dict(status="evidence", sources=sources[:3], claims=[], fallback_reason=reason), sources, True


def merge_parts(parts, *, answer_mode="structured", overview=False):
    statuses = [result["status"] for _, result in parts]
    automatic = answer_mode == "automatic"
    if "conflict" in statuses:
        status = "conflict"
    elif all(s == "answered" for s in statuses):
        status = "answered"
    elif "answered" in statuses or (automatic and "partial" in statuses):
        status = "partial"
    elif "evidence" in statuses:
        status = "evidence"
    elif automatic and "clarify" in statuses:
        status = "clarify"
    else:
        status = "insufficient"
    sources, claims, lines, sections = [], [], [], []
    if status in MESSAGES:
        lines.append(MESSAGES[status])
    for index, (question, part) in enumerate(parts, 1):
        if overview:
            lines.append(question)
        elif len(parts) > 1:
            lines.append(f"{index}. {question.rstrip('?')}?")
        if part["status"] in MESSAGES and len(parts) > 1 and not automatic:
            lines.append(MESSAGES[part["status"]])
        # Candidate-only sources are kept separate from citations for mixed answers.
        if not part["claims"] and status != "evidence":
            if automatic:
                text = part.get("text") or MESSAGES.get(part["status"], "Уточните вопрос.")
                lines.append(text)
                if overview:
                    sections.append(dict(title=question, text=text, source_ids=[], status=part["status"]))
            continue
        numbers = {}
        for source in part["sources"]:
            number = len(sources) + 1
            numbers[source["id"]] = number
            sources.append(dict(source, id=number))
        for claim in part["claims"]:
            number = numbers[claim["source_id"]]
            if not automatic:
                lines.append(f"«{claim['quote']}» [{number}]")
            mapped = dict(claim, source_id=number)
            if claim.get('supporting_evidence'):
                mapped['supporting_evidence'] = [dict(item, source_id=numbers[item['source_id']])
                                                for item in claim['supporting_evidence']]
            claims.append(mapped)
        if automatic:
            text = re.sub(r"\[(\d+)\]", lambda match: f"[{numbers.get(int(match[1]), match[1])}]",
                          part.get("text") or MESSAGES.get(part["status"], "Уточните вопрос."))
            if len(parts) > 1 and not overview and part["status"] == "partial":
                text = "Эту часть вопроса удалось подтвердить только частично.\n\n" + text
            lines.append(text)
            if overview:
                lead = part["claims"][0]["text"] if part["claims"] else ""
                sections.append(dict(title=question, text=text, source_ids=list(numbers.values()),
                                     preview=lead if len(lead) <= 420 else "", status=part["status"]))
    result = dict(status=status, text="\n\n".join(lines), sources=sources, claims=claims,
                  part_statuses=statuses, answer_mode=answer_mode)
    reason = next((part["fallback_reason"] for _, part in parts if "fallback_reason" in part), None)
    if reason:
        result["fallback_reason"] = reason
    if overview:
        result["overview_sections"] = sections
    return result


def answer_structured(store, client, model, question, *, document_ids=None, diagnostics=False):
    question = question.strip()
    if not question or len(question) > 2000:
        raise AnswerError("Введите вопрос длиной от 1 до 2000 символов.")
    view = RecordingSearch(store) if diagnostics else store
    parts, context, called = [], [], False
    questions = split_question(question)
    result = discover_documents(view, question, document_ids=document_ids) if len(questions) == 1 else None
    if result is None:
        if getattr(view, "chunks", None) == []:
            result = dict(status="empty", text="Добавьте документы в библиотеку, чтобы задавать вопросы.",
                          sources=[], claims=[])
        else:
            for part in questions:
                reply, supplied, llm_called = answer_part(view, client, model, part, document_ids)
                parts.append((part, reply))
                context.extend(supplied)
                called |= llm_called
            result = merge_parts(parts)
            result["model"] = model
    if diagnostics:
        result["diagnostics"] = dict(version=1, calls=view.calls,
            mode="answer_context" if view.calls else "document_discovery" if result["status"] == "documents" else "empty",
            context_chunk_ids=list(dict.fromkeys(s["chunk_id"] for s in context)),
            context_doc_ids=list(dict.fromkeys(s["doc_id"] for s in context)),
            context_chars=sum(len(s["text"]) for s in context), context_limit_chars=len(questions) * CARD_LIMIT * CARD_CHARS,
            source_limit=len(questions) * CARD_LIMIT, evidence_cards=len(context), llm_called=called,
            status=result["status"], fallback_reason=result.get("fallback_reason"), answer_mode="structured",
            part_statuses=result.get("part_statuses", []), scores_are_probabilities=False)
    return result
