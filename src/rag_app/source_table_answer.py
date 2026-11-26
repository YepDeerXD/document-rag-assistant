"""Narrow source-extractive answer for explicit two-row PDF quantity comparisons.

No LLM is involved in this very restricted branch. Literal original page
fragments remain separate citations; source SHA, mode, units, row and page
must be unambiguous. Any uncertainty leaves the normal RAG route untouched.
This is NOT a general semantic entailment engine or table parser.
"""
from __future__ import annotations

from decimal import Decimal, InvalidOperation
import re

from answering import validate_answer

_QUESTION = re.compile(r'^\s*(?:верно\s+ли|правда\s+ли|так\s+ли|действительно\s+ли|можно\s+ли\s+считать|соответствует\s+ли)\b',re.I)
_MEASURE = re.compile(
    r'(?<![\w])(?P<value>\d+(?:[.,]\d+)?)\s*'
    r'(?P<unit>кВт|Вт|ВА|мА|А|В|кГц|Гц|%)'
    r'(?:(?<=%)(?![\w%])|\b)',re.I)
_VALUE_LINE = re.compile(r'^\s*\d+(?:[.,]\d+)?\s*(?:кВт|Вт|ВА|мА|А|В|кГц|Гц|%)\s*$',re.I)
_WORD = re.compile(r'[A-Za-zА-Яа-яЁё]{3,}')
_MODALITY = re.compile(r'\bне\s+(?:более|менее)\b',re.I)
_UNSUPPORTED_QUALIFIER = re.compile(
    r'\b(?:после|до|кроме|если|только|без|пока|когда|'
    r'при\s+условии|в\s+случае|за\s+исключением|'
    r'друг\w*|иного|иному|иной|нов\w*|стар\w*|чуж\w*|'
    r'обновл\w*|отличн\w*|альтернативн\w*)\b',re.I)
_VERSION_SCOPE = re.compile(
    r'\b(?:редакци\w*|верси\w*|архивн\w*|актуальн\w*|'
    r'текущ\w*|устаревш\w*|прошл\w*)\b',re.I)
_CONTRAST_TAIL = re.compile(
    r'^\s*(?:,\s*как\s+при\s+[A-Za-zА-Яа-яЁё-]{5,30})?\s*\?\s*$',re.I)
_OTHER_RELATION = re.compile(
    r'\b(?:больш\w*|меньш\w*|выш\w*|ниж\w*|равн\w*|'
    r'равен\w*|точн\w*|строг\w*|выше|ниже)\b',re.I)
_UNLICENSED_NEGATION = re.compile(r'\bне\b',re.I)


def _measure(text):
    match=_MEASURE.fullmatch(text.strip())
    if not match:
        return None
    try:
        value=str(Decimal(match['value'].replace(',','.')).normalize())
    except InvalidOperation:
        return None
    return (value,match['unit'].casefold())


def _lines(text):
    offset=0
    for part in text.splitlines(keepends=True):
        end=offset+len(part.rstrip('\r\n'))
        yield (offset,end,part.rstrip('\r\n'))
        offset+=len(part)


def _two_rows(source_text):
    """Only two same-heading, 3-line label + isolated value source spans."""
    lines=list(_lines(source_text))
    found=[]
    for index,(start,end,value) in enumerate(lines):
        if index<3 or not _VALUE_LINE.fullmatch(value):
            continue
        labels=[part[2].strip() for part in lines[index-3:index]]
        if (not all(labels) or any(_VALUE_LINE.fullmatch(label) for label in labels)
                or any(re.match(r'^(?:Таблица|Продолжение таблицы|Примечание)\b',label,re.I)
                       for label in labels)):
            continue
        # Compare the ENTIRE normalized label head. A common first 32 chars
        # can belong to two different subjects (e.g. device alpha vs beta).
        head=re.sub(r'\s+','',labels[0]).casefold()
        if (len(head)<24 or not _WORD.search(labels[0])
                or len(' '.join(labels))<34):
            continue
        begin=lines[index-3][0]
        quote=source_text[begin:end]
        if not quote.endswith(value):
            continue
        # The last label line can impose an independent applicability limit
        # on the numeric value, e.g. 'для сертифицированного модуля, не более'.
        # The fast path must never silently drop that scope from a broad query.
        qualification=re.match(
            r'^((?:для|в|при|на|с|у|от|по)\s+.+?)\s*,?\s*не\s+(?:более|менее)\s*$',
            labels[2],re.I)
        found.append(dict(heading=head,label=' '.join(labels),value=value.strip(),
                          scope=qualification[1].strip().casefold() if qualification else None,
                          quote=quote,begin=begin,end=end))
    if len(found)!=2 or found[0]['heading']!=found[1]['heading']:
        return []
    if found[0]['end']>found[1]['begin']:
        return []
    # Equal parameter headings may appear in DISTINCT tables, sections or
    # appendices on the same physical page. A new section, standalone numbered
    # heading or intervening note can change the applicable configuration;
    # identical labels alone must not bridge that scope boundary.
    between=source_text[found[0]['end']:found[1]['begin']]
    if re.search(
            r'(?im)^\s*(?:(?:Таблица|Продолжение\s+таблицы|'
            r'Примечани\w*|Раздел|Глава|Приложение)\b\s*\S+'
            r'|\d+(?:\.\d+){1,3}\.?\s+\S+)',between):
        return []
    return found


def _owner(question,first_measure,rows):
    prior=question[:first_measure.start()]
    compact=[re.sub(r'\s+','',r['label']).casefold() for r in rows]
    winners=[]
    for word in _WORD.findall(prior):
        if len(word)<9:
            continue
        # Require a genuinely discriminating inflection-invariant prefix.
        # 'постоянство' and 'постоянного' share six letters but are NOT one
        # subject/mode; their first eight characters distinguish them.
        stem=word.casefold()[:8]
        # An eight-letter prefix alone can conflate different nouns, e.g.
        # 'конденсации' versus 'конденсаторной'. Restrict fuzzy matches to
        # inflection-sized suffixes; never match arbitrary long continuations.
        endings=('ого','ому','ыми','ыми','ым','ом','ой','ая','ое','ые','ым','им')
        suffix=word.casefold()[8:]
        matches=[idx for idx,source in enumerate(compact)
                 if word.casefold() in source or (
                     suffix in endings
                     and any(source.startswith(stem+ending,pos)
                             for pos in [source.find(stem)] if pos>=0
                             for ending in endings))]
        if len(matches)==1:
            winners.append(matches[0])
    if not winners or len(set(winners))!=1:
        return None
    return winners[0]


def _source_owns_preposition_target(word, label):
    """A query's prepositional condition must occur in that source row.

    PDF extraction can join adjacent words. Only exact token containment or
    short conventional inflection after an eight-character stem is accepted;
    common prefixes of unrelated long nouns are insufficient.
    """
    token=word.casefold()
    compact=re.sub(r'\s+','',label).casefold()
    if len(token)<=2:
        # A two-letter actor ('ИП', 'ТС') cannot be certified by an incidental
        # two-character substring inside a different word.
        return bool(re.search(r'(?<![а-яёa-z])'+re.escape(token)+r'(?![а-яёa-z])',
                              label.casefold(),re.I))
    if token in compact:
        return True
    endings=('ого','ому','ыми','ым','ом','ой','ая','ое','ые','им')
    suffix=token[8:]
    return bool(len(token)>=9 and suffix in endings
                and any(compact.startswith(token[:8]+ending,pos)
                        for pos in (compact.find(token[:8]),) if pos>=0
                        for ending in endings))


def answer_binary_table_question(question,source_text,*,doc_id,source_name,
                                 source_sha256,location,chunk_id=None,chunk_ids=None):
    """Return a 1–2 cite answer only for an unambiguous explicit mode contrast.

    The indexed source revision and physically owned page must be separately
    authenticated by the caller. This function does not trust arbitrary URLs.
    """
    if (not isinstance(question,str) or not _QUESTION.match(question)
            or not question.rstrip().endswith('?')
            or not isinstance(doc_id,str) or not doc_id
            or not isinstance(source_name,str) or not source_name
            or not isinstance(source_sha256,str)
            or not re.fullmatch(r'[0-9a-f]{64}',source_sha256)
            or not isinstance(location,str)
            or not re.fullmatch(r'page:[1-9]\d*',location)):
        return None
    if _VERSION_SCOPE.search(question) or _UNSUPPORTED_QUALIFIER.search(question):
        return None
    mentions=list(_MEASURE.finditer(question))
    if len(mentions)!=1:
        return None
    # A clause after the asserted value may add unverified conditions. Permit
    # only a single literal 'as in the other mode' comparison, or nothing.
    if not _CONTRAST_TAIL.fullmatch(question[mentions[0].end():]):
        return None
    # A maximum is not an equality or a minimum. Require the exact operator
    # stated by the source, rather than matching the numeral alone.
    prefix=question[:mentions[0].start()]
    query_operator=list(_MODALITY.finditer(prefix))
    if len(query_operator)!=1:
        return None
    # A second negation or inequality can invert the literal comparison.
    # ALL-CAPS НЕ is ambiguous emphasis; do not certify its interpretation.
    remaining=prefix[:query_operator[0].start()]+prefix[query_operator[0].end():]
    if (re.search(r'\bНЕ\b',question)
            or _UNLICENSED_NEGATION.search(remaining)
            or _OTHER_RELATION.search(remaining)):
        return None
    rows=_two_rows(source_text)
    if len(rows)!=2:
        return None
    quantities=[_measure(row['value']) for row in rows]
    if None in quantities or quantities[0]==quantities[1]:
        return None
    index=_owner(question,mentions[0],rows)
    if index is None:
        return None
    # Additional long actor/condition words not appearing in *either* source
    # row may add an unlicensed qualifier. Fail closed, don't silently omit.
    claimed_scope=question[_QUESTION.match(question).end():mentions[0].start()]
    required_scope=rows[index].get('scope')
    if required_scope and required_scope not in ' '.join(claimed_scope.casefold().split()):
        return None
    # Remove source-owned explicit restriction and the interrogative 'что'.
    # Any remaining free-standing actor BEFORE the first 'при' is unsupported.
    initial=re.split(r'\bпри\b',claimed_scope,1,flags=re.I)
    if len(initial)>1:
        # A natural Russian interrogative often has a comma before 'что'.
        # Strip punctuation first so ', что' is not mistaken for a new actor.
        lead=re.sub(r'^[\s,;:]*что\b','',initial[0],flags=re.I).strip(' ,;:')
        if required_scope:
            lead=lead.casefold().replace(required_scope,'').strip(' ,;')
        if re.search(r'[а-яёa-z]',lead,re.I):
            return None
    labels=' '.join(re.sub(r'\s+','',row['label']).casefold() for row in rows)
    if any(token.casefold()[:8] not in labels for token in _WORD.findall(claimed_scope)
           if len(token)>=7):
        return None
    # Short user-supplied people/actors are still real conditions. They must
    # not be silently ignored merely because an older filter only checked
    # words of seven or more characters.
    # A free-standing actor before the source's mode preposition is not
    # licensed. Ordinary technical phrases after 'при' can contain short
    # inflected words (e.g. 'током') absent from lossy PDF text extraction.
    if re.search(r'\bчто\s+[а-яёa-z]{3,6}\s+при\b',claimed_scope,re.I):
        return None
    # Source-specific mode comparison never licenses an additional person,
    # location or beneficiary merely because the numeric row was retrieved.
    # Verify the noun following EVERY preposition, including short nouns that
    # the earlier long-word filter deliberately ignored.
    for match in re.finditer(r'\b(?:при|для|у|в|на|от|по|с)\s+([а-яёa-z]{2,})\b',
                             claimed_scope,re.I):
        if not _source_owns_preposition_target(match[1],rows[index]['label']):
            return None
    # A detached short actor appended after the verified mode can otherwise
    # hijack its numeric result, even without a preposition. The immediate
    # content term before the inequality must belong to the actual source row.
    precondition_end=max(0,query_operator[0].start()-_QUESTION.match(question).end())
    preceding_words=_WORD.findall(claimed_scope[:precondition_end])
    if preceding_words and not _source_owns_preposition_target(
            preceding_words[-1],rows[index]['label']):
        return None
    op=' '.join(query_operator[0].group().casefold().split())
    target_op=_MODALITY.findall(rows[index]['label'])
    if len(target_op)!=1 or ' '.join(target_op[0].casefold().split())!=op:
        return None
    requested=_measure(mentions[0].group())
    if requested not in quantities:
        return None
    other=1-index
    yes=requested==quantities[index]
    after_measure=question[mentions[0].end():]
    if after_measure.lstrip().startswith(','):
        # 'as in other mode' is a SECOND claim. It is supportable only when
        # the named other mode actually owns the asserted literal quantity.
        other_name=re.search(r'как\s+при\s+([A-Za-zА-Яа-яЁё-]{5,30})',after_measure,re.I)
        other_label=re.sub(r'\s+','',rows[other]['label']).casefold()
        self_label=re.sub(r'\s+','',rows[index]['label']).casefold()
        if (not other_name or len(other_name[1])<9
                or other_name[1].casefold()[:8] not in other_label
                or other_name[1].casefold()[:8] in self_label
                or requested!=quantities[other]):
            return None
    if not yes and requested!=quantities[other]:
        return None
    if not yes and requested[1]==quantities[index][1]:
        # Source upper/lower bounds are inequalities, NOT exact numeric
        # values.  'at most 9 W' entails 'at most 11 W'; using the other row
        # to answer No would be mathematically unsound. Delegate instead.
        return None
    if not yes:
        contrast_op=_MODALITY.findall(rows[other]['label'])
        if len(contrast_op)!=1 or ' '.join(contrast_op[0].casefold().split())!=op:
            return None
    picked=[index] if yes else [index,other]
    sources=[];claims=[]
    for source_id,row_index in enumerate(picked,1):
        row=rows[row_index]
        source=dict(id=source_id,doc_id=doc_id,source=source_name,
                    content_hash=source_sha256,location=location,text=row['quote'])
        if isinstance(chunk_id,str) and chunk_id:
            source['chunk_id']=chunk_id
        if isinstance(chunk_ids,(list,tuple)) and chunk_ids:
            source['chunk_ids']=list(chunk_ids)
        sources.append(source)
        label=('Для указанного в вопросе режима' if row_index==index
               else 'Для сопоставляемого режима')
        claims.append(dict(source_id=source_id,quote=row['quote'],origin='excerpt',
                           text=f'{label} в таблице указано {op} {row["value"]}.'))
    answer=validate_answer(dict(status='answered',claims=claims),sources)
    return dict(answer,text=('Да.' if yes else 'Нет.')+'\n\n'+answer['text'],
                table_extraction=dict(kind='source_owned_binary_mode_comparison',
                    quotes_physically_separate=True,source_sha256=source_sha256,
                    location=location,rows=len(picked),model_calls=0,
                    general_semantic_accuracy_verified=False))


def try_binary_table_from_retrieval(question,results,chunks):
    """Consider only top8 already retrieved pages from ONE document/revision.

    No global library browsing or access to arbitrary adjacent PDFs. If more
    than one page matches, no unique owner has been established: abstain from
    this fast path and let regular RAG operate normally.
    """
    if not _QUESTION.match(str(question or '')) or not chunks or not results:
        return None
    from pdf_context import page_key,page_regions
    retrieved=list(results[:8])
    relevant=[r for r in retrieved if page_key(r) is not None]
    if len(relevant)!=len(retrieved) or not relevant:
        return None
    owner={(r.get('doc_id'),r.get('content_hash')) for r in relevant}
    if len(owner)!=1 or next(iter(owner))[0] in (None,''):
        return None
    regions=page_regions(relevant,chunks)
    original_chunks={chunk['chunk_id']:chunk for chunk in chunks
                     if isinstance(chunk,dict) and chunk.get('chunk_id')}

    def entirely_on_own_page(chunk,key):
        if (not chunk or page_key(chunk)!=key
                or chunk.get('content_hash')!=key[1]):
            return False
        # A chunk may carry contextual spans copied from another page. The
        # general RAG can read them, but this no-LLM fast path cannot assign
        # their text to the current physical page.
        for name in ('segments','context_segments'):
            for segment in chunk.get(name,()) or ():
                if not isinstance(segment,dict) or segment.get('location')!=key[2]:
                    return False
        return True

    matches=[];seen=set()
    for row in relevant:
        key=page_key(row)
        if key in seen:
            continue
        seen.add(key)
        if not entirely_on_own_page(row,key):
            return None
        region=regions.get(row['chunk_id'])
        # Never silently fall back to row.text: it may be a nearby page's
        # `context_segments` surfaced under this row's location tag.
        if not region or not region[0] or not region[1]:
            continue
        page_text,region_ids=region
        if any(not entirely_on_own_page(original_chunks.get(cid),key)
               for cid in region_ids):
            return None
        result=answer_binary_table_question(question,page_text,
                  doc_id=row['doc_id'],source_name=row['source'],
                  source_sha256=row['content_hash'],location=row['location'],
                  chunk_id=row['chunk_id'],
                  chunk_ids=region_ids)
        if result:
            matches.append(result)
        if len(matches)>1:
            return None
    return matches[0] if len(matches)==1 else None
