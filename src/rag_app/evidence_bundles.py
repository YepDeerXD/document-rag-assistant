"""Recover bounded source units addressed by retrieved PDF passages, without reindexing."""
import re

from answering import _normalize
from document_navigation import terms
from linked_qualifications import REFERENCE, NOTE_REFERENCE, note_key, source_passages
from pdf_context import SENTENCES, page_key


POINT = re.compile(r"\bпункт[а-яё]*\s+(\d{1,3}(?:\.\d{1,3}){0,3})\b", re.I)
CHILDREN = re.compile(r"подпункт[а-яё]*\s+([\d\s,и()ли]+?)\s+пункт[а-яё]*\s+(\d{1,3})\b", re.I)
INTERNAL = re.compile(r"\b(?:настоящ[а-яё]+|прилагаем[а-яё]+|данн[а-яё]+|методических рекомендаций)\b", re.I)
EXTERNAL = re.compile(r"\b(?:кодекс[а-яё]*|федеральн[а-яё]+\s+закон[а-яё]*|[а-я]{1,4}\s+РФ)\b|№", re.I)
CHILD = re.compile(r"^(\d{1,3})\)\s+")


def scoped_passages(rows):
    namespace=None;titles={};output=[]
    for row,passage,section in source_passages(rows):
        if section and section.startswith('приложени:'):
            namespace=section
            previous=titles.get(namespace,'')
            if _normalize(passage) not in _normalize(previous):
                titles[namespace]=(previous+' '+passage).strip()[:600]
        scoped=(namespace+'::'+section if namespace and section and section!=namespace else section)
        output.append((row,passage,scoped))
    return output,titles


def references(text):
    """Explicit same-document references; a named external act is never followed."""
    result = {}
    for match, target in [*((match, match[1]) for match in REFERENCE.finditer(text)),
                          *((match, note_key(match)) for match in NOTE_REFERENCE.finditer(text))]:
        tail = SENTENCES.split(text[match.end():match.end() + 240],maxsplit=1)[0]
        marker = INTERNAL.search(tail)
        if marker and not EXTERNAL.search(tail[:marker.start()]):
            result.setdefault(target, None)
    for match in CHILDREN.finditer(text):
        if match[2] in result:
            result[match[2]] = set(re.findall(r"\d+", match[1]))
    return result


def evidence_bundle(anchors, chunks, *, max_chars=6500, max_sources=10):
    """Expand an address to its rule, continuations and explicitly referenced units.

    No embeddings or data migrations: persisted page offsets remain canonical.
    Every returned passage is checked against its original region and version.
    Numeric sibling expansion is limited to a shared deep parent, not a chapter.
    """
    documents, chosen, visited = {}, [], set()
    limited = False
    for anchor in anchors:
        key = page_key(anchor)
        if not key or not key[1]:
            continue
        document = key[:2]
        if document not in documents:
            rows = sorted((row for row in chunks if (other := page_key(row)) and other[:2] == document),
                          key=lambda row: (int(row['location'][5:]),
                                           (row.get('segments') or [{}])[0].get('start_char', 0)))
            documents[document] = scoped_passages(rows)
        blocks,titles = documents[document]
        needle = _normalize(anchor['text'])
        originals = [row for row, _, _ in blocks if row['location'] == anchor['location']
                     and needle in _normalize(row['text'])]
        if not needle or not originals:
            continue
        page = int(anchor['location'][5:])
        hits = [i for i, (row, passage, _) in enumerate(blocks)
                if row['location'] == anchor['location'] and
                (needle in _normalize(passage) or len(passage) >= 35 and _normalize(passage) in needle)]
        selected = set(hits)
        for hit in hits:
            section = blocks[hit][2]
            if section is None:
                continue
            parent = section.rsplit('.', 1)[0] if section.count('.') >= 2 else section
            left, right = hit, hit
            def belongs(index):
                row, _, unit = blocks[index]
                return (unit is not None and (unit == parent or unit.startswith(parent + '.'))
                        and abs(int(row['location'][5:]) - page) <= 2)
            while left and belongs(left - 1):
                left -= 1
            while right + 1 < len(blocks) and belongs(right + 1):
                right += 1
            selected.update(range(left, right + 1))
        refs = references(anchor['text'])
        required_indices={}
        for target, child_numbers in refs.items():
            targets={section for _,_,section in blocks if section==target or section and section.endswith('::'+target)}
            anchor_scopes={blocks[i][2].split('::')[0] for i in hits if blocks[i][2] and '::' in blocks[i][2]}
            in_scope={scope+'::'+target for scope in anchor_scopes} & targets
            if in_scope:
                targets=in_scope
            elif target in targets:
                targets={target}
            elif len(targets)>1:
                query=terms(anchor['text'])
                scores={unit:len(query & terms(titles.get(unit.split('::')[0],''))) for unit in targets}
                best=max(scores.values(),default=0)
                targets={unit for unit,score in scores.items() if score==best and best>=2}
            if len(targets)!=1:
                limited=True
                continue
            target_scope=next(iter(targets))
            active_child = None;parent_key=None
            for index, (ref_row, passage, section) in enumerate(blocks):
                if section != target_scope:
                    active_child = None;parent_key=None
                    continue
                child = CHILD.match(passage)
                if child:
                    active_child = child[1]
                elif active_child is None and parent_key is None:
                    parent_key=(*document,ref_row['location'],_normalize(passage))
                if child_numbers is None or active_child is None or active_child in child_numbers:
                    selected.add(index)
                    if child_numbers is not None and active_child in child_numbers:
                        required_indices[index]=dict(reference_parent_key=parent_key,
                            reference_group=target_scope+'/'+active_child)
        candidates = [(dict(blocks[i][0],reference_condition=i in required_indices,
                            **required_indices.get(i,{})),blocks[i][1]) for i in sorted(selected)]
        if not candidates:
            candidates = [(originals[0], anchor['text'])]
        for row, passage in candidates:
            normalized = _normalize(passage)
            identity = (*document, row['location'], normalized)
            if identity in visited or not normalized:
                continue
            if normalized not in _normalize(row['text']):
                continue
            if not 8 <= len(passage) <= 1500:
                limited = True
                continue
            visited.add(identity)
            chosen.append(dict(row, text=passage))
    # Remove overlapping windows contained in a longer verified window on the
    # same page, but never deduplicate across versions or documents.
    chosen = [row for row in chosen if not any(
        row is not other and page_key(row) == page_key(other)
        and len(row['text']) < len(other['text'])
        and _normalize(row['text']) in _normalize(other['text']) for other in chosen)]
    output, size = [], 0
    for row in chosen:
        if len(output) >= max_sources or size + len(row['text']) > max_chars:
            limited = True
            continue
        size += len(row['text'])
        output.append(dict(row, id=len(output) + 1))
    for row in output:
        parent=row.pop('reference_parent_key',None)
        if row.get('reference_condition') and parent:
            matches=[s for s in output if page_key(s)==parent[:3] and parent[3] in _normalize(s['text'])]
            if matches:row['reference_parent_id']=matches[0]['id']
            else:limited=True
        elif row.get('reference_condition'):
            limited=True
    return output, dict(limited=limited, source_count=len(output), chars=size)
