"""Source-bound context groups for questions about a previously identified subject."""
import re

from document_navigation import terms
from document_sections import catalog


SUBITEM = re.compile(r"^[-*•–]\s+")
BUNDLE_CHARS = 1150
LETTER_SUBITEM = re.compile(r"^\(?([a-zа-яё])\)\s+", re.I)
LETTER_BUNDLE_CHARS = 2300
LETTER_ALPHABET_RU = 'абвгдеёжзийклмнопрстуфхцчшщъыьэюя'
LETTER_ALPHABET_EN = 'abcdefghijklmnopqrstuvwxyz'
FIELD_QUESTION = re.compile(r"^(?:какой|какая|какое|какую)\s+([^\W\d_]+)", re.IGNORECASE)
FIELD_ROW = re.compile(r"^(?:[-•]\s+)?(?:\*\*)?([^:*\n]{2,64}):(?:\*\*)?\s+(\S.*)$")


def identity_row(store, question, results, document_ids):
    """A unique, explicitly labelled field can identify the subject of a follow-up."""
    match = FIELD_QUESTION.match(question)
    key = terms(match[1]) if match else set()
    if not key:
        return None
    found = {}
    for section in catalog(store, question, results, document_ids):
        for row in section.rows:
            field = FIELD_ROW.fullmatch(row["text"])
            if field and terms(field[1]) == key and len(field[2]) <= 180:
                if re.search(r"\b(?:неизвест\w*|не\s+(?:выбран\w*|указан\w*|назначен\w*))\b", field[2], re.I):
                    continue
                found[(row["doc_id"], row["location"], row["text"])] = row
    return next(iter(found.values())) if len(found) == 1 else None


def subject_section(store, anchor, results, document_ids):
    name = terms(anchor)
    if not name:
        return None
    found = []
    for section in catalog(store, anchor, results, document_ids):
        if section.origin not in {"markup", "style"}:
            continue
        overlap = name & terms(section.title)
        if len(overlap) >= 2 or (len(name) == 1 and overlap == name):
            found.append((len(overlap), section))
    if not found:
        return None
    best = max(score for score, _ in found)
    matches = [section for score, section in found if score == best]
    return matches[0] if len(matches) == 1 else None


def grouped_rows(rows):
    """Keep a label and its contiguous bullets together within their leaf section."""
    index = 0
    while index < len(rows):
        row = rows[index]
        index += 1
        if not row["text"].rstrip().endswith(":"):
            yield row
            continue
        # Legal PDFs often split a governing clause from its lettered
        # conditions, leaving a misleading orphan such as "а) отсутствие...".
        # Join ONLY a complete short run starting with а)/a) on one verified
        # document version + page; never invent or clip a missing sibling.
        if re.fullmatch(r"page:\d+", row.get('location', '')) and index < len(rows):
            first = LETTER_SUBITEM.match(rows[index]['text'])
            if first and first[1].casefold() in ('а', 'a'):
                alphabet = LETTER_ALPHABET_RU if first[1].casefold() == 'а' else LETTER_ALPHABET_EN
                group, next_index, next_letter = [row], index, 0
                while next_index < len(rows) and len(group) < 7:
                    child = rows[next_index]
                    marker = LETTER_SUBITEM.match(child['text'])
                    if (not marker or marker[1].casefold() != alphabet[next_letter]
                            or any(child.get(key) != row.get(key)
                                   for key in ('section_ancestry', 'doc_id', 'content_hash', 'location'))):
                        break
                    group.append(child)
                    next_index += 1
                    next_letter += 1
                # A single 'а)' may be continued on the next page. If the
                # group is incomplete or over budget, keep original entries.
                more = (next_index < len(rows)
                        and LETTER_SUBITEM.match(rows[next_index]['text']) is not None
                        and all(rows[next_index].get(k) == row.get(k)
                                for k in ('section_ancestry', 'doc_id', 'content_hash', 'location')))
                if (len(group) >= 3 and not more
                        and sum(len(part['text']) + 1 for part in group) <= LETTER_BUNDLE_CHARS):
                    index = next_index
                    yield dict(row, text='\n'.join(part['text'] for part in group),
                               evidence_group=True, location=row['location'],
                               chunk_ids=list(dict.fromkeys(part['chunk_id'] for part in group)))
                    continue
        group = [row]
        while index < len(rows) and len(group) < 6:
            child = rows[index]
            if (child["section_ancestry"] != row["section_ancestry"]
                    or not SUBITEM.match(child["text"])
                    or sum(len(part["text"]) + 1 for part in group) + len(child["text"]) > BUNDLE_CHARS):
                break
            group.append(child)
            index += 1
        if len(group) == 1:
            yield row
        else:
            yield dict(row, text="\n".join(part["text"] for part in group), evidence_group=True,
                       location=f"{row['location']} … {group[-1]['location']}",
                       chunk_ids=list(dict.fromkeys(part["chunk_id"] for part in group)))
