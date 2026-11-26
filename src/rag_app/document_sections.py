"""Read-only section projection over source-bound chunks from existing libraries."""
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
import os
import re

from document_navigation import terms
from ingestion import IngestionError, extract_docx_blocks


DOCX_BLOCK = re.compile(r"^block:(\d+)/paragraph$")
NUMBERED_SUBHEADING = re.compile(r"^(\d{1,2}(?:\.\d{1,2})+)\.\s+([^\n]{3,100})$")
MARKDOWN = re.compile(r"^(#{1,6})\s+(.+?)\s*#*$")
LIST_ITEM = re.compile(r"^(?:[-*•–]\s+|\d{1,3}[.)]\s+)")
EXPLICIT_SECTION = re.compile(
    r"""\b(?:раздел\w*|глав\w*|вкладк\w*|секци\w*|section)\s+(?:«([^»]+)»|"([^"]+)"|„([^“]+)“)""",
    re.IGNORECASE,
)
UNQUOTED_SECTION = re.compile(
    r"\b(?:из|в|по|согласно)\s+(?:раздел[аеу]?|глав[аеуы]|вкладк[аеуы]|секции|section)\s+([^?!.;,:]+)",
    re.IGNORECASE,
)
EXCLUDE = re.compile(r"(?:\bкроме|\bбез|\bне\s+из|\bexcept|\bwithout)\s*$", re.IGNORECASE)


@dataclass
class Section:
    title: str
    level: int
    doc_id: str
    source: str
    location: str
    origin: str
    rows: list[dict] = field(default_factory=list)
    parents: tuple[str, ...] = ()


def section_name(question):
    for match in EXPLICIT_SECTION.finditer(question):
        if not EXCLUDE.search(question[:match.start()]):
            return next(value.strip() for value in match.groups() if value)
    match = UNQUOTED_SECTION.search(question)
    if match and not (EXCLUDE.search(question[:match.start()]) or
                      re.search(r"\bне\s*$", question[:match.start()], re.IGNORECASE)):
        # OFF-only: a topical description such as "в разделе о финансовой
        # стабильности" is not necessarily an exact physical heading.
        # The default behavior remains unchanged for existing users.
        if (os.environ.get("RAG_TOPICAL_SECTION_SHADOW", "0") == "1"
                and re.match(r"^\s*о\s+", match[1], re.I)):
            return None
        return match[1].strip(" «»\"")
    return None


def named_factual_section_owner(store, question, document_ids=None):
    """Find a unique document containing a literal standalone named heading.

    Heading extraction can miss unstyled DOCX paragraphs even though their
    text survived indexing. Never infer ownership from mentions in prose, and
    never widen an explicitly selected document scope.
    """
    name = section_name(question)
    chunks = getattr(store, "chunks", None)
    if not name or not isinstance(chunks, list):
        return None
    words = name.strip().split()
    if not words or len(words) > 14:
        return None
    heading = re.compile(r"^[ \t]*" + r"[ \t]+".join(
        re.escape(word) for word in words) + r"[ \t]*$", re.I | re.M)
    allowed = set(document_ids) if document_ids is not None else None
    owners = {item["doc_id"] for item in chunks
              if allowed is None or item["doc_id"] in allowed
              if heading.search(item.get("text", ""))}
    return list(owners) if len(owners) == 1 else None


def named_factual_section_rows(store, question, document_ids=None):
    """Literal heading evidence only, excluding similar rules in later sections.

    A unique document owner is not sufficient to resolve a general deadline:
    that same document may contain variant-specific deadlines. Preserve the
    exact indexed heading chunk as the scoped search evidence.
    """
    owner = named_factual_section_owner(store, question, document_ids)
    if not owner:
        return []
    name = section_name(question)
    words = name.strip().split()
    heading = re.compile(r"^[ \t]*" + r"[ \t]+".join(
        re.escape(word) for word in words) + r"[ \t]*$", re.I | re.M)
    rows = []
    for item in store.chunks:
        if item["doc_id"] != owner[0]:
            continue
        match = heading.search(item.get("text", ""))
        if match:
            # The indexed chunk can begin in the PREVIOUS section. Trim that
            # prefix and join line-wrapped paragraphs so one substantive rule
            # remains one passage rather than three isolated snippets. Only
            # whitespace is changed; the original hash/doc_id/chunk_id remain
            # attached and normal normalized-quote verification still applies.
            # Preserve all wrapped lines of the operative rule. Once a
            # complete sentence is reached, a new standalone heading starts
            # another section and must not contaminate this named section.
            lines = item["text"][match.start():].splitlines()
            selected = [lines[0]]
            complete_sentence = False
            for line in lines[1:]:
                stripped = line.strip()
                if complete_sentence and heading_marker(stripped, docx_gap=True):
                    break
                selected.append(line)
                if stripped.endswith((".", "!", "?")):
                    complete_sentence = True
            excerpt = " ".join(" ".join(selected).split())
            rows.append(dict(item, text=excerpt))
    return rows


def excluded_sections(question):
    return {terms_name(value) for match in EXPLICIT_SECTION.finditer(question)
            if EXCLUDE.search(question[:match.start()])
            for value in match.groups() if value}


def eligible_sections(question, sections):
    excluded = excluded_sections(question)
    return [section for section in sections
            if not excluded.intersection((*section.parents, terms_name(section.title)))]


def terms_name(text):
    return " ".join(text.casefold().split())


def heading_marker(text, *, docx_gap=False):
    markdown = MARKDOWN.fullmatch(text)
    if markdown:
        return markdown[2].strip(), len(markdown[1]), "markup"
    numbered = re.fullmatch(r"\d{1,2}[.)]\s+([^!?\d|]{3,45})", text) if docx_gap else None
    if numbered and len(numbered[1].split()) <= 7:
        return numbered[1].strip(". "), 1, "tentative"
    if (not 3 <= len(text) <= 100 or not 1 <= len(text.split()) <= 12
            or LIST_ITEM.match(text) or "|" in text or not any(c.isalpha() for c in text)):
        return None
    if text.endswith(":") and ":" not in text[:-1]:
        return text[:-1].strip(), 1, "label"
    if docx_gap and len(text) <= 45 and len(text.split()) <= 7 and not re.search(r"[!?\d]", text):
        # A missing block number is usually a blank paragraph. Such labels
        # bound tentative sections but are never selected from keywords alone.
        return text.strip(". "), 1, "tentative"
    return None


def chunk_spans(chunk):
    """Recover exact original block slices already carried by structural chunks."""
    text = chunk["text"]
    refs = chunk.get("context_segments", []) + chunk.get("segments", [])
    if not refs:
        yield chunk.get("location", "text"), 0, text, False, None
        return
    position = 0
    context_count = len(chunk.get("context_segments", []))
    for index, ref in enumerate(refs):
        start, end = ref["start_char"], ref["end_char"]
        value = text[position:position + end - start]
        position += end - start + 1
        yield ref["location"], start, value, index < context_count, ref.get("kind")


def native_docx_headings(store, doc_id, source):
    if Path(source).suffix.lower() != ".docx":
        return {}
    read_original = getattr(store, "original", None)
    data = read_original(doc_id) if callable(read_original) else None
    if not isinstance(data, bytes):
        return {}
    try:
        return {block.location: (block.text.strip(), block.level, "style")
                for block in extract_docx_blocks(data) if block.kind == "heading" and block.text.strip()}
    except IngestionError:
        return {}


def sections_in_document(chunks, native):
    sections, active, seen = [], [], set()
    table_headers = {}
    previous_block = 0
    for chunk in chunks:
        for location, start, span, is_context, block_kind in chunk_spans(chunk):
            table, delimiter, row_number = location.partition("/row:")
            if is_context and delimiter:
                if row_number == "1":
                    table_headers[table] = span.strip()
                continue
            native_heading = native.get(location)
            match = DOCX_BLOCK.fullmatch(location)
            block = int(match[1]) if match else previous_block
            gap = previous_block > 0 and block > previous_block + 1
            previous_block = max(block, previous_block)
            lines = span.splitlines()
            for offset, line in enumerate(lines):
                text = line.strip()
                if not text:
                    continue
                # Legacy TXT/PDF windows can overlap. Their exact duplicate
                # lines must not re-open an earlier section or duplicate entries.
                key = (location, start, offset, text) if match or chunk.get("segments") else (location, text)
                if key in seen:
                    continue
                seen.add(key)
                marker = native_heading
                if marker is None and is_context and match:
                    marker = (text, 1, "style")
                if marker is None:
                    nested = NUMBERED_SUBHEADING.fullmatch(text) if match and not native else None
                    if nested:
                        marker = (nested[2], nested[1].count(".") + 1, "tentative")
                if marker is None:
                    marker = heading_marker(text, docx_gap=gap and offset == 0 and len(lines) == 1 and not native)
                if (marker is not None and marker[2] == "label"
                        and (native or any(section.origin in {"markup", "style"} for section in active))):
                    marker = None
                if marker is not None:
                    title, level, origin = marker
                    while active and active[-1].level >= level:
                        active.pop()
                    section = Section(title, level, chunk["doc_id"], chunk["source"], location, origin,
                                      parents=tuple(terms_name(parent.title) for parent in active))
                    active.append(section)
                    sections.append(section)
                    continue
                row = dict(chunk, text=text, location=location,
                           section_ancestry=tuple(terms_name(parent.title) for parent in active),
                           section_label=active[-1].title if active else None, block_kind=block_kind)
                if table in table_headers:
                    row["column_context"] = table_headers[table]
                for section in active:
                    section.rows.append(row)
    return [section for section in sections if section.rows]


def catalog(store, question, results, document_ids=None):
    """Read bounded candidate documents, respecting any caller-provided scope."""
    query = terms(question)
    chunks = getattr(store, "chunks", None)
    if not isinstance(chunks, list):
        return []
    allowed = set(document_ids) if document_ids is not None else None
    groups = defaultdict(list)
    for chunk in chunks:
        if allowed is None or chunk["doc_id"] in allowed:
            groups[chunk["doc_id"]].append(chunk)
    named = sorted(groups, key=lambda doc_id: -len(query & terms(groups[doc_id][0]["source"])))
    named = [doc_id for doc_id in named if query & terms(groups[doc_id][0]["source"])]
    candidates = [doc_id for doc_id in dict.fromkeys([*named[:4], *(row["doc_id"] for row in results)])
                  if doc_id in groups][:8]
    if section_name(question) and len(groups) <= 12:
        candidates = list(groups)
    found = []
    for doc_id in candidates:
        parts = groups[doc_id]
        cache = getattr(store, "section_cache", None)
        key = (doc_id, parts[0].get("content_hash"))
        if cache is not None and key in cache:
            found.extend(cache[key])
            continue
        if "section_path" in parts[0]:
            native = {heading["location"]: (heading["title"].lstrip("# ").rstrip("# "),
                       heading["level"], "style") for part in parts for heading in part["section_path"]}
        else:
            native = native_docx_headings(store, doc_id, parts[0]["source"])
        sections = sections_in_document(parts, native)
        if cache is not None:
            if len(cache) >= 12:
                cache.pop(next(iter(cache)))
            cache[key] = sections
        found.extend(sections)
    return found


def select_section(question, sections):
    requested = section_name(question)
    query = terms(question)
    scored = []
    for section in sections:
        title = terms(section.title)
        source = terms(section.source)
        if requested is not None:
            exact = terms_name(section.title) == terms_name(requested)
            if not exact and (not terms(requested) or terms(requested) != title):
                continue
            score = (int(exact), len((query - terms(requested)) & source))
        else:
            # Words shared with the file name tell us which file to open.
            # They do not distinguish its sections from one another.
            overlap = query & (title - source)
            if not overlap or section.origin == "tentative":
                continue
            score = (len(overlap), len(query & source), -len(title - query))
        scored.append((score, section))
    if not scored:
        return None, []
    best = max(score for score, _ in scored)
    matches = [section for score, section in scored if score == best]
    return (matches[0], []) if len(matches) == 1 else (None, matches)
