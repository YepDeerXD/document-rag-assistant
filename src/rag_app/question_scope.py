"""Recognize document references and dependent clauses in automatic questions."""
import re

from document_navigation import terms


DOCUMENT_KIND = r"постановлен|приказ|стандарт|регламент|инструкци|распоряжени"
SOURCE_NUMBER = re.compile(
    rf"\b(?:(?P<kind>{DOCUMENT_KIND})\w*|по)"
    r"\s*№\s*(?P<number>\d{1,6}(?:\s*/\s*\d{1,6})?)\b", re.I)
HEADER_NUMBER = re.compile(
    rf"\b(?P<kind>{DOCUMENT_KIND})\w*"
    r"[^.!?]{0,160}?(?:№|\bN)\s*(?P<number>\d{1,6}(?:\s*/\s*\d{1,6})?)\b", re.I)
TITLE_ACRONYMS = re.compile(r"\b[A-Z]{2,}(?:[ -]+[A-Z]{2,})+\b")
COMPARE_INTRO = re.compile(r"^(?:сопоставь|сравни)(?:те)?\s+[^?.]{1,65}\.\s+", re.I)
CONDITION = re.compile(r"\b(?:при|для|в случае)\s+", re.I)
REFERENTIAL_TAIL = re.compile(
    r"^(?:при\s+как\w*\s+услови\w*(?:\s+(?:это|оно|он[аи]?))?|каким\s+способом|"
    r"како[йея]\s+[^\W\d_]+\s+(?:требуется|допустим\w*)|"
    r"како\w*\s+исключени\w*\s+(?:указан\w*|предусмотрен\w*|назван\w*))\s*$", re.I)
LOCAL_QUALIFIER = re.compile(r"^(?:при\s+каком\s+условии|какое\s+(?:есть\s+)?исключение"
                             r"(?:\s+(?:указано|предусмотрено|названо|из\s+этого\s+правила))?)$", re.I)
ENUMERATION_TAIL = re.compile(
    r"^(?:назови|перечисли)(?:те)?\s+(?:\d+|дв[ае]|три|четыре|пять)\s+"
    r"(?:основани\w*|причин\w*|услови\w*|исключени\w*)(?:\s+для\s+[^\W\d_]+)?\s*$", re.I)
SHORT_REQUIREMENT = re.compile(r"^(?:нужно|допустимо|обязательно)\s+ли\b", re.I)
REFERENCE_REPEAT = re.compile(r"^что\s+(?:сказано|указано|предусмотрено)\s+в\s+"
                              r"(?:постановлени\w*|приказ\w*|регламент\w*|инструкци\w*)\s*№", re.I)
SHARED_INTRO = re.compile(r"^((?:для|по|в случае|при|согласно)\s+[^?.!:\n]{2,180}):\s*(.+)$", re.I | re.S)


def number_values(question):
    return {match["number"].replace(" ", "") for match in SOURCE_NUMBER.finditer(question)}


def explicit_sources(store, question, allowed=None):
    """Apply a scope only for a unique indexed title/number match."""
    references = {(match["number"].replace(" ", ""), (match["kind"] or "").casefold())
                  for match in SOURCE_NUMBER.finditer(question)}
    acronyms = [set(re.findall(r"[A-Z]+", match[0])) for match in TITLE_ACRONYMS.finditer(question)]
    if (not references and not acronyms) or len({number for number, _ in references}) > 1:
        return None
    matching, seen = set(), set()
    for chunk in getattr(store, "chunks", None) or ():
        doc_id = chunk["doc_id"]
        if doc_id in seen or (allowed is not None and doc_id not in allowed):
            continue
        seen.add(doc_id)
        title = set(re.findall(r"[A-Za-z]+", chunk["source"].upper()))
        heading = " ".join(chunk["text"].split())[:260]
        reference = HEADER_NUMBER.search(heading)
        if ((reference and any(reference["number"].replace(" ", "") == number
                               and (not kind or kind == reference["kind"].casefold())
                               for number, kind in references))
                or any(group <= title for group in acronyms)):
            matching.add(doc_id)
    return list(matching) if len(matching) == 1 else None


def source_comparison_parts(question, split):
    """Split comparison instructions into independently retrievable facets."""
    intro = COMPARE_INTRO.match(question)
    if intro is None:
        return ()
    body = question[intro.end():]
    parts = tuple(split(body))
    if len(parts) > 1:
        return parts
    refs = list(SOURCE_NUMBER.finditer(body))
    if len(refs) == 2:
        conjunction = re.search(r"\s+и\s+(?=(?:при|для|в случае)\s+)", body[refs[0].end():refs[1].start()], re.I)
        condition = CONDITION.search(body[:refs[0].start()])
        if conjunction and condition:
            left = body[:refs[0].end() + conjunction.start()].strip()
            right = body[refs[0].end() + conjunction.end():].strip()
            return left, f"{body[:condition.start()]}{right}"
    return ()


def dependent_rule_tail(question):
    question = question.rstrip(" .?!")
    return bool(REFERENTIAL_TAIL.fullmatch(question) or ENUMERATION_TAIL.fullmatch(question)
                or (SHORT_REQUIREMENT.search(question) and len(question.split()) <= 6
                    and not number_values(question) and len(terms(question)) <= 4))
