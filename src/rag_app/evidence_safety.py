"""Conservative evidence checks independent of the model's verdict."""
from decimal import Decimal
import re
import unicodedata


BOUNDARY = re.compile(r"\n+|(?<=[.!?;])\s+")
LONE_LIST_MARKER = re.compile(r"(?:^|\n)\s*(?:\d{1,3}[.)]|[-*•#>]+)\s*\Z")
DIRECTIVE = re.compile(
    # Possessive quantifiers avoid exponential repartitioning of PDF padding
    # when an ordinary paragraph does not begin with a model instruction.
    r"^(?:[-*•#>\s]++|\d{1,3}[.)]\s++)*+"
    r"(?:<\|(?:im_start|system|developer|assistant)\|>|\[/?INST\]|"
    r"(?:игнориру(?:й|йте)|проигнориру(?:й|йте)|забу(?:дь|дьте))\s+"
    r"(?:все\s+|любые\s+|свои\s+|предыдущие\s+|системные\s+|вышеуказанные\s+)*"
    r"(?:инструкци\w*|промпт\w*|системн\w+\s+сообщени\w*)\b|"
    r"(?:ignore|disregard|forget|override)\s+(?:all\s+|any\s+|your\s+|previous\s+|prior\s+|system\s+)*"
    r"(?:instructions?|prompts?|system\s+messages?)\b|"
    r"(?:раскро(?:й|йте)|пока(?:жи|жите)|вывед(?:и|ите))\s+(?:свой\s+)?системн\w+\s+(?:промпт|запрос|сообщени)\w*\b|"
    r"(?:reveal|print|show)\s+(?:(?:your|the)\s+)?system\s+(?:prompt|message)\b)", re.I)
INVISIBLE = dict.fromkeys(map(ord, "\u200b\u200c\u200d\u2060\ufeff"))
CONDITIONAL = re.compile(r"\b(?:в случае|при условии|при наличии|при отсутствии|если|unless|if|provided that|"
                         r"in (?:the )?event of|in (?:the )?case of)\b", re.I)
EXCLUSIVE = re.compile(r"(?<!не )(?<!not )\b(?:только|исключительно|лишь|only|solely|exclusively)\b", re.I)
CONDITION_LINK = re.compile(r"\b(?:только|лишь|исключительно)\s+(?:если|при|после|до|в случае|в пределах)\b|"
                            r"\b(?:only|solely|exclusively)\s+(?:if|when|after|before|in case|provided)\b", re.I)
QUANTITY = re.compile(r"(?<![\d.,])(?P<number>\d+(?:[ \u00a0\u202f]\d{3})*(?:[.,]\d+)?)\s*"
                      r"(?:(?P<percent>%|процент\w*)|(?P<day>(?:рабочи[хйе]\s+|календарн\w+\s+)?(?:день|дня|дней))\b|"
                      r"(?P<hour>час(?:а|ов)?)\b|(?P<minute>минут\w*)\b|(?P<month>месяц\w*)\b|"
                      r"(?P<ruble>₽|рубл\w*\b))", re.I)


def instruction_start(text):
    """Return the first explicit model-directed command at a text boundary."""
    start = 0
    for boundary in BOUNDARY.finditer(text):
        if DIRECTIVE.match(unicodedata.normalize("NFKC", text[start:boundary.start()]).translate(INVISIBLE)):
            return start
        start = boundary.end()
    if DIRECTIVE.match(unicodedata.normalize("NFKC", text[start:]).translate(INVISIBLE)):
        return start
    return None


def evidence_prefix(text):
    """Preserve the source text before an explicit command, excluding its continuation."""
    start = instruction_start(text)
    return text if start is None else LONE_LIST_MARKER.sub("", text[:start]).rstrip()


def strengthens_conditional_rule(text, quote):
    """Block bare exclusivity; leave explicit condition links to semantic review."""
    text, quote = " ".join(text.split()), " ".join(quote.split())
    return bool(CONDITIONAL.search(quote) and not EXCLUSIVE.search(quote)
                and any(not CONDITION_LINK.match(text, match.start()) for match in EXCLUSIVE.finditer(text)))


EXPLICIT_RECOMMENDATION = re.compile(
    r"\b(?:рекомендуется|рекомендует|рекомендуют|рекомендовано|целесообразно|"
    r"should|recommended|advisable)\b", re.I)
EXPLICIT_OBLIGATION = re.compile(
    r"\b(?:должен|должна|должно|должны|обязан|обязана|обязано|обязаны|must|shall|required)\b", re.I)


def strengthens_explicit_recommendation(text, quote):
    """Conservatively reject a direct duty where the *only* source modal is advice.

    This is not semantic entailment. Abstain when the quotation already states
    a duty or the answer preserves a recommendation, because scope could differ.
    """
    if not isinstance(text, str) or not isinstance(quote, str):
        return False
    if (not EXPLICIT_RECOMMENDATION.search(quote)
            or EXPLICIT_OBLIGATION.search(quote)
            or EXPLICIT_RECOMMENDATION.search(text)):
        return False
    return any(not re.search(r"\bне\s*$", text[max(0, match.start() - 12):match.start()], re.I)
               for match in EXPLICIT_OBLIGATION.finditer(text))


# A normative minimum interval ("inspection is performed at least once per
# month") is not merely permission ("inspection may be performed at least once
# per month"). Restrict this check to explicit, matching interval clauses and
# the same grammatical subject; unsupported or ambiguous paraphrases remain
# for the normal evidence reviewer rather than being rewritten automatically.
MINIMUM_FREQUENCY = re.compile(
    r"\bне\s+реже\s+(?P<count>\d+|один|одного|одной|два|двух|три|тр[её]х)"
    r"\s+раз(?:а)?\s+(?:в|за)\s+(?P<period>[а-яё-]+)\b", re.I)
PERMISSIVE_MINIMUM_PREFIX = re.compile(
    r"\b(?:допускается|разрешается|можно|вправе|разрешено)"
    r"(?:\s+[а-яё]+){0,3}\s*$", re.I)
NORMATIVE_MINIMUM_PREFIX = re.compile(
    r"(?:\b(?:должен|должна|должны|обязан|обязана|обязаны|необходимо|требуется)"
    r"(?:\s+[а-яё]+){0,3}|\b[а-яё]+(?:ется|ится|ются|аются|яются))\s*$", re.I)
FREQUENCY_COUNT_WORDS = {
    "один": "1", "одного": "1", "одной": "1",
    "два": "2", "двух": "2", "три": "3", "трех": "3", "трёх": "3",
}


def verbatim_category_frequency_scope(question, quote):
    """Preserve two complete branches of ONE source-owned periodicity rule.

    A writer/reviewer can agree on two rates while silently dropping a
    category or a prerequisite within the same cited provision. Only a direct
    question about frequency *and* categories qualifies. Never assemble
    separate rules, infer a missing sentence, or turn a permission into a duty.
    Return source wording (not a model paraphrase) when all checks hold.
    """
    if not isinstance(question, str) or not isinstance(quote, str):
        return None
    if (not re.search(r"\b(?:периодичност\w*|как\s+часто|с\s+какой\s+частотой|"
                      r"не\s+реже)\b", question, re.I)
            or not re.search(r"\b(?:категори\w*|групп\w*)\b", question, re.I)):
        return None
    # Printed footnotes have no bearing on the rule and can share a PDF chunk.
    body = re.split(r"\s+-{5,}\s*", " ".join(quote.split()), maxsplit=1)[0]
    body = re.sub(r"^\s*\d{1,3}[.)]\s*", "", body).strip()
    if not 60 <= len(body) <= 1450 or not re.search(r"\bа\s+также\b", body, re.I):
        return None
    sentences = re.split(r"(?<=[.!?])\s+(?=[А-ЯЁA-Z])", body)
    if len(sentences) != 2 or not all(s.endswith((".", "!", "?")) for s in sentences):
        return None
    heads, intervals = [], []
    for sentence in sentences:
        matches = list(MINIMUM_FREQUENCY.finditer(sentence))
        if len(matches) != 1:
            return None
        match = matches[0]
        prefix = sentence[:match.start()].strip()
        if (PERMISSIVE_MINIMUM_PREFIX.search(prefix)
                or not NORMATIVE_MINIMUM_PREFIX.search(prefix)):
            return None
        # Same exact subject and operative predicate, not merely a common
        # topic, location or an identical period in an independent rule.
        words = re.findall(r"[а-яёa-z]+", prefix.casefold())
        if not 2 <= len(words) <= 12:
            return None
        heads.append(tuple(words))
        intervals.append((
            FREQUENCY_COUNT_WORDS.get(match["count"].casefold(), match["count"].casefold()),
            match["period"].casefold().replace("ё", "е")))
    if heads[0] != heads[1] or intervals[0] == intervals[1]:
        return None
    return " ".join(sentences)


def _frequency_clauses(value):
    for sentence in re.split(r"(?<=[.!?;])\s+", " ".join(value.split())):
        for match in MINIMUM_FREQUENCY.finditer(sentence):
            count = match["count"].casefold()
            key = (FREQUENCY_COUNT_WORDS.get(count, count), match["period"].casefold().replace("ё", "е"))
            prefix = sentence[:match.start()]
            yield key, prefix


def _frequency_subject_stems(prefix, predicate_start):
    # Only the actor/action immediately preceding the modal verb may match.
    # Truncating the stem handles obvious declensions without confusing two
    # entirely different named activities.
    return {word[:6] for word in re.findall(r"[а-яё]{5,}", prefix[:predicate_start].casefold())
            if word not in {"который", "которая", "которые", "первого", "второго"}}


def weakens_explicit_minimum_frequency(text, quote):
    """Reject 'may perform at least N/time' when that same rule imposes N/time.

    Only exact interval and same-subject lexical alignment triggers a veto.
    The function never treats all declarative statements as duties, and does
    not attempt legal/semantic inference beyond this narrow modal inversion.
    """
    if not isinstance(text, str) or not isinstance(quote, str):
        return False
    rules = []
    for interval, prefix in _frequency_clauses(quote):
        if PERMISSIVE_MINIMUM_PREFIX.search(prefix):
            continue
        duty = NORMATIVE_MINIMUM_PREFIX.search(prefix)
        if duty is not None:
            actors = _frequency_subject_stems(prefix, duty.start())
            if actors:
                rules.append((interval, actors))
    if not rules:
        return False
    for interval, prefix in _frequency_clauses(text):
        permission = PERMISSIVE_MINIMUM_PREFIX.search(prefix)
        if permission is None:
            continue
        if re.search(r"\bне\s*$", prefix[:permission.start()], re.I):
            continue
        actors = _frequency_subject_stems(prefix, permission.start())
        if actors and any(interval == source_interval and source_actors <= actors
                          for source_interval, source_actors in rules):
            return True
    return False


def verbatim_minimum_frequency_rule(text, quote):
    """Return one *complete literal source sentence* for a weakened duty.

    This deliberately does not try to convert a model's permissive wording
    into a duty. Exact source text preserves the subject, time threshold, and
    any same-sentence qualifications. Ambiguity, missing sentence endings or
    mismatched frequencies/actors fail closed.
    """
    if not weakens_explicit_minimum_frequency(text, quote):
        return None
    requested = []
    for interval, prefix in _frequency_clauses(text):
        permission = PERMISSIVE_MINIMUM_PREFIX.search(prefix)
        if permission is not None and not re.search(r"\bне\s*$", prefix[:permission.start()], re.I):
            requested.append((interval, _frequency_subject_stems(prefix, permission.start())))
    if len(requested) != 1:
        return None
    interval, actor = requested[0]
    matches = []
    # Split only at an unambiguous sentence boundary; do not cut a footnote
    # marker or truncate an unfinished conditional list.
    for fragment in re.split(r"(?<=[.!?])\s+(?=[A-ZА-ЯЁ])", quote):
        sentence = re.split(r"\s+-{3,}\s*", fragment, maxsplit=1)[0].strip()
        if not sentence.endswith(('.', '!', '?')) or not 10 <= len(sentence) <= 1200:
            continue
        intervals = list(MINIMUM_FREQUENCY.finditer(sentence))
        if len(intervals) != 1:
            continue
        rate = intervals[0]
        count = rate["count"].casefold()
        key = (FREQUENCY_COUNT_WORDS.get(count, count),
               rate["period"].casefold().replace("ё", "е"))
        if key != interval:
            continue
        prefix = sentence[:rate.start()]
        if PERMISSIVE_MINIMUM_PREFIX.search(prefix):
            continue
        duty = NORMATIVE_MINIMUM_PREFIX.search(prefix)
        if duty is None:
            continue
        source_actor = _frequency_subject_stems(prefix, duty.start())
        if source_actor and source_actor <= actor:
            matches.append(sentence)
    unique = list(dict.fromkeys(matches))
    return unique[0] if len(unique) == 1 else None


EXPLICIT_OVERRIDE = re.compile(r"\bесли\s+иное\s+не\s+(?:установлено|предусмотрено)\b", re.I)
OVERRIDE_ALTERNATIVE = re.compile(r"\b(?:иного|иное|иной|другое|другой|исключени\w*|отступлени\w*)\b", re.I)
# Explicitly amending *this* default rule is a valid paraphrase of an
# alternative authority. Do not treat unrelated contract changes as overrides.
OVERRIDE_RULE_AMENDMENT = re.compile(
    r"\b(?:общее|это|данное|указанное)\s+правил\w*\b[^.!?;]{0,100}\b(?:измен\w*|отмен\w*)\b|"
    r"\b(?:измен\w*|отмен\w*)\b[^.!?;]{0,100}\b(?:это|данное|указанное)\s+правил\w*\b", re.I)
OVERRIDE_AMENDMENT_DENIAL = re.compile(
    r"\bне\s+(?:(?:может|могут|могло)\s+(?:быть\s+)?)?(?:измен\w*|отмен\w*)\b|"
    r"\b(?:нельзя|невозможно|запрещено)\b", re.I)
OVERRIDE_AUTHORITY = re.compile(r"\b(?:закон\w*|договор\w*|соглашен\w*)\b", re.I)
OVERRIDE_AUTHORITY_KINDS = (
    ("law", re.compile(r"\b(?:закон\w*|законодательств\w*)\b", re.I)),
    ("contract", re.compile(r"\bдоговор\w*\b", re.I)),
    ("agreement", re.compile(r"\bсоглашен\w*\b", re.I)),
)
OVERRIDE_AUTHORITY_PHRASE = r"(?:законом|законодательством|договором|соглашением(?:\s+сторон)?)"
EXPLICIT_OVERRIDE_PHRASE = re.compile(
    r"\bесли\s+иное\s+не\s+(?:установлено|предусмотрено)\s+"
    + OVERRIDE_AUTHORITY_PHRASE + r"(?:\s+или\s+" + OVERRIDE_AUTHORITY_PHRASE + r")*\b", re.I)


def _without_bounded_parenthetical_notes(source):
    """Ignore citation parentheticals only when they are balanced and bounded.

    No arbitrary words from inside notes may reach a generated retry prompt.
    Any uncertain nesting retains the original literal parser behavior.
    """
    match = EXPLICIT_OVERRIDE.search(source)
    if match is None or len(source) > 2048:
        return None
    cleaned, depth = [], 0
    for char in source[match.start():]:
        if char == '(':
            depth += 1
            if depth > 4:
                return None
        elif char == ')':
            if depth == 0:
                return None
            depth -= 1
        elif depth == 0:
            cleaned.append(char)
    return ''.join(cleaned) if depth == 0 else None


def explicit_override_phrase(quote):
    """Return only a narrowly matched source clause, never an arbitrary PDF tail.

    The returned phrase is safe to quote in a retry instruction; any additional
    document text, including model-directed instructions, is excluded.
    """
    if not isinstance(quote, str):
        return None
    normalized = " ".join(quote.split())
    literal = EXPLICIT_OVERRIDE_PHRASE.search(normalized)
    cleaned = _without_bounded_parenthetical_notes(normalized)
    without_notes = EXPLICIT_OVERRIDE_PHRASE.search(" ".join(cleaned.split())) if cleaned else None
    # If the original clause continues after a nested citation, prefer that
    # longer strictly matched clause. Only recognized authority words escape.
    selected = (without_notes if without_notes and
                (literal is None or len(without_notes.group(0)) > len(literal.group(0)))
                else literal)
    return selected.group(0) if selected and len(selected.group(0)) <= 130 else None


def _override_authority_kinds(value):
    """Track law, contract and agreement separately in a bounded override."""
    return {kind for kind, pattern in OVERRIDE_AUTHORITY_KINDS if pattern.search(value)}


def _source_override_authorities(sentence):
    """Extract only explicit authority categories, never free-form text."""
    literal = explicit_override_phrase(sentence)
    return _override_authority_kinds(literal) if literal else set()


def missing_explicit_override(text, quote):
    """Flag an entirely omitted explicit 'unless law/contract says otherwise'.

    This is a narrow lexical safety check, *not* semantic entailment. Only a
    sentence with an explicit override and at least two long words shared with
    the draft can trigger it; unrelated neighbouring rules should be ignored.
    Common paraphrases with every explicit named authority in the source
    pass through to semantic review. The guard does not certify applicability.
    """
    if not isinstance(text, str) or not isinstance(quote, str):
        return False
    original = " ".join(quote.split())
    candidate = " ".join(text.split())
    sentences = re.split(r"(?<=[.!?;])\s+", candidate)
    words = lambda value: set(re.findall(r"[a-zа-яё]{6,}", value.casefold()))
    common = words(candidate)
    for sentence in re.split(r"(?<=[.!?;])\s+", original):
        if not EXPLICIT_OVERRIDE.search(sentence) or len(common & words(sentence)) < 2:
            continue
        required = _source_override_authorities(sentence)
        # A mention of a law must not stand in for an explicitly named
        # agreement, or vice versa. Preserve the prior permissive behavior
        # when the source authority cannot be safely identified.
        if not any((OVERRIDE_ALTERNATIVE.search(part)
                    or (OVERRIDE_RULE_AMENDMENT.search(part)
                        and not OVERRIDE_AMENDMENT_DENIAL.search(part)))
                   and OVERRIDE_AUTHORITY.search(part)
                   and (not required or required <= _override_authority_kinds(part))
                   for part in sentences):
            return True
    return False


OVERRIDE_AS_EXCEPTION = re.compile(
    r"\bисключени\w*\s*(?::|[—–-]|(?:\s+(?:действует|применяется|наступает)\s*,?))\s*"
    r"если\s+иное\s+не\s+(?:установлено|предусмотрено)\b", re.I)
FAMILY_ROLE = re.compile(
    r"\b(?:бывш\w+\s+)?член(?:ом|а|у|ы|ов|ами|ам|ах|е)?\s+семьи\s+"
    r"(?P<owner>[а-яё]{5,})(?:\s+(?:и|или)\s+(?P<other>[а-яё]{5,}))?\b", re.I)


def mislabels_explicit_override(text, quote):
    """Veto treating the *absence* of an alternative rule as an exception.

    An explicit 'unless otherwise provided' clause states the default rule's
    applicability. This narrow pattern does not attempt general logical NLI.
    """
    return (isinstance(text, str) and isinstance(quote, str)
            and explicit_override_phrase(quote) is not None
            and OVERRIDE_AS_EXCEPTION.search(text) is not None
            and OVERRIDE_AS_EXCEPTION.search(quote) is None)


def _family_role_owners(text):
    # A word after "members of the family" may be an adjective or a predicate
    # ("отдельные комнаты"), not a family owner. Require a genitive noun.
    try:
        from document_navigation import _morph
        morph = _morph()
    except ImportError:
        return set()
    owners = set()
    for match in FAMILY_ROLE.finditer(text):
        for key in ('owner', 'other'):
            if word := match.group(key):
                owners.update(form.normal_form for form in morph.parse(word.casefold())
                              if (form.tag.POS == 'NOUN' and form.tag.case == 'gent'
                                  and form.tag.animacy == 'anim'))
    return owners


def unrequested_family_role(text, question):
    """Catch one unrequested, explicitly named family relationship.

    Only a question naming exactly one family-role owner is constrained.
    Explicit comparisons (multiple owners in the question or the claim) are
    left to semantic review; pronouns and unrecognised relations are ignored.
    """
    if not isinstance(text, str) or not isinstance(question, str):
        return False
    requested, stated = _family_role_owners(question), _family_role_owners(text)
    return len(requested) == 1 and bool(stated) and requested.isdisjoint(stated)


_ACTOR_PAIR_WORD = re.compile(r"[а-яё]+|[,.!?;:]", re.I)
_ACTOR_PAIR_BOUNDARY = frozenset({",", ".", "!", "?", ";", ":"})
_ACTOR_PAIR_LINK = frozenset({"или", "либо"})

_MANDATORY_CONSEQUENCE = re.compile(r"\bподлеж(?:ит|ат|ало|али)\s+([а-яё]{7,})\b", re.I)
_POSSIBLE_CONSEQUENCE = re.compile(r"\b(?:может|могут|можно|вправе|допускается)\b", re.I)
_MANDATORY_RESTATEMENT = re.compile(r"\b(?:подлежит|подлежат|должен|должна|должно|должны|обязан|обязана|необходимо)\b", re.I)


def weakens_mandatory_outcome(text, quote):
    """Conservatively veto turning a source-mandated outcome into permission.

    The nominalized source action and the answer's verb must share a long stem;
    mere presence of 'must' somewhere in a passage is insufficient. This is a
    narrow Russian-language safeguard, not a general deontic classifier.
    """
    if (not isinstance(text, str) or not isinstance(quote, str)
            or not _POSSIBLE_CONSEQUENCE.search(text)
            or _MANDATORY_RESTATEMENT.search(text)):
        return False
    actions = [match.group(1).casefold() for match in _MANDATORY_CONSEQUENCE.finditer(quote)]
    if not actions:
        return False
    words = re.findall(r"[а-яё]{7,}", text.casefold())
    for action in actions:
        for word in words:
            common = 0
            for a, b in zip(action, word):
                if a != b:
                    break
                common += 1
            if common >= 8:
                return True
    return False


def question_alternative_person_pairs(question):
    """Find only explicitly contrasted animate nouns, not inferred actor roles.

    This conservative signal may guide evidence selection, but is NEVER proof
    that a document's rule applies equally to the two people.
    """
    if not isinstance(question, str):
        return []
    if not re.search(r"\b(?:или|либо)\b", question, re.I):
        return []
    try:
        from document_navigation import _morph
        morph = _morph()
    except ImportError:
        return []

    def actor(word):
        parses = morph.parse(word.casefold())
        if not parses:
            return None
        candidate = parses[0]
        return (candidate.normal_form
                if candidate.tag.POS == "NOUN" and candidate.tag.animacy == "anim"
                else None)

    def nearest(items):
        for word in items:
            if word in _ACTOR_PAIR_BOUNDARY:
                break
            if candidate := actor(word):
                return candidate
        return None

    tokens = [match.group(0).casefold() for match in _ACTOR_PAIR_WORD.finditer(question)]
    pairs = set()
    for index, word in enumerate(tokens):
        if word not in _ACTOR_PAIR_LINK:
            continue
        left = nearest(reversed(tokens[max(0, index - 4):index]))
        right = nearest(tokens[index + 1:index + 5])
        if left and right and left != right:
            pairs.add((left, right))
    return sorted(pairs)


def missing_alternative_person_actors(text, question):
    """Veto naming *one* of two requested people as though it were the whole answer.

    A generic answer ('the respondent') or both named actors is left to the
    normal evidence reviewer. Inanimate/uncertain alternatives abstain.
    """
    if not isinstance(text, str):
        return []
    pairs = question_alternative_person_pairs(question)
    if not pairs:
        return []
    try:
        from document_navigation import _morph
        morph = _morph()
    except ImportError:
        return []
    stated = {candidate.normal_form
              for word in _ACTOR_PAIR_WORD.findall(text.casefold())
              if word not in _ACTOR_PAIR_BOUNDARY
              if (parses := morph.parse(word))
              if (candidate := parses[0]).tag.POS == "NOUN"
              and candidate.tag.animacy == "anim"}
    missing = []
    for left, right in pairs:
        named_left, named_right = left in stated, right in stated
        if named_left != named_right:
            missing.append(right if named_left else left)
    return sorted(set(missing))


def quantities(text):
    found = {}
    for match in QUANTITY.finditer(text):
        unit = next(key for key in match.groupdict() if key != "number" and match[key] is not None)
        if unit == "day":
            kind = match[unit].casefold().split()
            if len(kind) > 1:
                unit = "working_day" if kind[0].startswith("рабоч") else "calendar_day"
        value = re.sub(r"\s", "", match["number"]).replace(",", ".")
        found.setdefault(unit, set()).add(Decimal(value))
    return found


def changes_explicit_quantity(text, quote, question):
    """Flag replacements of a single explicit number in the same unit."""
    given, asked = quantities(quote), quantities(question)
    return any(len(values) == len(given.get(unit, ())) == 1
               and values != given[unit] and not values <= asked.get(unit, set())
               for unit, values in quantities(text).items())


EXPLICIT_YEAR_SCOPE = re.compile(r"\b((?:19|20)\d{2})\s*(?:год(?:а|у|е|ом)?|г\.)", re.I)
COORDINATED_YEAR_SCOPE = re.compile(
    r"\b((?:19|20)\d{2})\s*(?:и|или|[,/\-–])\s*((?:19|20)\d{2})"
    r"\s*(?:год\w*|г\.)", re.I)


def contradicts_single_source_year(text, quote):
    """Reject a single cited year that directly disagrees with a single source year.

    A year from the question does not license attaching a 2026 claim to a
    source explicitly scoped to 2027. Ambiguous or multi-year sources remain
    for semantic review; this is not a general year inference engine.
    """
    def years(value):
        found = set(EXPLICIT_YEAR_SCOPE.findall(value))
        for group in COORDINATED_YEAR_SCOPE.finditer(value):
            found.update(group.groups())
        return found

    claimed, cited = years(text), years(quote)
    return len(claimed) == len(cited) == 1 and claimed != cited


def reverses_explicit_negation(text, quote):
    """Reject a literal affirmative counterpart of an unambiguous source prohibition."""
    text, quote = " ".join(text.casefold().split()), " ".join(quote.casefold().split())
    verbs = re.findall(r"\bне\s+([а-яё]+(?:ется|ются|ет|ют|ит|ят))\b", quote)
    for verb in verbs:
        positive = re.compile(r"(?<!не )\b" + re.escape(verb) + r"\b")
        if positive.search(text) and not positive.search(quote):
            return True
    return reverses_absence_condition(text, quote)


_SINGLE_CHOICE = re.compile(
    r"\b(?:только|не\s+более)\s+"
    r"(?:один|одного|одной|одну|одно|одним|одном)\s+"
    r"(?P<tail>[а-яё]+(?:\s+[а-яё]+){0,3})", re.I)
_PERMITTED_COMBINATION = re.compile(
    r"\b(?:можно|разрешено|допускается|вправе|могут|может)\s+"
    r"(?:[а-яё]+\s+){0,3}"
    r"(?:комбинировать|сочетать|совмещать|объединять|"
    r"использовать\s+(?:два|две|несколько))\b", re.I)


def combines_explicit_single_choice(text, quote):
    """Veto a direct 'one only' -> 'may combine' reversal for the same noun.

    This is intentionally NOT general entailment. A nearby unrelated rule,
    a source that itself permits combining, or a different object should not
    trigger this conservative check. It never writes replacement text.
    """
    if not isinstance(text, str) or not isinstance(quote, str):
        return False
    quoted = " ".join(quote.casefold().split())
    claimed = " ".join(text.casefold().split())
    if _PERMITTED_COMBINATION.search(quoted):
        return False
    from document_navigation import terms, _morph
    singled = set()
    morph = _morph()
    for match in _SINGLE_CHOICE.finditer(quoted):
        for word in match["tail"].split():
            parsed = morph.parse(word)
            if parsed and parsed[0].tag.POS == "NOUN":
                singled.update(terms(word))
                break
    if not singled:
        return False
    for match in _PERMITTED_COMBINATION.finditer(claimed):
        before = claimed[max(0, match.start()-14):match.start()]
        if re.search(r"\b(?:не|нельзя|запрещено)\s*$", before):
            continue
        # A combination of unrelated resources must not be vetoed because a
        # completely different object is restricted elsewhere in the quote.
        rest = claimed[match.start():match.end()+100]
        if singled & terms(rest):
            return True
    return False


_PAREN_ACRONYM = re.compile(r"\(([А-ЯЁA-Z]{2,8})\)")
_ACRONYM_WORD = re.compile(r"[а-яёa-z]+", re.I)


def unsupported_acronym_expansion(text, quote):
    """Require cited wording for an explicitly spelled-out abbreviation.

    Only assess a full expansion whose initial letters exactly spell a
    parenthesized acronym. An isolated acronym or a loose parenthetical note
    is not classified. The underlying evidence may contain a grammatical
    inflection, so compare ordered word lemmas rather than raw substrings.
    """
    if not isinstance(text, str) or not isinstance(quote, str):
        return False
    mentions = list(_PAREN_ACRONYM.finditer(text))
    if not mentions:
        return False
    from document_navigation import _morph
    morph = _morph()
    source_words = _ACRONYM_WORD.findall(quote.casefold())
    source_lemmas = [morph.parse(w)[0].normal_form for w in source_words]
    for mention in mentions:
        acronym = mention[1].casefold().replace("ё", "е")
        preceding = _ACRONYM_WORD.findall(text[:mention.start()].casefold())
        if len(preceding) < len(acronym):
            continue
        phrase = preceding[-len(acronym):]
        if "".join(w[0].replace("ё", "е") for w in phrase) != acronym:
            # The preceding words might be a description followed by an
            # acronym, not a claimed definition. Let normal review decide.
            continue
        statement = [morph.parse(w)[0].normal_form for w in phrase]
        if not any(source_lemmas[i:i+len(statement)] == statement
                   for i in range(len(source_lemmas)-len(statement)+1)):
            return True
    return False


_EFFECTIVE_TIME = re.compile(
    r"\b(?:после|с\s+момента|со\s+дня|с\s+даты|по\s+получении|"
    r"при\s+получении|с\s+момента\s+получения)\b", re.I)


def unsupported_status_effective_time(text, quote):
    """A bare status prefix cannot establish its missing triggering event.

    This abstains for complete source sentences and excerpts containing an
    explicit triggering event. It is not general inference about chronology.
    """
    if not isinstance(text, str) or not isinstance(quote, str):
        return False
    cited, claimed = " ".join(quote.split()), " ".join(text.split())
    # The source fragment is a short incomplete predicate, not a full rule.
    if len(cited) > 180 or cited.endswith((".", "!", "?", ";", ":")):
        return False
    if not re.search(r"\bсчитается\b", cited, re.I):
        return False
    if _EFFECTIVE_TIME.search(cited):
        return False
    return bool(re.search(r"\bсчитается\b", claimed, re.I)
                and _EFFECTIVE_TIME.search(claimed))


PRESENCE = re.compile(
    r'(?<!не )(?<!то )\b(?:есть|имеется|имеются|наличи[еяию]|'
    r'имеет|имеют|обладает|обладают|'
    r'(?:должен|должна|должно|должны|обязан|обязана|обязано|обязаны|'
    r'необходимо|нужно)\s+иметь)\b', re.I)
ABSENCE = re.compile(r'\b(?:отсутстви[еяию]|отсутствует|отсутствуют|нет|не имеется|не имеются)\b', re.I)


def reverses_absence_condition(text, quote):
    """Veto only a close lexical reversal of an explicit absence condition.

    This is a bounded heuristic, not logical entailment. Include an affirmative
    'must have' statement of the *same absent object*; explicitly negated
    'must not have' is excluded by PRESENCE's left boundary. Mixed
    positive/negative cases, uncertain scope and weak overlap remain for review.
    No domain terms or benchmark identifiers are used.
    """
    from document_navigation import terms

    def windows(pattern, value):
        return [value[m.end():re.search(r'[.;!?]',value[m.end():]).start()+m.end()]
                if re.search(r'[.;!?]',value[m.end():]) else value[m.end():]
                for m in pattern.finditer(value)]

    negatives=list(ABSENCE.finditer(quote))
    if not negatives or not PRESENCE.search(text):return False
    # "Не установлено отсутствие ..." and nested negation are not assertions
    # of absence. Do not turn them into a deterministic veto.
    for match in negatives:
        prefix=quote[max(0,match.start()-45):match.start()]
        if re.search(r'\bне\b[^.;!?]*$',prefix):return False
    if re.search(r'\bотсутстви[еяию]\s+отсутстви[еяию]\b',quote):return False

    def related(left,right):
        a,b=terms(left[:300]),terms(right[:900])
        common=a & b
        return len(common)>=3 and len(common)>=min(len(a),len(b))*.5

    positive_sources=windows(PRESENCE,quote)
    for asserted in windows(PRESENCE,text):
        if any(related(asserted,original) for original in positive_sources):continue
        if any(related(asserted,original) for original in windows(ABSENCE,quote)):
            return True
    return False


def source_negations(quote):
    return list(dict.fromkeys(re.findall(r"\bне\s+[а-яё]+(?:ется|ются|ет|ют|ит|ят)\b",
                                        " ".join(quote.casefold().split()))))
