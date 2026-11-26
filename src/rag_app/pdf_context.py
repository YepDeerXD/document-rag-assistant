"""Recover page-local PDF passages without changing persisted chunks."""
from collections import defaultdict
import re


PAGE = re.compile(r"page:\d+")
ITEM = re.compile(r"^(?:[•·▪●*–-]\s+|\(?\d{1,3}[.)]\s+|\(?[a-zа-яё]\)\s+)", re.I)
HEADING = re.compile(r"^(?:\d+(?:\.\d+)+\.\s+|(?:section|criterion|chapter)\s+\d+\b)", re.I)
TABLE = re.compile(r"^(?:table|таблица)\s+\d", re.I)
WIDE_GAP = re.compile(r"(?<=\S) {3,}(?=\S)")
SENTENCES = re.compile(r"(?<=[.!?])\s+(?=[A-ZА-ЯЁ])")
INLINE_LETTER = re.compile(r"(?<!\S)(?:([a-z])\.\s+(?=[A-ZА-ЯЁ])|([a-zа-яё])\)\s+)", re.I)
MAX_PASSAGE_CHARS = 1100
MAX_REGION_CHARS = 12000
SHORTLIST_LIMIT = 36
LETTER_CONDITION = re.compile(r"^\(?([a-zа-яё])\)\s+", re.I)
LETTER_GROUP_LIMIT = 2300
LETTER_RU = 'абвгдеёжзийклмнопрстуфхцчшщъыьэюя'
LETTER_EN = 'abcdefghijklmnopqrstuvwxyz'
BULLET_CONDITION = re.compile(r"^[•·▪●*–-]\s+")
BULLET_GROUP_LIMIT = 1450
DECIMAL_CHILD = re.compile(r"^(\d{1,2}\.\d{1,2})\.(\d{1,2})\.\s+")
DECIMAL_OTHER = re.compile(r"^\d{1,2}(?:\.\d{1,2}){1,3}\.\s+")
DECIMAL_GROUP_LIMIT = 1450
NUMBERED_PROVISION = re.compile(r"^\d{1,2}(?:\.\d{1,2}){1,3}\.\s+")


def page_key(row):
    location = row.get("location", "")
    if not PAGE.fullmatch(location):
        return None
    return row["doc_id"], row.get("content_hash"), location


def span(row):
    refs = row.get("segments") or []
    if len(refs) != 1 or row.get("context_segments"):
        return None
    ref = refs[0]
    if not isinstance(ref, dict):
        return None
    start, end = ref.get("start_char"), ref.get("end_char")
    if (not isinstance(start, int) or isinstance(start, bool)
            or not isinstance(end, int) or isinstance(end, bool)
            or start < 0 or end < start
            or ref.get("location") != row.get("location")
            or not isinstance(row.get("text"), str)
            or end - start != len(row["text"])):
        return None
    return start, end


def adjacent_pages(results, chunks):
    """Offer neighboring pages from two anchors, keeping separate citations."""
    selected = dict.fromkeys(key for row in results if (key := page_key(row)))
    wanted = set()
    for doc_id, version, location in list(selected)[:2]:
        number = int(location.split(":")[1])
        wanted.update((doc_id, version, f"page:{neighbor}") for neighbor in (number - 1, number + 1))
    wanted.difference_update(selected)
    neighbors = []
    for row in chunks or ():
        if (key := page_key(row)) in wanted:
            neighbors.append(row)
            wanted.remove(key)
    return [*results, *neighbors]


def same_page_siblings(results, chunks, *, max_added=8):
    """Offer distinct physical PDF spans on retrieved pages for later ranking.

    This is source-identity expansion, not a statement that another span is
    relevant to the question. Keep citations and original chunk IDs separate.
    """
    def verified_key(row):
        try:
            key = page_key(row)
            return (key, row.get("source")) if key and span(row) else None
        except (KeyError, IndexError, TypeError, ValueError):
            return None

    anchors = {key for row in results if (key := verified_key(row))}
    selected = {row.get("chunk_id") for row in results}
    added = []
    if not anchors or not chunks:
        return list(results)
    for row in chunks:
        if len(added) >= max_added:
            break
        if (row.get("chunk_id") in selected
                or verified_key(row) not in anchors):
            continue
        selected.add(row["chunk_id"])
        added.append(row)
    return [*results, *added]


def page_regions(results, chunks):
    """Join only neighboring spans that agree on the source version, page and overlap."""
    wanted = {key for row in results if (key := page_key(row))}
    pages = defaultdict(list)
    if not wanted:
        return {}
    for row in chunks or ():
        key = page_key(row)
        if key in wanted and (bounds := span(row)):
            pages[key].append((*bounds, row))
    regions = {}
    for entries in pages.values():
        start, end, text, ids = 0, 0, "", []
        for left, right, row in sorted(entries, key=lambda item: (item[0], item[1])):
            overlap = end - left
            if (ids and right - start <= MAX_REGION_CHARS and 0 <= overlap <= len(row["text"])
                    and text[left-start:end-start] == row["text"][:overlap]):
                text += row["text"][overlap:]
                end = right
                ids.append(row["chunk_id"])
            else:
                for item in ids:
                    regions[item] = (text, ids)
                start, end, text, ids = left, right, row["text"], [row["chunk_id"]]
        for item in ids:
            regions[item] = (text, ids)
    return regions


def parenthesis_depth(text):
    depth = 0
    for char in text:
        if char == '(':
            depth += 1
        elif char == ')':
            depth = max(0, depth - 1)
    return depth


def prose_blocks(text):
    pending, in_table = [], False
    for raw in text.splitlines():
        line = raw.strip()
        # Some PDF producers encode almost every inter-word space as a tab.
        # Treat only dense alphabetic prose as text; sparse tabs, numeric cells
        # and explicitly headed tables retain their row boundaries.
        words = raw.split()
        if (not in_table and len(words) >= 8 and raw.count("\t") >= len(words) - 2
                and sum(bool(re.fullmatch(r"[^\W\d_]+[.,;:!?()«»—–-]*", word))
                        for word in words) >= len(words) * .85):
            raw = re.sub(r"[ \t]+", " ", raw)
            line = raw.strip()
        if not line or HEADING.match(line):
            if pending:
                yield " ".join(pending)
                pending = []
            in_table = False
        if not line:
            continue
        if HEADING.match(line):
            # Long decimal-numbered provisions often begin with a wrapped
            # sentence on the same line as the number.
            if re.match(r"^\d+(?:\.\d+)+\.\s+", line) and len(line.split()) >= 7 and not line.endswith((".", "!", "?")):
                pending.append(line)
            else:
                yield line
            continue
        if TABLE.match(line):
            if pending:
                yield " ".join(pending)
                pending = []
            in_table = True
        # Keep tabular lines separate. Flattening cells can bind values to the wrong row.
        # Justified PDF prose can have wide gaps inside parenthesized references.
        # Such a gap is not a column separator in the absence of a table header.
        if in_table or "\t" in raw or any(
            line.count("(", 0, gap.start()) <= line.count(")", 0, gap.start())
            for gap in WIDE_GAP.finditer(line)
        ):
            if pending:
                yield " ".join(pending)
                pending = []
            yield line
            continue
        letter_item = re.match(r'^\(?[a-zа-яё]\)\s+', line, re.I)
        nested_letter = letter_item and parenthesis_depth(' '.join(pending)) > 0
        if pending and ((ITEM.match(line) and not nested_letter) or line.isdecimal()):
            yield " ".join(pending)
            pending = []
        if not line.isdecimal():
            pending.append(line)
    if pending:
        yield " ".join(pending)


def sentence_windows(block):
    """Keep short blocks intact and allow neighboring sentences to share a card."""
    if len(block) <= MAX_PASSAGE_CHARS:
        yield block
        return
    sentences = SENTENCES.split(block)
    window = []
    for sentence in sentences:
        if len(sentence) > MAX_PASSAGE_CHARS:
            if window:
                yield " ".join(window)
                window = []
            # A long legal sentence is still evidence. Preserve every word in
            # bounded verbatim slices rather than silently dropping it. These
            # slices are addresses; norm assembly must restore their context.
            remaining = sentence
            while len(remaining) > MAX_PASSAGE_CHARS:
                cut = remaining.rfind(" ", MAX_PASSAGE_CHARS // 2, MAX_PASSAGE_CHARS + 1)
                if cut < 1:
                    cut = MAX_PASSAGE_CHARS
                yield remaining[:cut]
                remaining = remaining[cut:].lstrip()
            if remaining:
                yield remaining
            continue
        if window and len(" ".join((*window, sentence))) > MAX_PASSAGE_CHARS:
            yield " ".join(window)
            last = window[-1]
            window = [last] if len(last) + len(sentence) + 1 <= MAX_PASSAGE_CHARS else []
        window.append(sentence)
    if window:
        yield " ".join(window)


def page_passages(text):
    for block in prose_blocks(text):
        markers = [match for match in INLINE_LETTER.finditer(block)
                   if parenthesis_depth(block[:match.start()]) == 0]
        alphabet = "абвгдеёжзийклмнопрстуфхцчшщъыьэюя"
        def consecutive(left, right):
            a, b = (left[1] or left[2]).casefold(), (right[1] or right[2]).casefold()
            return (a in alphabet and b in alphabet and alphabet.index(b) == alphabet.index(a) + 1
                    or a.isascii() and b.isascii() and ord(b) == ord(a) + 1)
        boundaries = [right.start() for left, right in zip(markers, markers[1:])
                      if consecutive(left, right)]
        for start, end in zip([0, *boundaries], [*boundaries, len(block)]):
            yield from sentence_windows(block[start:end].strip())


def complete_lettered_rule_passages(text):
    """Keep a short PDF governing clause and its full lettered condition list.

    Operates on one already verified PDF page only. Incomplete, nonconsecutive,
    or oversized lists are returned in their original independent passages;
    never attach just the first condition or combine different pages.
    """
    passages = list(page_passages(text))
    index = 0
    while index < len(passages):
        head = passages[index]
        if head.rstrip().endswith(':') and index + 2 < len(passages):
            first = LETTER_CONDITION.match(passages[index + 1])
            if first and first[1].casefold() in ('а', 'a'):
                alphabet = LETTER_RU if first[1].casefold() == 'а' else LETTER_EN
                end, expected = index + 1, 0
                while end < len(passages) and expected < len(alphabet):
                    marker = LETTER_CONDITION.match(passages[end])
                    if not marker or marker[1].casefold() != alphabet[expected]:
                        break
                    end += 1
                    expected += 1
                # A longer or interrupted list is not a complete common rule.
                more_lettered = (end < len(passages)
                                 and LETTER_CONDITION.match(passages[end]) is not None)
                group = passages[index:end]
                # The last entry must finish on this page; otherwise the next
                # page could contain further siblings or a split condition.
                # A following ordinary passage proves a same-page boundary.
                complete_on_page = (end < len(passages)
                                    and group[-1].rstrip().endswith(('.', ';', '!', '?')))
                if (2 <= expected <= 6 and complete_on_page and not more_lettered
                        and sum(len(item) + 1 for item in group) <= LETTER_GROUP_LIMIT):
                    yield '\n'.join(group)
                    index = end
                    continue
        yield head
        index += 1


def complete_bulleted_rule_passages(text):
    """Keep a same-page complete hyphen/bullet list with its governing clause.

    Reuses the lettered grouping pass. A list that might continue on the next
    page or is too long remains unmerged, preserving citation ownership and
    preventing a truncated list from masquerading as a complete rule.
    """
    passages = list(complete_lettered_rule_passages(text))
    index = 0
    while index < len(passages):
        head = passages[index]
        if head.rstrip().endswith(':') and index + 2 < len(passages):
            end = index + 1
            while end < len(passages) and BULLET_CONDITION.match(passages[end]):
                end += 1
            group = passages[index:end]
            boundary = end < len(passages) and not BULLET_CONDITION.match(passages[end])
            finished = (len(group) >= 3 and group[-1].rstrip().endswith(('.', '!', '?')))
            length = sum(len(part) + 1 for part in group)
            if boundary and finished and len(group) <= 9 and length <= BULLET_GROUP_LIMIT:
                yield '\n'.join(group)
                index = end
                continue
        yield head
        index += 1


def complete_decimal_rule_passages(text):
    """One finished, consecutive same-page decimal child list and its heading.

    This only offers an extra retrieval candidate. It does not declare that
    the items answer a particular question and never removes ordinary card
    candidates. A missing child, missing next provision, incomplete last item
    or overlong proof fails closed instead of pretending list completeness.
    """
    items = list(page_passages(text))
    for index, block in enumerate(items):
        if not block.rstrip().endswith(':') or index + 4 >= len(items):
            continue
        heading = SENTENCES.split(block)[-1].strip()
        if not heading.endswith(':') or len(heading) > 220:
            continue
        first = DECIMAL_CHILD.match(items[index + 1])
        if not first or int(first[2]) != 1:
            continue
        prefix = first[1]
        end, next_number, groups = index + 1, 1, []
        while end < len(items):
            value = items[end]
            item = DECIMAL_CHILD.match(value)
            if item:
                if item[1] != prefix or int(item[2]) != next_number:
                    break
                groups.append(value)
                next_number += 1
            elif DECIMAL_OTHER.match(value) or not groups:
                break
            else:
                # A wrapped numbered item can have one or more plain lines.
                groups[-1] += ' ' + value
            end += 1
        if len(groups) < 3 or end >= len(items) or not groups[-1].endswith('.'):
            continue
        # A next independent provision must be visibly present on the same
        # physical page; a possible child continuation cannot prove closure.
        if (not DECIMAL_OTHER.match(items[end])
                or items[end].startswith(prefix + '.')):
            continue
        combined = heading + '\n' + '\n'.join(groups)
        if len(combined) <= DECIMAL_GROUP_LIMIT:
            yield combined


def complete_cross_page_decimal_rule_passages(left_text, right_text):
    """Verify decimal children continuing onto the immediately next PDF page.

    Return separate page-local quotation strings. The caller must check same
    document/revision and strictly adjacent physical page indices. A dangling
    page, skipped item or unrelated governing provision fails closed.
    """
    left, right = list(page_passages(left_text)), list(page_passages(right_text))
    if not left or len(right) < 2:
        return
    for index, head in enumerate(left):
        governing = re.match(r"^(\d{1,2}\.\d{1,2})\.\s+", head)
        if not governing or not head.rstrip().endswith(":"):
            continue
        prefix = governing[1]
        children, next_number, invalid = [], 1, False
        for passage in left[index + 1:]:
            child = DECIMAL_CHILD.match(passage)
            if child:
                if child[1] != prefix or int(child[2]) != next_number:
                    invalid = True
                    break
                children.append(passage)
                next_number += 1
            elif DECIMAL_OTHER.match(passage) or not children:
                invalid = True
                break
            else:
                # Nested lettered items and word-wrapped PDF prose belong to
                # the immediately preceding child, never a fabricated child.
                children[-1] += " " + passage
        if (invalid or len(children) < 3
                or not children[-1].rstrip().endswith(";")):
            continue
        first = DECIMAL_CHILD.match(right[0])
        if (not first or first[1] != prefix
                or int(first[2]) != next_number):
            continue
        continuation, end = [], 0
        while end < len(right):
            passage = right[end]
            child = DECIMAL_CHILD.match(passage)
            if child:
                if child[1] != prefix or int(child[2]) != next_number:
                    break
                continuation.append(passage)
                next_number += 1
            elif DECIMAL_OTHER.match(passage) or not continuation:
                break
            else:
                continuation[-1] += " " + passage
            end += 1
        if (not continuation or end >= len(right)
                or not DECIMAL_OTHER.match(right[end])
                or right[end].startswith(prefix + ".")
                or not continuation[-1].rstrip().endswith(".")):
            continue
        first_quote = head + "\n" + "\n".join(children)
        second_quote = "\n".join(continuation)
        if len(first_quote) <= 2300 and len(second_quote) <= 1200:
            yield first_quote, second_quote


def complete_wrapped_numbered_provisions(text):
    """Reunite an incomplete numbered rule with its same-page continuation.

    Ordinary PDF layout can split 'X is considered delivered' from the
    following 'after confirmation'. The first half cannot prove the event.
    Accept only a visible next independent provision after a completed
    sentence; never infer across an absent page or attach a new rule.
    """
    pieces = list(page_passages(text))
    for index, head in enumerate(pieces):
        if (not NUMBERED_PROVISION.match(head)
                or head.rstrip().endswith(('.', '!', '?'))):
            continue
        end, combined = index + 1, head
        while end < len(pieces) and not NUMBERED_PROVISION.match(pieces[end]):
            candidate = pieces[end].strip()
            if not candidate or len(combined) + len(candidate) + 1 > MAX_PASSAGE_CHARS:
                break
            if end == index + 1 and not re.match(r"^[а-яёa-z]", candidate):
                # A capitalized independent sentence is not proof that it
                # continues the previous unfinished provision. Fail closed
                # rather than attach another actor's rule.
                break
            combined += ' ' + candidate
            end += 1
            if combined.rstrip().endswith(('.', '!', '?')):
                break
        if (end > index + 1 and end < len(pieces)
                and NUMBERED_PROVISION.match(pieces[end])
                and combined.rstrip().endswith(('.', '!', '?'))):
            yield combined


def shortlist_pdf(cards, sources, question, embedding, *, preferred_pages=None):
    """Use the cached multilingual embedder to limit PDF cross-encoder pairs."""
    candidates = [card for card in cards if page_key(sources[card["source_id"] - 1])]
    if len(candidates) <= SHORTLIST_LIMIT:
        return cards

    import numpy as np

    vectors = np.asarray(embedding.encode(
        [f"query: {question}", *(f"passage: {card.get('rank_text',card['quote'])}" for card in candidates)],
        normalize_embeddings=True, convert_to_numpy=True))
    if vectors.ndim != 2 or len(vectors) != len(candidates) + 1 or not np.isfinite(vectors).all():
        return cards
    ranked = np.argsort(-(vectors[1:] @ vectors[0]), kind="stable")
    # Retain the best card from every retrieved page before filling the budget.
    reserved = {}
    for index in ranked:
        card = candidates[index]
        key = page_key(sources[card["source_id"] - 1])
        if preferred_pages is None or key in preferred_pages:
            reserved.setdefault(key, card["id"])
    selected = set(reserved.values())
    for index in ranked:
        if len(selected) >= SHORTLIST_LIMIT:
            break
        selected.add(candidates[index]["id"])
    return [card for card in cards if card["id"] in selected or not page_key(sources[card["source_id"] - 1])]
