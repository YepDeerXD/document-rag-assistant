"""Conservative PDF footnote boundaries in unchanged extracted-text coordinates.

This read-only layer does not rewrite stored text or infer semantic applicability.
Uncertain layouts retain one unclassified span instead of silently losing text.
"""
from collections import Counter
from dataclasses import dataclass
import math
import re


@dataclass(frozen=True)
class LayoutSpan:
    start: int
    end: int
    role: str
    marker: str | None = None


@dataclass(frozen=True)
class PageLayout:
    text: str
    spans: tuple[LayoutSpan, ...]
    references: tuple[tuple[str, int, int], ...]
    status: str


def inspect_page(page) -> PageLayout:
    """Detect a terminal small-font footnote with an earlier superscript marker.

    Positions include the current transformation matrix. Visitor output must
    reproduce extract_text exactly; otherwise coordinates are not trusted.
    Every character remains in exactly one span, including headers/footnotes.
    """
    runs = []
    cursor = 0

    def visitor(text, cm, tm, font, size):
        nonlocal cursor
        start = cursor
        cursor += len(text)
        x = tm[4] * cm[0] + tm[5] * cm[2] + cm[4]
        y = tm[4] * cm[1] + tm[5] * cm[3] + cm[5]
        scale = math.hypot(cm[0], cm[1])
        runs.append((start, cursor, text, abs(size * scale), x, y))

    text = page.extract_text(visitor_text=visitor) or ''

    def unknown(reason):
        return PageLayout(text, (LayoutSpan(0, len(text), 'unclassified'),), (), reason)

    if text != ''.join(run[2] for run in runs):
        return unknown('visitor_mismatch')
    if page.get('/Rotate', 0) % 360:
        return unknown('rotated')
    weights = Counter()
    for _, _, fragment, size, _, _ in runs:
        if size > 0:
            weights[round(size, 2)] += sum(c.isalpha() for c in fragment)
    if not weights:
        return unknown('no_text_geometry')
    body_size = weights.most_common(1)[0][0]
    bottom = float(page.mediabox.bottom)
    height = float(page.mediabox.height)
    candidates = []
    for index, run in enumerate(runs):
        start, end, fragment, size, x, y = run
        marker = fragment.strip()
        if (not re.fullmatch(r'\d{1,3}', marker) or size >= body_size * .8
                or not bottom <= y <= bottom + height * .25):
            continue
        # A footnote marker must begin a line, not be an inline numeric cell.
        line_start = text.rfind('\n', 0, start) + 1
        if text[line_start:start].strip():
            continue
        tail = [r for r in runs[index + 1:] if r[2].strip()]
        if not tail or sum(c.isalpha() for r in tail for c in r[2]) < 20:
            continue
        if any(r[3] > body_size * .9 or r[5] > y + body_size * 2 for r in tail):
            continue
        refs = [r for r in runs[:index] if r[2].strip() == marker
                and 0 < r[3] < body_size * .8 and r[5] > y + body_size * 2]
        # Multiple possible anchors are ambiguous; retain the original layout.
        if len(refs) == 1:
            candidates.append((start, marker, refs[0]))
    if len(candidates) != 1:
        return unknown('ambiguous_or_no_footnote')
    start, marker, reference = candidates[0]
    return PageLayout(text, (LayoutSpan(0, start, 'body'),
                            LayoutSpan(start, len(text), 'footnote', marker)),
                      ((marker, reference[0], reference[1]),), 'verified_boundary')
