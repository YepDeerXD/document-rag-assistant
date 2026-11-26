"""Repair only evidenced footnote/body collisions in already retrieved PDF cards."""
from io import BytesIO
import hashlib
import re

from answering import _normalize
from pdf_context import page_key, page_passages, SENTENCES
from pdf_layout import inspect_page


def repair_layout(store, sources, cards):
    """Keep original versions and separate page citations; never write the store.

    Only a card containing BOTH the body tail and detected footnote is changed.
    Missing originals or uncertain geometry leave the existing context intact.
    """
    if not callable(getattr(store, 'original', None)):
        return sources, cards
    chunks = getattr(store, 'chunks', ())
    readers = {}
    output_sources = [dict(s) for s in sources]
    output_cards = [dict(c) for c in cards]
    by_id = {s['id']: s for s in output_sources}
    layouts = {}

    def layout(source, page):
        key = (source['doc_id'], source.get('content_hash'))
        if not key[1]:
            return None
        if key not in readers:
            from pypdf import PdfReader
            data = store.original(key[0])
            if not isinstance(data, bytes) or hashlib.sha256(data).hexdigest() != key[1]:
                readers[key] = None
            else:
                readers[key] = PdfReader(BytesIO(data))
        reader = readers[key]
        if reader is None or not 1 <= page <= len(reader.pages):
            return None
        cache_key = (*key, page)
        if cache_key not in layouts:
            layouts[cache_key] = inspect_page(reader.pages[page - 1])
        return layouts[cache_key]

    for card in output_cards:
        source = by_id[card['source_id']]
        key = page_key(source)
        if not key or card.get('context'):
            continue
        try:
            page = int(key[2][5:])
            current = layout(source, page)
            if current is None or current.status != 'verified_boundary':
                continue
            body, note = (current.text[s.start:s.end] for s in current.spans)
            body_parts = list(page_passages(body))
            if not body_parts:
                continue
            tail = body_parts[-1]
            quote = _normalize(card['quote'])
            note_start = _normalize(note)[:45]
            if (len(tail) < 25 or _normalize(tail) not in quote or not note_start
                    or note_start not in quote or len(tail) > 1400):
                continue
            # This card conflated two different text streams. Preserve the
            # footnote as its own searchable card with its own citation scope.
            note_source = dict(source, id=max(by_id) + 1, text=note)
            dependencies = []
            if not tail.rstrip().endswith(('.', '!', '?', ':', ';')):
                next_layout = layout(source, page + 1)
                peers = [r for r in chunks if page_key(r) == (*key[:2], f'page:{page + 1}')]
                if next_layout is not None and peers:
                    first_span = next_layout.spans[0]
                    parts = list(page_passages(next_layout.text[first_span.start:first_span.end]))
                    head = SENTENCES.split(parts[0], maxsplit=1)[0] if parts else ''
                    # Lowercase continuation is necessary, but ambiguity still
                    # remains possible; attach it as continuation, not a rule.
                    balanced = (head.count('«') == head.count('»')
                                and head.count('(') == head.count(')'))
                    if (balanced and re.match(r'^[а-яёa-z]', head)
                            and head.endswith(('.', '!', '?')) and len(head) <= 1400):
                        extra = {k: v for k, v in peers[0].items() if k in
                                 ('doc_id', 'content_hash', 'source', 'chunk_id', 'location')}
                        extra.update(id=note_source['id'] + 1, text=head)
                        dependencies.append((extra, dict(source_id=extra['id'], quote=head,
                                                         relation='page_continuation')))
            body_source = dict(source, id=max([*by_id, note_source['id'],
                                               *(s['id'] for s, _ in dependencies)]) + 1, text=body)
            output_sources.append(body_source)
            by_id[body_source['id']] = body_source
            card['source_id'] = body_source['id']
            card['quote'] = tail
            if dependencies:
                card['context'] = [p for _, p in dependencies]
                card['layout_continuation'] = True
            output_sources.append(note_source)
            by_id[note_source['id']] = note_source
            output_cards.append(dict(id=max(c['id'] for c in output_cards) + 1,
                                     source_id=note_source['id'], quote=note))
            for extra, _ in dependencies:
                output_sources.append(extra)
                by_id[extra['id']] = extra
        except (ValueError, OSError, KeyError, TypeError):
            # Layout is optional; damaged or incompatible originals never
            # become an excuse to fabricate a continuation.
            continue
    # A numbered leaf in an appendix needs its enclosing title. Keep this as
    # a separately addressed source, never prepend invented text to a quote.
    parents = {}
    for card in output_cards:
        if not re.match(r'^\d{1,3}\.\s', card['quote']):
            continue
        source = by_id[card['source_id']]
        key = page_key(source)
        if not key or len(card.get('context', [])) >= 3:
            continue
        try:
            parent_key = (*key[:2], int(key[2][5:]))
            if parent_key not in parents:
                parents[parent_key] = None
                for page in range(parent_key[2], max(0, parent_key[2] - 20), -1):
                    candidate = layout(source, page)
                    if candidate is None:
                        break
                    match = re.search(r'^Приложение\s+\d+\b', candidate.text, re.M | re.I)
                    if not match:
                        continue
                    end = re.search(r'^\d{1,3}[.)]\s', candidate.text[match.end():], re.M)
                    if end is None:
                        break
                    title = candidate.text[match.start():match.end() + end.start()].strip()
                    peers = [r for r in chunks if page_key(r) == (*key[:2], f'page:{page}')]
                    if peers and 20 <= len(title) <= 1000:
                        parent = {k: v for k, v in peers[0].items() if k in
                                  ('doc_id', 'content_hash', 'source', 'chunk_id', 'location')}
                        parent.update(id=max(by_id) + 1, text=title)
                        output_sources.append(parent)
                        by_id[parent['id']] = parent
                        parents[parent_key] = parent
                    break
            parent = parents[parent_key]
            if parent is not None and _normalize(parent['text']) not in _normalize(card['quote']):
                card['context'] = [*card.get('context', []), dict(source_id=parent['id'],
                                    quote=parent['text'], relation='enclosing_appendix')]
                card['layout_context'] = True
        except (ValueError, OSError, KeyError, TypeError):
            continue
    return output_sources, output_cards
