"""Structure-preserving chunks bounded by the actual embedding input tokens."""
from dataclasses import dataclass
import hashlib
import json
import re
from pathlib import Path
from typing import Protocol

from ingestion import MAX_DOCUMENT_BYTES, DocumentBlock, IngestionError, _read, extract_docx_blocks, extract_text_units


class TokenCounter(Protocol):
    identity: str
    max_length: int

    def count(self, text: str) -> int: ...


class EmbeddingTokenCounter:
    def __init__(self, embedding):
        self.tokenizer = embedding.tokenizer
        self.max_length = int(embedding.max_seq_length)
        backend = json.loads(self.tokenizer.backend_tokenizer.to_str())
        # SentenceTransformer mutates padding/truncation during encode. These are
        # call settings, not tokenizer vocabulary/normalization compatibility.
        backend.pop("padding", None)
        backend.pop("truncation", None)
        digest = hashlib.sha256(json.dumps(backend, sort_keys=True).encode()).hexdigest()
        self.identity = f"{type(self.tokenizer).__name__}:sha256:{digest}"

    def count(self, text: str) -> int:
        return len(self.tokenizer.encode("passage: " + text, add_special_tokens=True, truncation=False, verbose=False))


@dataclass(frozen=True)
class ChunkingConfig:
    max_tokens: int = 320
    overlap_tokens: int = 32
    version: str = "docx-structure-v1"


MULTIFORMAT_CONFIG = ChunkingConfig(version="multiformat-structure-v2")
SECTION_CONFIG = ChunkingConfig(version="multiformat-sections-v3")
EVIDENCE_CONFIG = ChunkingConfig(version="multiformat-evidence-v4")
MARKDOWN_BLOCK = re.compile(r"(?m)(^[ \t]*#{1,6}[ \t]+[^\r\n]+(?=\r?$))|\r?\n[^\S\r\n]*\r?\n")
MARKDOWN_TITLE = re.compile(r"^(#{1,6})\s+(.+?)\s*#*$")


def structured_text_chunks(data: bytes, *, suffix: str, source: str, counter: TokenCounter,
                           config: ChunkingConfig = MULTIFORMAT_CONFIG,
                           coverage: dict | None = None) -> list[dict]:
    """Keep TXT paragraph and PDF page offsets in the extracted source coordinates."""
    content_hash = hashlib.sha256(data).hexdigest()
    chunks = []
    for location, text in extract_text_units(data, suffix, coverage=coverage):
        if "\x00" in text:
            raise IngestionError("Файл содержит бинарные данные.")
        if not re.search(r"\w", text):
            continue
        if suffix == ".pdf":
            # A new group per page prevents context from leaking across page citations.
            blocks = [DocumentBlock(location, text)]
        else:
            with_headings = config in (SECTION_CONFIG, EVIDENCE_CONFIG)
            paragraphs = MARKDOWN_BLOCK.split(text) if with_headings else re.split(r"\r?\n[^\S\r\n]*\r?\n", text)
            blocks = []
            for index, paragraph in enumerate(paragraphs, 1):
                if not paragraph or not paragraph.strip():
                    continue
                location = f"text:paragraph:{index}"
                heading = MARKDOWN_TITLE.fullmatch(paragraph.strip()) if with_headings else None
                blocks.append(DocumentBlock(location, paragraph, "heading", len(heading[1])) if heading
                              else DocumentBlock(location, paragraph))
        chunks.extend(structured_chunks(blocks, source=source, content_hash=content_hash,
                                        counter=counter, config=config))
    if not chunks:
        raise IngestionError("Файл не содержит текста для поиска.")
    return chunks


def _prefix_end(text, start, prefix, limit, counter, *, bounded=False):
    """Bound by measured tokens, slicing Unicode code points rather than decoded BPE."""
    low, high = start, len(text)
    if bounded:
        # Probe nearby first so each window of a long page does not tokenize its entire tail.
        span = limit
        high = min(start + span, len(text))
        while high < len(text) and counter.count(prefix + text[start:high]) <= limit:
            low = high
            span *= 2
            high = min(start + span, len(text))
    while low < high:
        middle = (low + high + 1) // 2
        if counter.count(prefix + text[start:middle]) <= limit:
            low = middle
        else:
            high = middle - 1
    if low < len(text):
        boundary = text.rfind(" ", start + max(1, (low - start) // 2), low)
        if boundary > start:
            low = boundary
    while low > start and counter.count(prefix + text[start:low]) > limit:
        low -= 1
    return low


def _context_parts(blocks, counter, limit):
    chosen = []
    for block in reversed(blocks):
        candidate = [block] + [item[0] for item in chosen]
        if counter.count("\n".join(b.text for b in candidate)) <= limit:
            chosen.insert(0, (block, 0, len(block.text)))
        elif not chosen:
            end = _prefix_end(block.text, 0, "", limit, counter)
            if end:
                chosen.append((block, 0, end))
    return chosen


def structured_chunks(blocks: list[DocumentBlock], *, source: str, content_hash: str,
                      counter: TokenCounter, config: ChunkingConfig = ChunkingConfig()) -> list[dict]:
    if not 32 <= config.max_tokens <= counter.max_length:
        raise ValueError("Размер чанка должен быть от 32 до реального лимита embedding-модели.")
    if not 0 <= config.overlap_tokens < config.max_tokens // 2:
        raise ValueError("Перекрытие должно быть меньше половины размера чанка.")
    doc_id = hashlib.sha256(source.encode()).hexdigest()
    chunks, headings, pending, context = [], [], [], []
    section_policy = config.version in {SECTION_CONFIG.version, EVIDENCE_CONFIG.version}
    bounded = section_policy or config.version == MULTIFORMAT_CONFIG.version

    def joined(parts):
        return "\n".join(b.text[start:end] for b, start, end in parts)

    def flush():
        nonlocal pending
        if not pending:
            return
        text = joined(context + pending)
        token_count = counter.count(text)
        if token_count > config.max_tokens:
            raise RuntimeError("Превышен токенный бюджет структурного чанка.")
        def refs(parts):
            rows = [dict(location=b.location, start_char=start, end_char=end) for b, start, end in parts]
            if config.version == EVIDENCE_CONFIG.version:
                for row, (block, _, _) in zip(rows, parts):
                    row["kind"] = block.kind
            return rows
        segments, context_segments = refs(pending), refs(context)
        identity = json.dumps(dict(version=config.version, max_tokens=config.max_tokens,
                                   overlap=config.overlap_tokens, tokenizer=counter.identity,
                                   segments=segments, context=context_segments), sort_keys=True)
        locations = [item["location"] for item in segments]
        chunks.append(dict(doc_id=doc_id, chunk_id=hashlib.sha256(
            f"{doc_id}:{content_hash}:{identity}".encode()).hexdigest(), source=source,
            content_hash=content_hash, text=text, location=locations[0] if len(set(locations)) == 1
            else f"{locations[0]} … {locations[-1]}", segments=segments,
            context_segments=context_segments, token_count=token_count,
            tokenizer=counter.identity, chunking_version=config.version,
            start_token=0, end_token=token_count, offset_unit="chunk_model_input_tokens"))
        if section_policy:
            chunks[-1]["section_path"] = [dict(location=heading.location, level=heading.level,
                title=heading.text.strip()[:200]) for heading in headings]
        pending = []

    last_table = 0
    for block in blocks:
        if not block.text.strip():
            continue
        if block.kind == "heading":
            flush()
            headings = [h for h in headings if h.level < block.level] + [block]
            context = _context_parts(headings, counter, config.max_tokens // 3)
            last_table = 0
            continue
        table_id = block.table_id if block.kind == "table_row" else 0
        first_row = bool(table_id and block.row == 1 and block.row_count > 1)
        if table_id != last_table:
            flush()
            extra = []
            if table_id and not (section_policy and first_row):
                extra = [DocumentBlock(f"block:{table_id}/row:1", block.table_header)]
            context = _context_parts(headings + extra, counter, config.max_tokens // 3)
            last_table = table_id
        if first_row and not section_policy:
            continue  # copied as table context for every subsequent row chunk
        start = 0
        while start < len(block.text):
            prefix = joined(context)
            if prefix:
                prefix += "\n"
            end = _prefix_end(block.text, start, prefix, config.max_tokens, counter,
                              bounded=bounded)
            if end <= start:
                raise ValueError("Токенный бюджет слишком мал для текста и заголовка.")
            part = (block, start, end)
            if pending and counter.count(joined(context + pending + [part])) > config.max_tokens:
                flush()
            pending.append(part)
            if end == len(block.text):
                break
            flush()
            next_start = end
            # Copy a bounded suffix; always make forward progress.
            if config.overlap_tokens:
                candidate = max(start + 1, end - 256)
                while candidate < end and counter.count(block.text[candidate:end]) > config.overlap_tokens:
                    candidate += 1
                boundary = block.text.find(" ", candidate, end)
                next_start = boundary + 1 if boundary >= 0 else (
                    candidate if bounded else end)
            start = max(start + 1, next_start)
        if first_row and section_policy:
            # An unmarked first row can contain actual data. Index it in full
            # before also reusing its short prefix to orient later rows.
            flush()
            header = DocumentBlock(block.location, block.table_header)
            context = _context_parts(headings + [header], counter, config.max_tokens // 3)
    flush()
    if not chunks and headings:
        # Heading-only documents still have searchable content and original locations.
        body = [DocumentBlock(h.location, h.text) for h in blocks if h.kind == "heading"]
        return structured_chunks(body, source=source, content_hash=content_hash, counter=counter, config=config)
    if not chunks:
        raise IngestionError("DOCX не содержит текста для поиска.")
    return chunks


def load_structured_docx(path: Path, *, source: str, counter: TokenCounter,
                         config: ChunkingConfig = ChunkingConfig()) -> list[dict]:
    if path.suffix.lower() != ".docx":
        raise ValueError("Структурный эксперимент поддерживает только DOCX.")
    data = _read(path, MAX_DOCUMENT_BYTES)
    return structured_chunks(extract_docx_blocks(data), source=source,
                             content_hash=hashlib.sha256(data).hexdigest(), counter=counter, config=config)
