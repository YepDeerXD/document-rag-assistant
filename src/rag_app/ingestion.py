"""Bounded TXT/PDF/DOCX extraction with source locations; no OCR or external calls."""
import hashlib
from dataclasses import dataclass
from io import BytesIO
import re
from pathlib import Path
from typing import TypedDict, NotRequired
from zipfile import ZipFile

from chunker import chunk_text


class SourceChunk(TypedDict):
    doc_id: str
    chunk_id: str
    source: str
    content_hash: str
    text: str
    start_token: int
    end_token: int
    location: NotRequired[str]


class IngestionError(ValueError):
    """Safe user-facing extraction error; never includes document text."""


SUPPORTED_EXTENSIONS = {".txt", ".pdf", ".docx"}
MIB = 1024 * 1024
MAX_DOCUMENT_BYTES = 25 * MIB
MAX_PDF_PAGES = 500
# A predominantly scanned PDF should not silently become a searchable corpus
# with most of its pages missing. Limited gaps may be accepted only by a
# caller that explicitly collects the complete page-coverage report.
MAX_PARTIAL_PDF_UNINDEXED_RATIO = 0.05
MAX_EXTRACTED_CHARS = 2_000_000
MAX_TXT_CHARS = 5 * MIB
MAX_DOCX_EXPANDED_BYTES = 64 * MIB


def _size_error(max_bytes):
    limit = f"{max_bytes // MIB} МиБ" if max_bytes >= MIB and not max_bytes % MIB else f"{max_bytes} байт"
    return IngestionError(f"Файл превышает лимит размера ({limit}).")


def _read(path: Path, max_bytes: int) -> bytes:
    if max_bytes <= 0:
        raise ValueError("Лимит размера должен быть положительным.")
    with path.open("rb") as stream:
        data = stream.read(max_bytes + 1)
    if len(data) > max_bytes:
        raise _size_error(max_bytes)
    return data


def _chunks(data: bytes, units: list[tuple[str, str]], *, source: str,
            chunk_size: int, overlap: int) -> list[SourceChunk]:
    content_hash = hashlib.sha256(data).hexdigest()
    doc_id = hashlib.sha256(source.encode("utf-8")).hexdigest()
    result = []
    for location, text in units:
        if not re.search(r"\w", text, flags=re.UNICODE):
            continue
        if "\x00" in text:
            raise IngestionError("Файл содержит бинарные данные.")
        for chunk in chunk_text(text, chunk_size=chunk_size, overlap=overlap):
            # TXT keeps its existing ID algorithm and token offsets.
            locator = f":{location}" if location else ""
            item = SourceChunk(
                doc_id=doc_id, chunk_id=hashlib.sha256(
                    f"{doc_id}:{content_hash}{locator}:{chunk['start_token']}:{chunk['end_token']}".encode()
                ).hexdigest(),
                source=source, content_hash=content_hash, text=chunk["text"],
                start_token=chunk["start_token"], end_token=chunk["end_token"],
            )
            if location:
                item["location"] = location
            result.append(item)
    if not result:
        raise IngestionError("Файл не содержит текста для поиска.")
    return result


def _pdf_units(data: bytes, *, coverage: dict | None = None) -> list[tuple[str, str]]:
    from pypdf import PdfReader
    try:
        if not data.startswith(b"%PDF-"):
            raise IngestionError("Содержимое файла не соответствует PDF.")
        with PdfReader(BytesIO(data), strict=True) as reader:
            if reader.is_encrypted:
                raise IngestionError("PDF защищён паролем. Загрузите незашифрованную копию.")
            pages = len(reader.pages)
            if pages > MAX_PDF_PAGES:
                raise IngestionError(f"В PDF {pages} стр. Лимит — {MAX_PDF_PAGES}.")
            units = []
            missing = []
            total = 0
            for number, page in enumerate(reader.pages, 1):
                text = page.extract_text() or ""
                total += len(text)
                if total > MAX_EXTRACTED_CHARS:
                    raise IngestionError(f"В PDF более {MAX_EXTRACTED_CHARS:,} знаков извлечённого текста.".replace(",", " "))
                if not re.search(r"\w", text):
                    missing.append(number)
                else:
                    units.append((f"page:{number}", text))
            if missing:
                listed = ", ".join(map(str, missing[:12])) + ("…" if len(missing) > 12 else "")
                reason = (
                    f"Текст прочитан на {len(units)} из {pages} стр. Страницы без текста: {listed}. "
                    "Проверьте их. Для сканов нужен OCR или копия с текстовым слоем."
                )
                # The generic chunk extractor remains strict by default:
                # otherwise an API consumer could miss unreadable pages.
                # A product importer may opt in only with a durable coverage
                # sink, and only for a small fraction of missing pages.
                if (coverage is None or not units
                        or len(missing) / pages > MAX_PARTIAL_PDF_UNINDEXED_RATIO):
                    raise IngestionError(reason)
            if coverage is not None:
                coverage.update(total_pages=pages,
                                indexed_page_numbers=[int(location[5:]) for location, _ in units],
                                unindexed_pages=missing)
            return units
    except IngestionError:
        raise
    except Exception:
        # Parser failures are normalized here; raw messages can contain source content.
        raise IngestionError("PDF повреждён или не поддерживается.") from None


@dataclass(frozen=True)
class DocumentBlock:
    location: str
    text: str
    kind: str = "paragraph"
    level: int = 0
    table_id: int = 0
    row: int = 0
    row_count: int = 0
    table_header: str = ""
    cells: tuple[str, ...] = ()


def extract_docx_blocks(data: bytes) -> list[DocumentBlock]:
    from docx import Document
    from docx.oxml import parse_xml
    from docx.oxml.ns import qn
    from docx.table import Table
    from docx.text.paragraph import Paragraph
    from docx.text.run import Run
    try:
        with ZipFile(BytesIO(data)) as archive:
            entries = archive.infolist()
            if len(entries) > 2000 or sum(e.file_size for e in entries) > MAX_DOCX_EXPANDED_BYTES:
                raise IngestionError("DOCX превышает лимит распакованного содержимого.")
            if "word/document.xml" not in archive.namelist():
                raise IngestionError("Содержимое файла не соответствует DOCX.")
            note_parts = {
                name: archive.read(f"word/{name}s.xml")
                for name in ("footnote", "endnote")
                if f"word/{name}s.xml" in archive.namelist()
            }
        document = Document(BytesIO(data))
        units = []
        total = 0

        paragraph_tag = qn("w:p")
        table_tag = qn("w:tbl")
        content_control_tag = qn("w:sdt")
        content_tag = qn("w:sdtContent")
        run_tag = qn("w:r")
        hyperlink_tag = qn("w:hyperlink")
        textbox_tag = qn("w:txbxContent")

        def inner_blocks(element, owner):
            # python-docx iter_inner_content() skips block-level Word form
            # controls. Unwrap their content without changing document order.
            for child in element.iterchildren():
                if child.tag == paragraph_tag:
                    yield Paragraph(child, owner)
                elif child.tag == table_tag:
                    yield Table(child, owner)
                elif child.tag == content_control_tag:
                    for entry in child.iterchildren():
                        if entry.tag == content_tag:
                            yield from inner_blocks(entry, owner)

        def xml_inline_text(element):
            result = []
            for item in element.iter():
                if item.tag == qn("w:t"):
                    result.append(item.text or "")
                elif item.tag == qn("w:tab"):
                    result.append("\t")
                elif item.tag in (qn("w:br"), qn("w:cr")):
                    result.append("\n")
            return "".join(result)

        def paragraph_text(paragraph):
            # An inline content control is not included in Paragraph.text.
            # Preserve the surrounding runs and hyperlinks in their order.
            if not any(child.tag == content_control_tag for child in paragraph._p):
                return paragraph.text
            parts = []
            for child in paragraph._p.iterchildren():
                if child.tag == run_tag:
                    parts.append(Run(child, paragraph).text)
                elif child.tag in (hyperlink_tag, content_control_tag):
                    parts.append(xml_inline_text(child))
            return "".join(parts)

        def cell_text(cell, depth=0):
            if depth > 10:
                raise IngestionError("Слишком много вложенных таблиц DOCX.")
            parts = []
            for block in inner_blocks(cell._tc, cell):
                if isinstance(block, Paragraph):
                    parts.append(paragraph_text(block))
                else:
                    parts.extend(" | ".join(cell_text(c, depth + 1) for c in row.cells) for row in block.rows)
            return "\n".join(parts)

        def append_blocks(element, owner, prefix=""):
            nonlocal total
            for index, block in enumerate(inner_blocks(element, owner), 1):
                if isinstance(block, Paragraph):
                    kind, level = "paragraph", 0
                    style = block.style
                    for _ in range(12):
                        if style is None:
                            break
                        name = style.name.casefold()
                        match = re.match(r"(?:heading|заголовок)\s*([1-9])$", name)
                        if match or name in {"title", "название"}:
                            kind, level = "heading", int(match[1]) if match else 0
                            break
                        if "list" in name or "спис" in name:
                            kind = "list"
                        style = style.base_style
                    if kind == "paragraph" and block._p.pPr is not None and block._p.pPr.numPr is not None:
                        kind = "list"
                    extracted = [DocumentBlock(f"{prefix}block:{index}/paragraph",
                                               paragraph_text(block), kind, level)]
                else:
                    rows = [tuple(cell_text(c) for c in row.cells) for row in block.rows]
                    header = " | ".join(rows[0]) if rows else ""
                    extracted = [DocumentBlock(
                        f"{prefix}block:{index}/row:{n}", " | ".join(cells), "table_row",
                        table_id=index if not prefix else 0, row=n, row_count=len(rows),
                        table_header=header, cells=cells) for n, cells in enumerate(rows, 1)]
                total += sum(len(item.text) for item in extracted)
                if total > MAX_EXTRACTED_CHARS:
                    raise IngestionError(
                        f"В DOCX более {MAX_EXTRACTED_CHARS:,} знаков извлечённого текста.".replace(",", " "))
                units.extend(extracted)
                if isinstance(block, Paragraph):
                    # Text inside a Word drawing/text box is not part of
                    # Paragraph.text; index it with a separate, stable locator.
                    for box_number, text_box in enumerate(
                            (item for item in block._p.iter() if item.tag == textbox_tag), 1):
                        append_blocks(text_box, owner,
                                      f"{prefix}block:{index}/textbox:{box_number}/")

        def append_section_parts(header_parts):
            for section_number, section in enumerate(document.sections, 1):
                kinds = [
                    ("header", section.header, True),
                    ("footer", section.footer, True),
                    ("first_page_header", section.first_page_header,
                     section.different_first_page_header_footer),
                    ("first_page_footer", section.first_page_footer,
                     section.different_first_page_header_footer),
                    ("even_page_header", section.even_page_header,
                     document.settings.odd_and_even_pages_header_footer),
                    ("even_page_footer", section.even_page_footer,
                     document.settings.odd_and_even_pages_header_footer),
                ]
                for label, part, enabled in kinds:
                    if (label.endswith("header") != header_parts or not enabled
                            or part.is_linked_to_previous):
                        continue
                    append_blocks(part._element, part,
                                  f"section:{section_number}/{label}/")

        append_section_parts(True)
        append_blocks(document._element.body, document._body)
        append_section_parts(False)
        for note_type in ("footnote", "endnote"):
            references = {item.get(qn("w:id"))
                          for item in document._element.body.iter()
                          if item.tag == qn(f"w:{note_type}Reference")}
            if not references:
                continue
            payload = note_parts.get(note_type)
            if payload is None:
                raise IngestionError(f"В DOCX отсутствует содержимое {note_type}-сноски.")
            root = parse_xml(payload)
            if root.tag != qn(f"w:{note_type}s"):
                raise IngestionError("Разметка примечаний DOCX повреждена.")
            found = set()
            for note in root.iterchildren():
                if note.tag != qn(f"w:{note_type}"):
                    continue
                note_id = note.get(qn("w:id"))
                if note_id not in references:
                    continue
                found.add(note_id)
                old_count = len(units)
                append_blocks(note, document._body, f"{note_type}:{note_id}/")
                if not any(re.search(r"\w", block.text) for block in units[old_count:]):
                    raise IngestionError("Сноска DOCX не содержит извлекаемого текста.")
            if found != references:
                raise IngestionError("В DOCX есть ссылки на недоступные сноски.")
        return units
    except IngestionError:
        raise
    except Exception:
        raise IngestionError("DOCX повреждён или не поддерживается.") from None


def _docx_units(data: bytes) -> list[tuple[str, str]]:
    # Legacy extraction remains byte-for-byte compatible for existing indexes.
    return [(block.location, block.text) for block in extract_docx_blocks(data)]


def load_txt(
    path: Path, *, source: str, chunk_size: int = 512, overlap: int = 50,
    max_bytes: int = MAX_DOCUMENT_BYTES,
) -> list[SourceChunk]:
    if path.suffix.lower() != ".txt":
        raise ValueError("Поддерживаются только файлы TXT.")
    data = _read(path, max_bytes)
    text = _txt_text(data)
    if "\x00" in text:
        raise IngestionError("Файл содержит бинарные данные.")
    if not re.search(r"\w", text, flags=re.UNICODE):
        raise IngestionError("Файл не содержит слов для поиска.")
    return _chunks(data, [("", text)], source=source, chunk_size=chunk_size, overlap=overlap)


def load_document(path: Path, *, source: str, chunk_size: int = 512, overlap: int = 50,
                  max_bytes: int = MAX_DOCUMENT_BYTES) -> list[SourceChunk]:
    suffix = path.suffix.lower()
    if suffix not in SUPPORTED_EXTENSIONS:
        raise IngestionError("Поддерживаются TXT, PDF и DOCX.")
    return load_document_bytes(_read(path, max_bytes), suffix=suffix, source=source,
                               chunk_size=chunk_size, overlap=overlap, max_bytes=max_bytes)


def validate_document_bytes(data: bytes, suffix: str, max_bytes: int = MAX_DOCUMENT_BYTES) -> None:
    if max_bytes <= 0 or len(data) > max_bytes:
        raise _size_error(max_bytes)
    if suffix not in SUPPORTED_EXTENSIONS:
        raise IngestionError("Поддерживаются TXT, PDF и DOCX.")


def _txt_text(data):
    try:
        # Windows exports may contain an explicit UTF-16 LE/BE BOM. Never
        # guess a legacy codepage from arbitrary undecodable bytes.
        encoding = "utf-16" if data.startswith((b"\xff\xfe", b"\xfe\xff")) else "utf-8-sig"
        text = data.decode(encoding)
    except UnicodeDecodeError:
        raise IngestionError("TXT должен быть в кодировке UTF-8 или UTF-16 с BOM.") from None
    if len(text) > MAX_TXT_CHARS:
        raise IngestionError(f"В TXT более {MAX_TXT_CHARS:,} знаков.".replace(",", " "))
    return text


def extract_text_units(data: bytes, suffix: str, *, coverage: dict | None = None) -> list[tuple[str, str]]:
    if suffix == ".txt":
        return [("", _txt_text(data))]
    return _pdf_units(data, coverage=coverage) if suffix == ".pdf" else _docx_units(data)


def load_document_bytes(data: bytes, *, suffix: str, source: str, chunk_size: int = 512,
                        overlap: int = 50, max_bytes: int = MAX_DOCUMENT_BYTES,
                        coverage: dict | None = None) -> list[SourceChunk]:
    """Parse one immutable snapshot, shared by uploads, copies and reindexing."""
    validate_document_bytes(data, suffix, max_bytes)
    units = extract_text_units(data, suffix, coverage=coverage)
    return _chunks(data, units, source=source, chunk_size=chunk_size, overlap=overlap)


def load_directory(directory: Path) -> list[SourceChunk]:
    root = directory.resolve(strict=True)
    if not root.is_dir():
        raise ValueError("Укажите каталог с документами.")
    chunks: list[SourceChunk] = []
    for path in sorted(root.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in SUPPORTED_EXTENSIONS:
            continue
        if not path.resolve().is_relative_to(root):
            raise ValueError("Источник за пределами выбранного каталога.")
        chunks.extend(load_document(path, source=path.relative_to(root).as_posix()))
    if not chunks:
        raise ValueError("В каталоге нет поддерживаемых документов.")
    return chunks
