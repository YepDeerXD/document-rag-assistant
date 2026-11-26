"""Single-process local knowledge base: SQLite authority, recoverable Qdrant index."""
from datetime import datetime, timezone
import json
import logging
from pathlib import Path
from storage_invariants import valid_original_filename
import sqlite3
import uuid

import numpy as np
from qdrant_client import QdrantClient, models

from ingestion import MAX_DOCUMENT_BYTES, _read, validate_document_bytes
from index_strategy import describe, strategy_name, parse
from local_search import LocalSearch
from retrieval import build_bm25_index

LOGGER = logging.getLogger(__name__)


class IndexSyncError(RuntimeError):
    """Canonical change committed; reopen/recover before searching or mutating."""


class DocumentStore(LocalSearch):
    collection = "document_chunks_v1"

    def __init__(self, directory: Path, embedding, *, model_id: str, reranker=None,
                 strategy: str | None = None, token_counter=None):
        root = Path(directory)
        root.mkdir(parents=True, exist_ok=True)
        db_path = root / "documents.sqlite3"
        existed = db_path.exists()
        if not db_path.exists() and any(root.iterdir()):
            raise ValueError("Нужен пустой каталог или существующая база DocumentStore.")
        self.embedding, self.reranker = embedding, reranker
        self.section_cache = {}
        self.root, self.token_counter = root, token_counter
        self._ready = False
        self.client = None
        self.db = sqlite3.connect(db_path, timeout=0)
        self.db.row_factory = sqlite3.Row
        try:
            self.db.execute("PRAGMA synchronous=FULL")
            # Retain a single-owner SQLite lock for this session, before Qdrant opens.
            # This also rejects a concurrent opener before Qdrant allocates its lock file.
            self.db.execute("PRAGMA locking_mode=EXCLUSIVE")
            self.db.execute("BEGIN EXCLUSIVE")
            if existed:
                tables = {r[0] for r in self.db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
                if not {"config", "documents"}.issubset(tables):
                    raise ValueError("Неизвестная или повреждённая база; автоматическая миграция запрещена.")
                saved = dict(self.db.execute("SELECT key, value FROM config"))
                if not {"schema", "model_id", "chunking", "dimension", "revision", "indexed_revision"}.issubset(saved):
                    raise ValueError("Метаданные базы повреждены.")
            with self.db:
                self.db.execute("CREATE TABLE IF NOT EXISTS config (key TEXT PRIMARY KEY, value TEXT NOT NULL)")
                self.db.execute("""CREATE TABLE IF NOT EXISTS documents (
                    doc_id TEXT PRIMARY KEY, source_key TEXT UNIQUE NOT NULL,
                    content_hash TEXT UNIQUE NOT NULL, record TEXT NOT NULL,
                    chunks TEXT NOT NULL, vectors TEXT NOT NULL)""")
                config = dict(self.db.execute("SELECT key, value FROM config"))
                if not config:
                    policy = describe(strategy or "legacy", token_counter)
                    self.db.executemany("INSERT INTO config VALUES (?, ?)", [
                        ("schema", "2"), ("model_id", model_id), ("revision", "0"),
                        ("indexed_revision", "-1"), ("dimension", "0"),
                        ("chunking", policy),
                    ])
                    self.db.execute("CREATE TABLE originals (doc_id TEXT PRIMARY KEY, data BLOB NOT NULL)")
                else:
                    if config.get("schema") not in {"1", "2"} or config.get("model_id") != model_id:
                        raise ValueError("Несовместимая схема или модель.")
                    name = strategy_name(config["chunking"])
                    if strategy is not None and name != strategy:
                        raise ValueError("Нельзя менять разбиение существующей базы; создайте отдельную копию.")
                    if token_counter is not None and describe(name, token_counter) != config["chunking"]:
                        raise ValueError("Настройки tokenizer не совпадают с базой.")
                    if config["schema"] == "2" and not self.db.execute(
                        "SELECT 1 FROM sqlite_master WHERE type='table' AND name='originals'"
                    ).fetchone():
                        raise ValueError("Таблица исходных документов отсутствует.")
            self.strategy = strategy_name(self._config()["chunking"])
            # Qdrant owns the inter-process lock before any document mutations.
            self.client = QdrantClient(path=str(root / "qdrant"))
            self.recover()
        except Exception:
            self.close()
            raise

    def close(self) -> None:
        self._ready = False
        if self.client is not None:
            self.client.close()
        self.db.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

    def _config(self) -> dict:
        return dict(self.db.execute("SELECT key, value FROM config"))

    def _require_ready(self) -> None:
        if not self._ready:
            raise IndexSyncError("Индекс не синхронизирован; вызовите recover() или откройте базу заново.")

    def list_documents(self) -> list[dict]:
        return [json.loads(row[0]) for row in self.db.execute(
            "SELECT record FROM documents ORDER BY source_key",
        )]

    def _row(self, doc_id: str):
        row = self.db.execute("SELECT * FROM documents WHERE doc_id=?", (doc_id,)).fetchone()
        if row is None:
            raise ValueError("Документ с таким ID не найден.")
        return row

    def add(self, path: Path, *, source: str | None = None) -> dict:
        return self._save(Path(path), source=source, doc_id=None)

    def replace(self, doc_id: str, path: Path) -> dict:
        self._require_ready()
        record = json.loads(self._row(doc_id)["record"])
        return self._save(Path(path), source=record["source"], doc_id=doc_id)

    def _save(self, path: Path, *, source: str | None, doc_id: str | None,
              data: bytes | None = None, imported: dict | None = None) -> dict:
        self._require_ready()
        source = source if source is not None else path.name
        if not source.strip() or len(source) > 1024 or any(ord(c) < 32 for c in source):
            raise ValueError("Некорректное название источника.")
        data = _read(path, MAX_DOCUMENT_BYTES) if data is None else data
        validate_document_bytes(data, path.suffix.lower())
        if self.strategy != "legacy" and self.token_counter is None:
            from structured_chunker import EmbeddingTokenCounter
            self.token_counter = EmbeddingTokenCounter(self.embedding)
        pdf_coverage = {} if path.suffix.lower() == ".pdf" else None
        chunks = parse(data, suffix=path.suffix.lower(), source=source,
                       policy=self._config()["chunking"], counter=self.token_counter,
                       coverage=pdf_coverage)
        content_hash = chunks[0]["content_hash"]
        duplicate = self.db.execute(
            "SELECT doc_id, record FROM documents WHERE content_hash=?", (content_hash,),
        ).fetchone()
        if duplicate:
            if doc_id is not None and duplicate["doc_id"] != doc_id:
                raise ValueError("Такое содержимое уже принадлежит другому документу.")
            return json.loads(duplicate["record"])
        old = imported or (json.loads(self._row(doc_id)["record"]) if doc_id else None)
        if not doc_id and self.db.execute(
            "SELECT 1 FROM documents WHERE source_key=?", (source.casefold(),),
        ).fetchone():
            raise ValueError("Источник уже существует. Используйте replace с ID документа.")
        doc_id = doc_id or (imported["doc_id"] if imported else str(uuid.uuid4()))
        now = datetime.now(timezone.utc).isoformat()
        for chunk in chunks:
            parsed_id = chunk["chunk_id"]
            chunk["doc_id"] = doc_id
            chunk["chunk_id"] = str(uuid.uuid5(
                uuid.UUID(doc_id), f"{content_hash}:{chunk['start_token']}:{chunk['end_token']}"
                + (f":{chunk['location']}" if "location" in chunk else ""),
            ))
            if "chunking_version" in chunk:
                chunk["chunk_id"] = str(uuid.uuid5(uuid.UUID(doc_id), parsed_id))
        # Finish validation, vector computation and lexical construction before committing.
        vectors = np.asarray(self.embedding.encode(
            ["passage: " + c["text"] for c in chunks],
            normalize_embeddings=True, convert_to_numpy=True,
        ), dtype=float)
        if (vectors.ndim != 2 or len(vectors) != len(chunks) or vectors.shape[1] == 0
                or not np.isfinite(vectors).all()):
            raise ValueError("Некорректные векторы embedding-модели.")
        dimension = int(self._config()["dimension"])
        if dimension and dimension != vectors.shape[1]:
            raise ValueError("Размерность модели не совпадает с индексом.")
        prospective = [c for c in self.chunks if c["doc_id"] != doc_id] + chunks
        build_bm25_index(prospective)
        import hashlib
        record = dict(
            doc_id=doc_id, filename=path.name, source=source, content_hash=content_hash,
            added_at=old["added_at"] if old else now,
            updated_at=imported["updated_at"] if imported else now,
            chunk_ids=[c["chunk_id"] for c in chunks],
            chunk_text_sha256=[hashlib.sha256(c["text"].encode("utf-8")).hexdigest()
                               for c in chunks],
        )
        if path.suffix.lower() == ".pdf":
            indexed = {int(c["location"][5:]) for c in chunks
                       if c.get("location", "").startswith("page:")
                       and c["location"][5:].isdigit()}
            if indexed != set(pdf_coverage["indexed_page_numbers"]):
                # Never advertise a PDF page as searchable just because it
                # had extractable text if the chunker omitted it.
                raise IngestionError("Часть извлечённых страниц PDF отсутствует в индексе. Импорт остановлен.")
            record["indexed_pages"] = len(indexed)
            if pdf_coverage["unindexed_pages"]:
                missing = pdf_coverage["unindexed_pages"]
                record["total_pages"] = pdf_coverage["total_pages"]
                record["unindexed_pages"] = missing
                record["extraction_warning"] = (
                    f"PDF проиндексирован частично: {len(indexed)} из {pdf_coverage['total_pages']} стр. "
                    f"Не индексированы страницы оригинального PDF: {', '.join(map(str, missing))}. "
                    "Поиск и ответы не учитывают содержимое этих страниц. "
                    "Для полного охвата нужен OCR или PDF с текстовым слоем."
                )
        with self.db:
            self.db.execute("""INSERT INTO documents VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(doc_id) DO UPDATE SET source_key=excluded.source_key,
                content_hash=excluded.content_hash, record=excluded.record,
                chunks=excluded.chunks, vectors=excluded.vectors""", (
                doc_id, source.casefold(), content_hash, json.dumps(record, ensure_ascii=False),
                json.dumps(chunks, ensure_ascii=False), json.dumps(vectors.tolist()),
            ))
            self.db.execute("UPDATE config SET value=? WHERE key='dimension'", (str(vectors.shape[1]),))
            self.db.execute("UPDATE config SET value=CAST(value AS INTEGER)+1 WHERE key='revision'")
            if self._config()["schema"] == "2":
                self.db.execute("INSERT OR REPLACE INTO originals VALUES (?, ?)", (doc_id, data))
        self._finish_change()
        LOGGER.info("Документ сохранён; фрагментов: %d", len(chunks))
        return record

    def import_document(self, record: dict, data: bytes) -> dict:
        """Only for an empty/new copy: preserve identity and dates, reparse original bytes."""
        if self.db.execute("SELECT 1 FROM documents WHERE doc_id=?", (record["doc_id"],)).fetchone():
            raise ValueError("Документ уже есть в копии.")
        import hashlib
        if hashlib.sha256(data).hexdigest() != record["content_hash"]:
            raise ValueError("Исходный файл изменился; копирование остановлено.")
        return self._save(Path(record["filename"]), source=record["source"], doc_id=None,
                          data=data, imported=record)

    def original(self, doc_id: str) -> bytes | None:
        self._row(doc_id)
        if self._config()["schema"] == "1":
            return None
        row = self.db.execute("SELECT data FROM originals WHERE doc_id=?", (doc_id,)).fetchone()
        return bytes(row[0]) if row else None

    def delete(self, doc_id: str) -> None:
        self._require_ready()
        self._row(doc_id)
        with self.db:
            self.db.execute("DELETE FROM documents WHERE doc_id=?", (doc_id,))
            if self._config()["schema"] == "2":
                self.db.execute("DELETE FROM originals WHERE doc_id=?", (doc_id,))
            self.db.execute("UPDATE config SET value=CAST(value AS INTEGER)+1 WHERE key='revision'")
        self._finish_change()
        LOGGER.info("Документ удалён из базы; исходный файл сохранён")

    def _finish_change(self) -> None:
        self._ready = False
        try:
            self.recover()
        except Exception as exc:
            LOGGER.error("Изменение сохранено, синхронизация индекса не завершена")
            raise IndexSyncError(
                "Изменение сохранено в SQLite. Откройте базу заново для восстановления индекса.",
            ) from exc

    def recover(self) -> None:
        self._ready = False
        config = self._config()
        dimension = int(config["dimension"])
        if not 0 <= dimension <= 65536:
            raise ValueError("Размерность векторов сохранённой базы повреждена.")
        # A valid vector index alone cannot authenticate excerpts when the
        # stored physical originals have been damaged independently of Qdrant.
        if config["schema"] == "2":
            if self.db.execute(
                "SELECT 1 FROM originals AS o WHERE NOT EXISTS "
                "(SELECT 1 FROM documents AS d WHERE d.doc_id=o.doc_id) LIMIT 1"
            ).fetchone():
                raise ValueError("Исходные документы базы не согласованы; поиск заблокирован.")
            import hashlib
            rows = self.db.execute("""SELECT d.doc_id, d.source_key, d.content_hash,
                                     d.record, d.chunks, d.vectors,
                                     o.data AS original FROM documents AS d
                                     LEFT JOIN originals AS o ON o.doc_id=d.doc_id
                                     ORDER BY d.source_key""")
        else:
            rows = self.db.execute("SELECT chunks, vectors FROM documents ORDER BY source_key")
        chunks, vectors = [], []
        point_ids = set()
        for row in rows:
            try:
                row_chunks = json.loads(row["chunks"])
                row_vectors = json.loads(row["vectors"])
            except (TypeError, ValueError) as exc:
                raise ValueError("Повреждён сохранённый индекс документа; поиск заблокирован.") from exc
            if not isinstance(row_vectors, list) or (
                    isinstance(row_chunks, list) and len(row_chunks) != len(row_vectors)):
                raise ValueError("Повреждены сохранённые векторы документа; индекс не изменён.")
            if (not isinstance(row_chunks, list) or not row_chunks
                    or any(not isinstance(chunk, dict)
                           or not isinstance(chunk.get("text"), str)
                           or not chunk["text"].strip()
                           or not isinstance(chunk.get("chunk_id"), str)
                           or not chunk["chunk_id"]
                           for chunk in row_chunks)):
                raise ValueError("Повреждён сохранённый индекс документа; поиск заблокирован.")
            if dimension == 0:
                raise ValueError("Размерность векторов непустой базы повреждена; поиск заблокирован.")
            try:
                canonical_ids = [str(uuid.UUID(chunk["chunk_id"])) for chunk in row_chunks]
            except (TypeError, ValueError, AttributeError) as exc:
                raise ValueError("Повреждены идентификаторы фрагментов; поиск заблокирован.") from exc
            if (any(chunk["chunk_id"] != canonical for chunk, canonical in zip(row_chunks, canonical_ids))
                    or len(canonical_ids) != len(set(canonical_ids)) or any(
                    point_id in point_ids for point_id in canonical_ids)):
                raise ValueError("Идентификаторы фрагментов повреждены или повторяются; поиск заблокирован.")
            point_ids.update(canonical_ids)
            if config["schema"] == "2":
                try:
                    record = json.loads(row["record"])
                except (TypeError, ValueError) as exc:
                    raise ValueError("Повреждены метаданные исходного документа.") from exc
                original = row["original"]
                if (not isinstance(record, dict)
                        or not isinstance(original, (bytes, bytearray, memoryview))
                        or not valid_original_filename(record.get("filename"))
                        or record.get("doc_id") != row["doc_id"]
                        or record.get("content_hash") != row["content_hash"]
                        or not isinstance(record.get("source"), str)
                        or not record["source"].strip()
                        or len(record["source"]) > 1024
                        or any(ord(char) < 32 for char in record["source"])
                        or record["source"].casefold() != row["source_key"]
                        or hashlib.sha256(original).hexdigest() != record.get("content_hash")
                        or record.get("chunk_ids") != [c.get("chunk_id") for c in row_chunks]
                        or ("chunk_text_sha256" in record and (
                            not isinstance(record["chunk_text_sha256"], list)
                            or record["chunk_text_sha256"] != [
                                hashlib.sha256(c["text"].encode("utf-8")).hexdigest()
                                for c in row_chunks]))
                        or any(c.get("content_hash") != record.get("content_hash")
                               or c.get("doc_id") != row["doc_id"]
                               or c.get("source") != record.get("source") for c in row_chunks)):
                    raise ValueError("Исходный документ или его индекс повреждён; поиск заблокирован.")
            try:
                matrix = np.asarray(row_vectors, dtype=float)
            except (TypeError, ValueError) as exc:
                raise ValueError("Повреждены сохранённые векторы документа; индекс не изменён.") from exc
            if (matrix.ndim != 2 or matrix.shape != (len(row_chunks), dimension)
                    or not np.isfinite(matrix).all()):
                raise ValueError("Повреждены сохранённые векторы документа; индекс не изменён.")
            chunks.extend(row_chunks)
            vectors.extend(row_vectors)
        bm25 = build_bm25_index(chunks)[0] if chunks else None
        exists = self.client.collection_exists(self.collection)
        if exists:
            params = self.client.get_collection(self.collection).config.params.vectors
            if params.size != dimension or params.distance != models.Distance.COSINE:
                raise ValueError("Конфигурация Qdrant не совпадает с сохранённой базой.")
        elif dimension:
            self.client.create_collection(self.collection, vectors_config=models.VectorParams(
                size=dimension, distance=models.Distance.COSINE,
            ))
        # A matching revision does not prove that local Qdrant still contains
        # the canonical points and payloads. SQLite owns their authoritative
        # copies; an interrupted/corrupted Qdrant file must not silently
        # produce incomplete or altered source snippets after a restart.
        if dimension and (not exists or config["revision"] != config["indexed_revision"]
                          or not self._index_matches(chunks, vectors)):
            self._sync(chunks, vectors)
            if not self._index_matches(chunks, vectors):
                raise ValueError("Индекс Qdrant не соответствует сохранённой базе после синхронизации.")
            with self.db:
                self.db.execute("UPDATE config SET value=? WHERE key='indexed_revision'", (config["revision"],))
        self.chunks, self.bm25 = chunks, bm25
        self.section_cache.clear()
        self._ready = True

    def _index_matches(self, chunks: list[dict], vectors: list[list[float]]) -> bool:
        """Validate the persisted IDs, payloads and cosine vectors against SQLite."""
        expected = {chunk["chunk_id"]: (chunk, vector)
                    for chunk, vector in zip(chunks, vectors)}
        if len(expected) != len(chunks) or len(vectors) != len(chunks):
            return False
        seen, offset = set(), None
        while True:
            points, offset = self.client.scroll(
                self.collection, offset=offset, limit=256,
                with_payload=True, with_vectors=True,
            )
            for point in points:
                identifier = str(point.id)
                canonical = expected.get(identifier)
                if (identifier in seen or canonical is None or canonical[0] != point.payload
                        or not self._same_cosine_vector(canonical[1], point.vector)):
                    return False
                seen.add(identifier)
            if offset is None:
                break
        return len(seen) == len(expected)

    @staticmethod
    def _same_cosine_vector(saved, indexed) -> bool:
        """Qdrant normalizes cosine vectors; allow only float32-scale rounding."""
        if not isinstance(indexed, (list, tuple)):
            return False
        try:
            canonical = np.asarray(saved, dtype=float)
            actual = np.asarray(indexed, dtype=float)
        except (TypeError, ValueError):
            return False
        if (canonical.ndim != 1 or canonical.shape != actual.shape
                or not np.isfinite(canonical).all() or not np.isfinite(actual).all()):
            return False
        norm = np.linalg.norm(canonical)
        if norm:
            canonical = canonical / norm
        return bool(np.allclose(canonical, actual, rtol=1e-5, atol=1e-6))

    def _sync(self, chunks: list[dict], vectors: list[list[float]]) -> None:
        # Idempotent replay: install current points first, then remove obsolete versions.
        for start in range(0, len(chunks), 128):
            self.client.upsert(self.collection, points=[models.PointStruct(
                id=c["chunk_id"], vector=v, payload=c,
            ) for c, v in zip(chunks[start:start + 128], vectors[start:start + 128])], wait=True)
        wanted = {c["chunk_id"] for c in chunks}
        stale, offset = [], None
        while True:
            points, offset = self.client.scroll(
                self.collection, offset=offset, limit=256, with_payload=False, with_vectors=False,
            )
            stale.extend(p.id for p in points if str(p.id) not in wanted)
            if offset is None:
                break
        for start in range(0, len(stale), 128):
            self.client.delete(self.collection, points_selector=models.PointIdsList(
                points=stale[start:start + 128],
            ), wait=True)

    def search(self, query: str, *, top_k: int = 5, candidate_k: int = 20,
               document_ids: list[str] | None = None) -> list[dict]:
        self._require_ready()
        if not self.chunks:
            return []
        return super().search(query, top_k=top_k, candidate_k=candidate_k, document_ids=document_ids)

    def trace_search(self, query: str, *, top_k: int = 5, candidate_k: int = 20,
                     document_ids: list[str] | None = None):
        self._require_ready()
        return super().trace_search(query, top_k=top_k, candidate_k=candidate_k,
                                    document_ids=document_ids)
