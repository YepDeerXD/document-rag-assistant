"""Verified local SQLite snapshots; Qdrant is rebuilt from saved vectors, never copied live."""
import hashlib
import json
import os
from pathlib import Path
from storage_invariants import valid_original_filename
import shutil
import sqlite3
import uuid
from datetime import datetime, timezone
from contextlib import closing
from tempfile import TemporaryDirectory

from index_strategy import strategy_name


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def inspect_database(path):
    connection = sqlite3.connect(Path(path).resolve().as_uri() + "?mode=ro", uri=True)
    try:
        if connection.execute("PRAGMA integrity_check").fetchone()[0] != "ok":
            raise ValueError("Повреждена резервная копия.")
        config = dict(connection.execute("SELECT key, value FROM config"))
        if not {"schema", "chunking", "dimension", "model_id"}.issubset(config):
            raise ValueError("Метаданные резервной копии повреждены.")
        if config["schema"] not in {"1", "2"}:
            raise ValueError("Неизвестная схема копии.")
        if config["schema"] == "2" and not connection.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='originals'"
        ).fetchone():
            raise ValueError("Таблица исходных документов резервной копии отсутствует.")
        model_id = config["model_id"]
        if (not isinstance(model_id, str) or not model_id.strip()
                or len(model_id) > 1024
                or any(ord(char) < 32 for char in model_id)):
            raise ValueError("Идентификатор модели резервной копии повреждён.")
        strategy_name(config["chunking"])
        dimension = int(config["dimension"])
        if not 0 <= dimension <= 65536:
            raise ValueError("Размерность векторов резервной копии повреждена.")
        doc_count = chunk_count = 0
        identifiers = set()
        for doc_id, source_key, content_hash, raw_record, raw_chunks, raw_vectors in connection.execute(
            "SELECT doc_id,source_key,content_hash,record,chunks,vectors FROM documents"
        ):
            if dimension == 0:
                raise ValueError("Размерность векторов непустой резервной копии повреждена.")
            import math
            record, chunks, vectors = json.loads(raw_record), json.loads(raw_chunks), json.loads(raw_vectors)
            if (not isinstance(record, dict) or not isinstance(chunks, list)
                    or not isinstance(vectors, list)):
                raise ValueError("Метаданные резервной копии повреждены.")
            source_name = record.get("source")
            if (not isinstance(source_name, str) or not source_name.strip()
                    or len(source_name) > 1024
                    or any(ord(char) < 32 for char in source_name)):
                raise ValueError("Название источника резервной копии повреждено.")
            filename = record.get("filename")
            if not valid_original_filename(filename):
                raise ValueError("Имя файла исходного документа повреждено.")
            if (any(not isinstance(chunk, dict)
                    or not isinstance(chunk.get("text"), str)
                    or not chunk["text"].strip()
                    or not isinstance(chunk.get("chunk_id"), str)
                    for chunk in chunks)
                    or not isinstance(record.get("chunk_ids"), list)
                    or not isinstance(record.get("content_hash"), str)):
                raise ValueError("Фрагменты резервной копии повреждены.")
            if (record.get("doc_id") != doc_id
                    or record["content_hash"] != content_hash
                    or source_name.casefold() != source_key
                    or not chunks or len(chunks) != len(vectors)
                    or record["chunk_ids"] != [c["chunk_id"] for c in chunks]):
                raise ValueError("Метаданные резервной копии не согласованы.")
            if "chunk_text_sha256" in record and (
                    not isinstance(record["chunk_text_sha256"], list)
                    or record["chunk_text_sha256"] != [
                        hashlib.sha256(c["text"].encode("utf-8")).hexdigest()
                        for c in chunks]):
                raise ValueError("Сохранённые выдержки резервной копии повреждены.")
            for chunk, vector in zip(chunks, vectors):
                if (not isinstance(chunk, dict)
                        or not isinstance(chunk.get("text"), str)
                        or not chunk["text"].strip()
                        or not isinstance(chunk.get("chunk_id"), str)
                        or not isinstance(vector, list)
                        or any(type(value) not in {int, float} for value in vector)):
                    raise ValueError("Фрагменты резервной копии повреждены.")
                canonical_chunk_id = str(uuid.UUID(chunk["chunk_id"]))
                if (chunk["chunk_id"] != canonical_chunk_id
                        or chunk.get("doc_id") != doc_id or canonical_chunk_id in identifiers
                        or len(vector) != dimension or not all(math.isfinite(v) for v in vector)
                        or chunk.get("source") != record["source"]
                        or chunk.get("content_hash") != record["content_hash"]):
                    raise ValueError("Фрагменты резервной копии не согласованы.")
                identifiers.add(canonical_chunk_id)
            if config["schema"] == "2":
                original = connection.execute("SELECT data FROM originals WHERE doc_id=?", (doc_id,)).fetchone()
                if (original is None or type(original[0]) is not bytes
                        or hashlib.sha256(original[0]).hexdigest() != record["content_hash"]):
                    raise ValueError("Исходный документ копии повреждён.")
            doc_count += 1
            chunk_count += len(chunks)
        if config["schema"] == "2" and connection.execute(
            "SELECT 1 FROM originals AS o WHERE NOT EXISTS "
            "(SELECT 1 FROM documents AS d WHERE d.doc_id=o.doc_id) LIMIT 1"
        ).fetchone():
            raise ValueError("Исходные документы резервной копии не согласованы с библиотекой.")
        return dict(model_id=config["model_id"], strategy=strategy_name(config["chunking"]),
                    documents=doc_count, chunks=chunk_count, originals=config["schema"] == "2")
    finally:
        connection.close()


def create_backup(store, history, parent):
    store._require_ready()
    parent = Path(parent)
    parent.mkdir(parents=True, exist_ok=True)
    folder = parent / ("backup-" + datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:8])
    # Build and verify out of sight; never publish a partially copied backup.
    with TemporaryDirectory(prefix=".backup-building-", dir=parent) as temporary:
        stage = Path(temporary) / "snapshot"
        stage.mkdir()
        for name, source in (("documents.sqlite3", store.db), ("chats.sqlite3", history)):
            with closing(sqlite3.connect(stage / name)) as target:
                source.backup(target)
        summary = inspect_database(stage / "documents.sqlite3")
        manifest = dict(format="rag-local-backup-v1", created_at=datetime.now(timezone.utc).isoformat(),
                        files={name: digest(stage / name) for name in ("documents.sqlite3", "chats.sqlite3")},
                        summary=summary)
        (stage / "backup.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
        # A complete file copy is not necessarily a restorable backup: validate
        # chat JSON and both snapshot checksums before publishing the directory.
        _verified_backup(stage)
        os.rename(stage, folder)
    return dict(path=str(folder), **summary)


def _verified_backup(folder):
    folder = Path(folder)
    try:
        manifest = json.loads((folder / "backup.json").read_text(encoding="utf-8"))
    except (OSError, UnicodeError, ValueError) as exc:
        raise ValueError("Описание резервной копии повреждено.") from exc
    if (not isinstance(manifest, dict)
            or manifest.get("format") != "rag-local-backup-v1"
            or not isinstance(manifest.get("files"), dict)
            or set(manifest["files"]) != {"documents.sqlite3", "chats.sqlite3"}):
        raise ValueError("Неизвестный формат резервной копии.")
    for name, expected in manifest["files"].items():
        path = folder / name
        try:
            matches = not path.is_symlink() and digest(path) == expected
        except OSError:
            matches = False
        if not matches:
            raise ValueError("Контрольная сумма резервной копии не совпадает.")
    summary = inspect_database(folder / "documents.sqlite3")
    with closing(sqlite3.connect((folder / "chats.sqlite3").resolve().as_uri() + "?mode=ro", uri=True)) as history:
        if history.execute("PRAGMA integrity_check").fetchone()[0] != "ok":
            raise ValueError("История резервной копии повреждена.")
        for table in ("chats", "turns", "settings"):
            history.execute(f"SELECT * FROM {table} LIMIT 0")
        # SQLite integrity does not validate JSON stored in TEXT columns.
        # A malformed result can otherwise make the restored chat list fail
        # at startup, even though the backup checksums are valid.
        for (raw,) in history.execute("SELECT result FROM turns"):
            try:
                result = json.loads(raw)
            except (TypeError, ValueError) as exc:
                raise ValueError("История диалогов резервной копии повреждена.") from exc
            if not isinstance(result, dict) or not isinstance(
                    result.get("library_id", "knowledge_base"), str):
                raise ValueError("История диалогов резервной копии повреждена.")
    if summary != manifest.get("summary"):
        raise ValueError("Состав резервной копии не совпадает с описанием.")
    return summary, dict(manifest["files"])


def verify_backup(folder):
    """Return the verified backup summary without exposing internal hash state."""
    summary, _ = _verified_backup(folder)
    return summary


def restore_backup(folder, destination):
    """Restore whole app into a new directory only; caller can inspect before using it."""
    # Use the hashes from the exact verification pass. Reading backup.json again
    # after copying would let a changed manifest bless unverified content.
    summary, verified_hashes = _verified_backup(folder)
    destination = Path(destination)
    if destination.exists():
        raise FileExistsError("Восстановление возможно только в новый каталог.")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".restoring-", dir=destination.parent) as temporary:
        stage = Path(temporary) / "app"
        (stage / "knowledge_base").mkdir(parents=True)
        (stage / "desktop").mkdir()
        shutil.copyfile(Path(folder) / "documents.sqlite3", stage / "knowledge_base/documents.sqlite3")
        shutil.copyfile(Path(folder) / "chats.sqlite3", stage / "desktop/chats.sqlite3")
        for name, path in (("documents.sqlite3", stage / "knowledge_base/documents.sqlite3"),
                           ("chats.sqlite3", stage / "desktop/chats.sqlite3")):
            if digest(path) != verified_hashes[name]:
                raise ValueError("Копия изменилась во время восстановления.")
        # Snapshot may refer to another library; restored one has a fixed safe location.
        with closing(sqlite3.connect(stage / "desktop/chats.sqlite3")) as history:
            with history:
                row = history.execute("SELECT value FROM settings WHERE key='active_library'").fetchone()
                active = row[0] if row else "knowledge_base"
                if active != "knowledge_base":
                    # Only the active library is restored; retain other history as an archive,
                    # without exposing it as conversations of the restored library.
                    for turn_id, raw in history.execute("SELECT id,result FROM turns").fetchall():
                        result = json.loads(raw)
                        previous = result.get("library_id", "knowledge_base")
                        result["restored_from_library_id"] = previous
                        result["library_id"] = "knowledge_base" if previous == active else "archived:" + previous
                        history.execute("UPDATE turns SET result=? WHERE id=?", (
                            json.dumps(result, ensure_ascii=False), turn_id))
                history.execute("DELETE FROM settings WHERE key='active_library'")
        from document_store import DocumentStore
        with DocumentStore(stage / "knowledge_base", None, model_id=summary["model_id"]):
            pass  # Rebuild Qdrant from saved vectors; no model needed.
        os.rename(stage, destination)
    return dict(path=str(destination), **summary)
