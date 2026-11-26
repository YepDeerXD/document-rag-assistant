"""Preview and build a separate library from exact original bytes; never reindex in place."""
import hashlib
import os
from pathlib import Path
from tempfile import TemporaryDirectory

from document_store import DocumentStore
from index_strategy import describe, parse
from ingestion import MAX_DOCUMENT_BYTES, _read, SUPPORTED_EXTENSIONS
from library_folders import save_metadata


def prepare_copy(store, strategy, counter, folders=()):
    store._require_ready()
    policy = describe(strategy, counter)
    records = store.list_documents()
    missing = {r["content_hash"] for r in records if store.original(r["doc_id"]) is None}
    found = {}
    # Hash matching handles renamed originals; only explicitly supplied directories are scanned.
    for folder in folders:
        root = Path(folder).resolve(strict=True)
        if not root.is_dir():
            raise ValueError("Укажите папку с исходными документами.")
        for path in root.rglob("*"):
            if not missing:
                break
            try:
                if not path.is_file() or path.suffix.lower() not in SUPPORTED_EXTENSIONS:
                    continue
                if not path.resolve().is_relative_to(root):
                    continue
                data = _read(path, MAX_DOCUMENT_BYTES)
            except (OSError, ValueError):
                continue
            digest = hashlib.sha256(data).hexdigest()
            if digest in missing:
                found[digest] = data
                missing.remove(digest)
    items, summary = [], []
    for record in records:
        data = store.original(record["doc_id"])
        if data is None:
            data = found.get(record["content_hash"])
        count, error = 0, "Исходный файл не найден: нужна точная версия файла."
        if data is not None:
            suffix = Path(record["filename"]).suffix.lower()
            chunks = parse(data, suffix=suffix, source=record["source"],
                           policy=policy, counter=counter,
                           coverage={} if suffix == ".pdf" else None)
            count, error = len(chunks), ""
            items.append((record, data))
        summary.append(dict(filename=record["filename"], old_chunks=len(record["chunk_ids"]),
                            new_chunks=count, error=error))
    return dict(revision=store._config()["revision"], policy=policy, strategy=strategy,
                items=items, summary=summary, ready=len(items) == len(records))


def build_copy(plan, target, embedding, model_id, counter, *, library_id=None):
    if not plan["ready"]:
        raise ValueError("Для копии нужны исходные версии всех документов.")
    target = Path(target)
    if target.exists():
        raise FileExistsError("Каталог копии уже существует.")
    target.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".building-", dir=target.parent) as temporary:
        stage = Path(temporary) / "library"
        with DocumentStore(stage, embedding, model_id=model_id, strategy=plan["strategy"], token_counter=counter) as copy:
            for record, data in plan["items"]:
                copy.import_document(record, data)
            count = len(copy.chunks)
        metadata = dict(
            label="Структурная копия" if plan["strategy"] != "legacy" else "Копия прежнего разбиения",
            source_revision=plan["revision"], chunks=count)
        if library_id is not None:
            metadata.update(id=library_id, label=target.name)
        save_metadata(stage, metadata)
        os.rename(stage, target)
    return dict(path=str(target), documents=len(plan["items"]), chunks=count)
