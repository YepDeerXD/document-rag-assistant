"""Read-only local readiness checks, with a content-free support export."""
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
import json
import platform
import uuid

from ollama_client import OllamaError, DEFAULT_LLM_MODEL


def inspect_health(store, client, selected_model=None, *, generation_enabled=True):
    checks = []
    def add(key, ok, text, *, warning=False):
        checks.append(dict(id=key, state="ok" if ok else "warning" if warning else "error", message=text))
    config = store._config()
    add("sqlite", store.db.execute("PRAGMA quick_check").fetchone()[0] == "ok", "Целостность локальной базы")
    add("revision", config["revision"] == config["indexed_revision"] and store._ready,
        "Синхронизация документов и поискового индекса")
    wanted = {c["chunk_id"] for c in store.chunks}
    try:
        if store.client.collection_exists(store.collection):
            saved_vectors = [vector for (serialized,) in store.db.execute(
                "SELECT vectors FROM documents ORDER BY source_key"
            ) for vector in json.loads(serialized)]
            # The manual health check is a deep read-only check. Comparing only
            # IDs would miss modified source payloads and changed embeddings.
            vector_ok = store._index_matches(store.chunks, saved_vectors)
        else:
            vector_ok = not wanted
    except Exception:
        # Health must report a failed check, not an apparently ready system.
        vector_ok = False
    add("vector", vector_ok, "Целостность векторного индекса")
    lexical = store.bm25.corpus_size if store.bm25 is not None else 0
    add("lexical", lexical == len(store.chunks), "Состав индекса поиска по словам")
    add("documents", bool(wanted), "Документы добавлены" if wanted else "Добавьте документы для начала работы", warning=True)
    count = 0
    if not generation_enabled:
        add("extractive", True, "Режим точных выдержек; генерация отключена, Ollama не требуется")
    else:
        try:
            models = client.models()
            count = len(models)
            add("ollama", True, "Ollama доступна на этом компьютере")
            selected = selected_model or (DEFAULT_LLM_MODEL if DEFAULT_LLM_MODEL in models else next(iter(models), None))
            add("model", selected is not None and selected in models,
                "Выбранная модель установлена" if selected in models else "Выберите установленную локальную модель", warning=True)
        except OllamaError:
            add("ollama", False, "Откройте Ollama; генерация ответов недоступна. Поиск выдержек работает отдельно.", warning=True)
    packages = {}
    metadata_missing = []
    for name in ("sentence-transformers", "qdrant-client", "python-docx"):
        try:
            packages[name] = version(name)
        except PackageNotFoundError:
            packages[name] = "unknown"
            metadata_missing.append(name)
    if metadata_missing:
        add("package_metadata", False,
            "Не удалось прочитать сведения о версиях некоторых локальных библиотек.", warning=True)
    return dict(format="rag-health-v1", report_id=uuid.uuid4().hex, created_at=datetime.now(timezone.utc).isoformat(),
                checks=checks, ready=not any(c["state"] == "error" for c in checks),
                generation_ready=(generation_enabled and any(
                    c["id"] == "model" and c["state"] == "ok" for c in checks)),
                documents=len(store.list_documents()), chunks=len(store.chunks), installed_models=count,
                strategy=store.strategy, schema=config["schema"], python=platform.python_version(), packages=packages,
                contains_documents=False, contains_queries=False, contains_filenames=False, contains_paths=False)


def format_health(report):
    labels = {"ok": "✓", "warning": "!", "error": "✕"}
    lines = ["Проверка приложения", "", f"Документов: {report['documents']} · Фрагментов: {report['chunks']}", ""]
    lines.extend(f"{labels[c['state']]} {c['message']}" for c in report["checks"])
    lines += ["", "Эта проверка оценивает состояние приложения, а не точность ответов.",
              "Код отчёта: " + report["report_id"]]
    return "\n".join(lines)
