"""Single-worker application service. GUI never shares SQLite across threads."""
from datetime import datetime, timezone
import json
from pathlib import Path
import sqlite3
import uuid
import os
from tempfile import TemporaryDirectory

from answering import DEFAULT_ANSWER_MODE, answer_question
from document_navigation import discover_documents
from document_store import DocumentStore, IndexSyncError
from local_search import EMBEDDING_MODEL, RERANKER_MODEL
from app_model import AppOllamaClient, APP_LLM_MODEL as DEFAULT_LLM_MODEL
from ingestion import IngestionError
from library_folders import KEY, library_entries, new_library_id, save_metadata, target_folder
from app_errors import UserActionError


class DesktopService:
    def __init__(self, root: Path, *, client=None, embedding_factory=None, reranker_factory=None):
        self.root = Path(root)
        (self.root / "desktop").mkdir(parents=True, exist_ok=True)
        self.client = client or AppOllamaClient()
        self.embedding_factory = embedding_factory
        self.reranker_factory = reranker_factory
        self.store, self.history = None, None
        self.copy_plans = {}
        try:
            self.history = sqlite3.connect(self.root / "desktop/chats.sqlite3")
            self.history.row_factory = sqlite3.Row
            with self.history:
                self.history.execute("CREATE TABLE IF NOT EXISTS chats (id TEXT PRIMARY KEY, title TEXT, created_at TEXT)")
                self.history.execute("CREATE TABLE IF NOT EXISTS turns (id INTEGER PRIMARY KEY, chat_id TEXT, question TEXT, result TEXT)")
                self.history.execute("CREATE TABLE IF NOT EXISTS settings (key TEXT PRIMARY KEY, value TEXT)")
            self.library_id = self.settings().get("active_library", "knowledge_base")
            directory = self._library_path(self.library_id)
            if self.library_id != "knowledge_base" and not (directory / "documents.sqlite3").is_file():
                raise ValueError("Выбранная база отсутствует; автоматическая подмена запрещена.")
            self.store = DocumentStore(directory, None, model_id=EMBEDDING_MODEL)
        except Exception:
            if self.store:
                self.store.close()
            if self.history:
                self.history.close()
            raise

    def close(self):
        if self.store is not None:
            self.store.close()
        self.history.close()

    def _library_path(self, key):
        if key == "knowledge_base":
            path = self.root.resolve() / key
            if path.resolve() != path:
                raise ValueError("Библиотека вне каталога данных.")
            return path
        if not isinstance(key, str) or not KEY.fullmatch(key):
            raise ValueError("Некорректный идентификатор библиотеки.")
        match = next((row["path"] for row in library_entries(self.root) if row["id"] == key), None)
        if match is None:
            raise ValueError("Библиотека отсутствует или её идентификатор повторяется.")
        return match

    def libraries(self):
        rows = [dict(id="knowledge_base", label="Основная база", name="Основная база",
                     path=str(self._library_path("knowledge_base")))]
        seen = {rows[0]["label"].casefold()}
        for entry in library_entries(self.root):
            key, name = entry["id"], entry["name"]
            label = f"{name} · {key.split('/')[1]}" if name.casefold() in seen else name
            seen.add(name.casefold())
            rows.append(dict(id=key, label=label, name=name, path=str(entry["path"])))
        return dict(active=self.library_id, strategy=self.store.strategy, rows=rows)

    def switch_library(self, key):
        if key == self.library_id:
            return self.library_state()
        directory = self._library_path(key)
        if not (directory / "documents.sqlite3").is_file():
            raise ValueError("База не найдена.")
        # Open and verify the candidate before releasing the active store.
        candidate = DocumentStore(directory, None, model_id=EMBEDDING_MODEL)
        try:
            with self.history:
                self.history.execute("INSERT OR REPLACE INTO settings VALUES ('active_library', ?)", (key,))
        except Exception:
            candidate.close()
            raise
        old, self.store, self.library_id = self.store, candidate, key
        old.close()
        self.copy_plans.clear()
        return self.library_state()

    def library_state(self):
        return dict(libraries=self.libraries(), documents=self.documents(), chats=self.chats())

    def _counter(self, progress):
        self._embedding(progress)
        from structured_chunker import EmbeddingTokenCounter
        return self.store.token_counter or EmbeddingTokenCounter(self.store.embedding)

    def create_library(self, strategy, progress, name=None):
        default = "Новая структурная база" if strategy != "legacy" else "Новая база"
        target = target_folder(self.root, default if name is None else name, unique=name is None)
        counter = self._counter(progress) if strategy != "legacy" else None
        key = new_library_id()
        target.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(prefix=".new-", dir=target.parent) as temporary:
            stage = Path(temporary) / "library"
            with DocumentStore(stage, self.store.embedding, model_id=EMBEDDING_MODEL,
                               strategy=strategy, token_counter=counter):
                pass
            save_metadata(stage, dict(id=key, label=target.name))
            os.rename(stage, target)
        return self.switch_library(key)

    def rename_library(self, key, name):
        if key == "knowledge_base":
            raise ValueError("Папка основной базы закреплена. Можно переименовать дополнительные библиотеки.")
        current = self._library_path(key)
        target = target_folder(self.root, name, current=current)
        if target.name == current.name:
            return self.libraries()
        entry = next(row for row in library_entries(self.root) if row["id"] == key)
        # Existing UUID directories need a durable ID before their folder is renamed.
        if "id" not in entry["metadata"]:
            save_metadata(current, dict(entry["metadata"], id=key))
        active = key == self.library_id
        if active:
            options = dict(embedding=self.store.embedding, reranker=self.store.reranker,
                           token_counter=self.store.token_counter, model_id=EMBEDDING_MODEL)
            self.store.close()
            self.store = None
        try:
            os.rename(current, target)
        except OSError as exc:
            if active:
                self.store = DocumentStore(current, **options)
            raise UserActionError("Не удалось переименовать папку. Закройте программы, которые её используют.") from exc
        if active:
            try:
                self.store = DocumentStore(target, **options)
            except Exception:
                os.rename(target, current)
                self.store = DocumentStore(current, **options)
                raise
        return self.libraries()

    def create_demo(self, progress):
        from portfolio_demo import create_documents
        self._embedding(progress)
        key = new_library_id()
        target = target_folder(self.root, "Демо · компания Маяк", unique=True)
        target.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(prefix=".demo-", dir=target.parent) as temporary:
            stage = Path(temporary) / "library"
            paths = create_documents(Path(temporary) / "documents")
            with DocumentStore(stage, self.store.embedding, model_id=EMBEDDING_MODEL) as store:
                for index, path in enumerate(paths, 1):
                    progress(f"Готовлю демонстрацию: документ {index} из {len(paths)}…")
                    store.add(path)
            save_metadata(stage, dict(id=key, label=target.name, demo=True))
            os.rename(stage, target)
        return self.switch_library(key)

    def backup(self, parent=None):
        from local_backups import create_backup
        return create_backup(self.store, self.history, Path(parent) if parent else self.root / "backups")

    def restore(self, backup, parent):
        from local_backups import restore_backup
        target = Path(parent) / ("restored-" + uuid.uuid4().hex[:12])
        return restore_backup(backup, target)

    def preview_copy(self, folders, progress, strategy="structured-docx-v1"):
        from library_copies import prepare_copy
        counter = self._counter(progress) if strategy != "legacy" else None
        progress("Проверяю исходные версии файлов и новое разбиение…")
        plan = prepare_copy(self.store, strategy, counter, folders)
        plan["counter"], plan["library_id"] = counter, self.library_id
        token = uuid.uuid4().hex
        self.copy_plans = {token: plan}
        return dict(token=token, ready=plan["ready"], documents=plan["summary"], strategy=strategy,
                    old_chunks=len(self.store.chunks), new_chunks=sum(d["new_chunks"] for d in plan["summary"]))

    def build_copy(self, token, progress, name=None):
        from library_copies import build_copy
        plan = self.copy_plans.get(token)
        if (not plan or not plan["ready"] or plan["library_id"] != self.library_id
                or plan["revision"] != self.store._config()["revision"]):
            raise ValueError("Предпросмотр устарел или неполон. Подготовьте его заново.")
        default = "Структурная копия" if plan["strategy"] != "legacy" else "Копия прежнего разбиения"
        target = target_folder(self.root, default if name is None else name, unique=name is None)
        self._embedding(progress)
        progress("Создаю проверяемую резервную копию…")
        backup = self.backup()
        key = new_library_id()
        progress("Строю отдельную базу. Рабочая база сохраняется…")
        result = build_copy(plan, target, self.store.embedding, EMBEDDING_MODEL, plan["counter"], library_id=key)
        self.copy_plans.clear()
        return dict(key=key, backup=backup, result=result, libraries=self.libraries())

    def models(self):
        from safe_demo_mode import enabled
        if enabled():
            # The source-excerpt path never calls an LLM; even a local Ollama
            # health request is unnecessary to use the demonstration.
            return []
        models = self.client.models()
        if DEFAULT_LLM_MODEL in models and self.settings().get("default_model_policy") != "qwen35-only-v1":
            with self.history:
                self.history.execute("INSERT OR REPLACE INTO settings VALUES ('model', ?)", (DEFAULT_LLM_MODEL,))
                self.history.execute("INSERT OR REPLACE INTO settings VALUES ('default_model_policy', 'qwen35-only-v1')")
        return models

    def settings(self):
        from safe_demo_mode import enabled
        settings = dict(self.history.execute("SELECT key, value FROM settings"))
        # Preserve explicit choices made in the current mode selector.
        settings["answer_mode"] = settings.pop("answer_mode_v2", DEFAULT_ANSWER_MODE)
        # The demo process never rewrites the user's saved ordinary preference.
        if enabled():
            settings["answer_mode"] = "extractive"
        return settings

    def save_model(self, name):
        if name not in self.models():
            raise ValueError("Модель не найдена среди установленных локальных моделей.")
        with self.history:
            self.history.execute("INSERT OR REPLACE INTO settings VALUES ('model', ?)", (name,))

    def documents(self):
        records = self.store.list_documents()
        older = {record["doc_id"]: set() for record in records
                 if "indexed_pages" not in record and Path(record["filename"]).suffix.lower() == ".pdf"}
        if older:
            for chunk in self.store.chunks:
                if chunk["doc_id"] in older and (location := chunk.get("location", "")).startswith("page:"):
                    older[chunk["doc_id"]].add(location)
            for record in records:
                if record["doc_id"] in older:
                    record["indexed_pages"] = len(older[record["doc_id"]])
        return records

    def chats(self):
        # Group all turn owners in one read: a query per chat makes history
        # loading quadratic in the number of saved conversations.
        owners = {}
        for chat_id, raw in self.history.execute("SELECT chat_id, result FROM turns"):
            owners.setdefault(chat_id, set()).add(self._read_chat_result(raw).get("library_id", "knowledge_base"))
        return [dict(row) for row in self.history.execute("SELECT * FROM chats ORDER BY created_at DESC")
                if owners.get(row["id"]) == {self.library_id}]

    @staticmethod
    def _read_chat_result(raw):
        try:
            result = json.loads(raw)
        except (TypeError, ValueError) as exc:
            raise UserActionError("История диалогов повреждена. Проверьте резервную копию.") from exc
        if (not isinstance(result, dict) or not isinstance(
                result.get("library_id", "knowledge_base"), str)):
            raise UserActionError("История диалогов повреждена. Проверьте резервную копию.")
        return result

    def _chat_library(self, chat_id):
        libraries = {self._read_chat_result(r[0]).get("library_id", "knowledge_base") for r in self.history.execute(
            "SELECT result FROM turns WHERE chat_id=?", (chat_id,))}
        return next(iter(libraries)) if len(libraries) == 1 else None

    def _require_chat(self, chat_id):
        if self._chat_library(chat_id) != self.library_id:
            raise UserActionError("Диалог отсутствует или принадлежит другой библиотеке. Начните новый диалог.")

    def turns(self, chat_id):
        if not self.history.execute("SELECT 1 FROM chats WHERE id=?", (chat_id,)).fetchone():
            return []
        self._require_chat(chat_id)
        return [dict(question=r["question"], result=self._read_chat_result(r["result"])) for r in self.history.execute(
            "SELECT question, result FROM turns WHERE chat_id=? ORDER BY id", (chat_id,),
        )]

    def delete_chat(self, chat_id):
        self._require_chat(chat_id)
        with self.history:
            self.history.execute("DELETE FROM turns WHERE chat_id=?", (chat_id,))
            self.history.execute("DELETE FROM chats WHERE id=?", (chat_id,))
        return self.chats()

    def _embedding(self, progress):
        if self.store.embedding is None:
            progress("Загружаю поисковую модель…")
            if self.embedding_factory:
                self.store.embedding = self.embedding_factory()
            else:
                from sentence_transformers import SentenceTransformer
                self.store.embedding = SentenceTransformer(EMBEDDING_MODEL, local_files_only=True)
        if self.store.strategy != "legacy" and self.store.token_counter is None:
            from structured_chunker import EmbeddingTokenCounter
            from index_strategy import describe
            counter = EmbeddingTokenCounter(self.store.embedding)
            if describe(self.store.strategy, counter) != self.store._config()["chunking"]:
                raise ValueError("Tokenizer не совпадает с базой. Нужна отдельная переиндексация.")
            self.store.token_counter = counter

    def add(self, paths, progress):
        self._embedding(progress)
        added, duplicates, errors, warnings = [], [], [], []
        known = {doc["doc_id"] for doc in self.documents()}
        for index, path in enumerate(paths, 1):
            progress(f"Файл {index} из {len(paths)} · {Path(path).name}")
            try:
                record = self.store.add(Path(path))
                (duplicates if record["doc_id"] in known else added).append(record)
                if record.get("extraction_warning"):
                    warnings.append(dict(filename=record["filename"],
                                         reason=record["extraction_warning"],
                                         unindexed_pages=record["unindexed_pages"]))
                known.add(record["doc_id"])
            except IndexSyncError:
                raise
            except IngestionError as exc:
                errors.append(dict(filename=Path(path).name, reason=str(exc)))
            except (ValueError, OSError):
                errors.append(dict(filename=Path(path).name, reason="Проверьте файл. Если источник уже есть, используйте замену."))
        return dict(added=added, duplicates=duplicates, errors=errors, warnings=warnings)

    def replace(self, doc_id, path, progress):
        self._embedding(progress)
        self.store._row(doc_id)
        progress("Создаю резервную копию перед заменой…")
        self.backup()
        return self.store.replace(doc_id, Path(path))

    def delete(self, doc_id):
        self.store._row(doc_id)
        self.backup()
        self.store.delete(doc_id)

    def preview(self, doc_id):
        self.store._require_ready()
        return [c for c in self.store.chunks if c["doc_id"] == doc_id]

    def cited_page(self, doc_id, content_hash, number):
        """Open a cited PDF page only from the exact saved document version."""
        from io import BytesIO
        from hashlib import sha256
        from pypdf import PdfReader
        from pypdf.errors import PdfReadError

        if type(number) is not int or number < 1:
            return None
        try:
            self.store._require_ready()
        except IndexSyncError:
            # Historical citations remain readable from their saved snapshots
            # even when the active document index needs recovery.
            return None
        try:
            record = json.loads(self.store._row(doc_id)["record"])
        except ValueError:
            return None
        if not content_hash or record["content_hash"] != content_hash or Path(record["filename"]).suffix.lower() != ".pdf":
            return None
        original = self.store.original(doc_id)
        if original is None or sha256(original).hexdigest() != content_hash:
            return None
        try:
            with PdfReader(BytesIO(original), strict=True) as reader:
                if not 1 <= number <= len(reader.pages):
                    return None
                return reader.pages[number - 1].extract_text()
        except PdfReadError:
            return None

    def ask(self, chat_id, question, model, progress, *, doc_id=None, answer_mode=None):
        question = question.strip()
        if not question or len(question) > 2000:
            raise ValueError("Введите вопрос длиной от 1 до 2000 символов.")
        if chat_id:
            self._require_chat(chat_id)
        document_ids = None
        if doc_id is not None:
            if not any(d["doc_id"] == doc_id for d in self.documents()):
                raise ValueError("Выбранный документ больше не находится в базе.")
            document_ids = [doc_id]
        mode = answer_mode or self.settings()["answer_mode"]
        from safe_demo_mode import allowed_mode
        allowed_mode(mode)
        records_only = False
        if mode == "automatic":
            from automatic_answer import discover_automatic, plan_question
            discovered = discover_automatic(self.store, question, document_ids)
            records_only = plan_question(question).route == "records"
        else:
            discovered = discover_documents(self.store, question, document_ids=document_ids)
            if discovered is not None and mode == "structured":
                from structured_answer import split_question
                if len(split_question(question)) > 1:
                    discovered = None
        if self.store.chunks and discovered is None and not records_only:
            self._embedding(progress)
            if self.store.reranker is None:
                progress("Загружаю модель уточнения поиска…")
                if self.reranker_factory:
                    self.store.reranker = self.reranker_factory()
                else:
                    from sentence_transformers import CrossEncoder
                    self.store.reranker = CrossEncoder(RERANKER_MODEL, local_files_only=True)
        progress("Ищу выдержки в источниках…" if mode == "extractive" else
                 "Ищу источники и формирую ответ. Первый запуск модели может занять больше времени…")
        result = answer_question(self.store, self.client, model, question, document_ids=document_ids,
                                 diagnostics=True, mode=mode, progress=progress)
        result["library_id"] = self.library_id
        # Even an unanswered query must disclose unsearched PDF pages: no
        # relevant chunks may have been retrieved precisely because the page
        # has no text layer. Persist the warning alongside the chat turn.
        incomplete = [record for record in self.documents()
                      if record.get("unindexed_pages")
                      and (doc_id is None or record["doc_id"] == doc_id)]
        if incomplete:
            result["index_warnings"] = [
                dict(source=record["source"], total_pages=record["total_pages"],
                     indexed_pages=record["indexed_pages"],
                     unindexed_pages=record["unindexed_pages"])
                for record in incomplete]
        if doc_id is not None:
            result["search_scope"] = next(d["source"] for d in self.documents() if d["doc_id"] == doc_id)
        with self.history:
            if not chat_id:
                chat_id = str(uuid.uuid4())
                self.history.execute("INSERT INTO chats VALUES (?, ?, ?)", (
                    chat_id, question.strip()[:60], datetime.now(timezone.utc).isoformat(),
                ))
            self.history.execute("INSERT INTO turns (chat_id, question, result) VALUES (?, ?, ?)", (
                chat_id, question, json.dumps(result, ensure_ascii=False),
            ))
        return dict(chat_id=chat_id, turns=self.turns(chat_id), chats=self.chats())

    def save_answer_mode(self, mode):
        from safe_demo_mode import allowed_mode
        allowed_mode(mode)
        if mode not in {"automatic", "grounded", "extractive", "selected", "structured"}:
            raise ValueError("Неизвестный режим ответа.")
        with self.history:
            self.history.execute("INSERT OR REPLACE INTO settings VALUES ('answer_mode_v2', ?)", (mode,))

    def export_chat(self, chat_id):
        from chat_export import export_turns
        self._require_chat(chat_id)
        return export_turns(self.turns(chat_id))

    def health(self):
        from app_health import inspect_health
        from safe_demo_mode import enabled
        return inspect_health(self.store, self.client, self.settings().get("model"),
                              generation_enabled=not enabled())
