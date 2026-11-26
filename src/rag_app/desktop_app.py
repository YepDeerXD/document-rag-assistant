"""Native Windows knowledge assistant. Run via Запустить.cmd; no HTTP server."""
import argparse
import gc
import json
import os
from pathlib import Path
import queue
import re
import sqlite3
import threading
import time
import tkinter as tk
from tkinter import ttk, filedialog, messagebox, simpledialog
from tkinter.scrolledtext import ScrolledText

from answering import AnswerError, DEFAULT_ANSWER_MODE
from document_store import IndexSyncError
from ingestion import IngestionError, MAX_DOCUMENT_BYTES, MAX_PDF_PAGES, MIB
from index_strategy import EVIDENCE, MULTIFORMAT, SECTIONS, STRUCTURED
from ollama_client import OllamaError
from record_selection import PAGE_SIZE, match_filter, selection_page, valid_filter
from app_model import APP_LLM_MODEL as DEFAULT_LLM_MODEL
from ui_formatting import (cited_page_number, extractive_mode_hint, location_label,
                           original_word_preview_link, present_answer,
                           quote_highlights, short_title)
from app_errors import UserActionError, record_incident
from safe_demo_mode import enabled as extractive_demo_enabled
from runtime_paths import default_data_root

ANSWER_MODES = {
    "automatic": "Анализ документов с источниками",
    "extractive": "Строгий режим · точные выдержки",
}
DEMO_EXTRACTIVE = extractive_demo_enabled()
VISIBLE_ANSWER_MODES = (
    {"extractive": ANSWER_MODES["extractive"]} if DEMO_EXTRACTIVE else ANSWER_MODES
)
INDEX_STRATEGIES = {
    EVIDENCE: "Разделы и связанные фрагменты",
    SECTIONS: "С сохранением разделов",
    STRUCTURED: "Структурное DOCX",
    MULTIFORMAT: "Структурное TXT, PDF и DOCX",
    "legacy": "Прежнее разбиение",
}


class KnowledgeApp:
    def __init__(self, root, data_root):
        self.root, self.data_root = root, data_root
        self.jobs, self.events = queue.Queue(), queue.Queue()
        self.busy, self.closing, self.chat_id = False, False, None
        self.buttons, self.docs, self.chat_rows = [], [], []
        self.model = tk.StringVar()
        self.scope = tk.StringVar(value="Вся библиотека")
        self.scope_ids = {"Вся библиотека": None}
        self.last_answer = ""
        self.answer_mode = tk.StringVar(value=ANSWER_MODES[
            "extractive" if DEMO_EXTRACTIVE else DEFAULT_ANSWER_MODE])
        self.active_library = tk.StringVar(value="Открываю библиотеку…")
        root.title("База знаний — локальный AI-ассистент")
        root.geometry("1180x800")
        root.minsize(1000, 700)
        root.configure(bg="#f4f7fc")
        style = ttk.Style()
        style.theme_use("clam")
        style.configure(".", font=("Segoe UI", 11), background="#f4f7fc", foreground="#172640")
        style.configure("TButton", padding=(14, 9), relief="flat", borderwidth=0, background="#e6edf8")
        style.map("TButton", background=[("active", "#d5e1f4"), ("disabled", "#edf1f6")],
                  foreground=[("disabled", "#94a3b8")])
        style.configure("Accent.TButton", background="#3167e3", foreground="white", font=("Segoe UI Semibold", 11))
        style.map("Accent.TButton", background=[("active", "#2452bd"), ("disabled", "#c6d4f1")], foreground=[("disabled", "#f8faff")])
        style.configure("TNotebook", borderwidth=0, tabmargins=(0, 0, 0, 0))
        style.configure("TNotebook.Tab", padding=(24, 12), borderwidth=0, background="#e8eef8", font=("Segoe UI Semibold", 11))
        style.map("TNotebook.Tab", background=[("selected", "#ffffff"), ("active", "#edf3ff")], foreground=[("selected", "#2359c4")])
        style.configure("TCombobox", padding=7, fieldbackground="white", arrowsize=16)
        style.map("TCombobox", fieldbackground=[("readonly", "white")], selectbackground=[("readonly", "#dbe8ff")], selectforeground=[("readonly", "#172640")])
        style.configure("Treeview", rowheight=42, borderwidth=0, background="white", fieldbackground="white", font=("Segoe UI", 11))
        style.configure("Treeview.Heading", font=("Segoe UI Semibold", 10), background="#e9eff8", padding=10, relief="flat")
        style.map("Treeview", background=[("selected", "#dce8ff")], foreground=[("selected", "#163b82")])
        top = ttk.Frame(root, padding=(24, 18))
        top.pack(fill="x")
        ttk.Label(top, text="База знаний", font=("Segoe UI Semibold", 24)).pack(side="left")
        ttk.Label(top, text=("Демо: поиск точных выдержек · проверяет человек"
                             if DEMO_EXTRACTIVE else "Ваши документы. Проверяемые ответы."),
                  foreground="#667892").pack(side="left", padx=24)
        ttk.Label(top, text="●  Локально", foreground="#25815a", font=("Segoe UI Semibold", 10)).pack(side="right")
        self.tabs = ttk.Notebook(root)
        self.tabs.pack(fill="both", expand=True, padx=20)
        chat = ttk.Frame(self.tabs, padding=14)
        docs = ttk.Frame(self.tabs, padding=14)
        settings = ttk.Frame(self.tabs, padding=24)
        administration = ttk.Frame(self.tabs, padding=24)
        self.tabs.add(chat, text="Чат")
        self.tabs.add(docs, text="Документы")
        self.tabs.add(administration, text="Базы и копии")
        self.tabs.add(settings, text="Настройки и помощь")
        self._build_chat(chat)
        self._build_docs(docs)
        self._build_settings(settings)
        self._build_administration(administration)
        footer = ttk.Frame(root, padding=(22, 12))
        footer.pack(fill="x", side="bottom", before=self.tabs)
        self.status = tk.StringVar(value="Открываю локальную базу…")
        ttk.Label(footer, textvariable=self.status, wraplength=850, foreground="#667892", font=("Segoe UI", 10)).pack(side="left")
        self.elapsed = tk.StringVar()
        ttk.Label(footer, textvariable=self.elapsed, foreground="#667892", font=("Segoe UI", 10)).pack(side="right", padx=10)
        self.progress = ttk.Progressbar(footer, mode="indeterminate", length=100)
        self.progress.pack(side="right")
        root.protocol("WM_DELETE_WINDOW", self.close)
        root.report_callback_exception = self._callback_error
        self._set_busy(True)
        # Retain the worker handle: Tk objects must not be destroyed while a
        # Python worker still holds the application/its StringVars.
        self._worker_thread = threading.Thread(target=self._worker, daemon=True)
        self._worker_thread.start()
        root.after(100, self._poll)

    def button(self, parent, text, command, **kwargs):
        button = ttk.Button(parent, text=text, command=command, **kwargs)
        self.buttons.append(button)
        return button

    def _build_chat(self, frame):
        sidebar = tk.Frame(frame, width=235, bg="#14243d", padx=14, pady=16)
        sidebar.pack(side="left", fill="y", padx=(0, 20))
        sidebar.pack_propagate(False)
        tk.Label(sidebar, text="ВАШИ ДИАЛОГИ", bg="#14243d", fg="#99afce",
                 font=("Segoe UI Semibold", 9), anchor="w").pack(fill="x", pady=(0, 14))
        self.button(sidebar, "＋ Новый диалог", self.new_chat, style="Accent.TButton").pack(fill="x", pady=(0, 16))
        self.history_list = tk.Listbox(sidebar, width=23, font=("Segoe UI", 11),
                                      bg="#14243d", fg="#e4edfb", selectbackground="#2a466d",
                                      selectforeground="white", highlightthickness=0, borderwidth=0,
                                      relief="flat", exportselection=False, activestyle="none")
        self.history_list.pack(fill="both", expand=True)
        self.history_list.bind("<<ListboxSelect>>", self.load_chat)
        self.button(sidebar, "Удалить диалог", self.delete_chat).pack(fill="x", pady=(16, 0))
        main = ttk.Frame(frame)
        main.pack(side="left", fill="both", expand=True)
        ttk.Label(main, text=("Найдём выдержки в ваших документах"
                              if DEMO_EXTRACTIVE else "Обсудим ваши документы"),
                  font=("Segoe UI Semibold", 18)).pack(anchor="w")
        ttk.Label(main, textvariable=self.active_library, foreground="#667892", font=("Segoe UI", 10)).pack(anchor="w", pady=(4, 0))
        toolbar = ttk.Frame(main)
        toolbar.pack(fill="x", pady=(12, 12))
        models = ttk.Frame(toolbar)
        models.pack(side="left", padx=(0, 14))
        ttk.Label(models, text="МОДЕЛЬ", foreground="#6b7e98", font=("Segoe UI Semibold", 9)).pack(anchor="w", pady=(0, 4))
        self.chat_model_box = ttk.Combobox(models, textvariable=self.model, state="readonly", width=23)
        self.chat_model_box.pack()
        scope = ttk.Frame(toolbar)
        scope.pack(side="left", fill="x", expand=True)
        ttk.Label(scope, text="ИСКАТЬ В ДОКУМЕНТАХ", foreground="#6b7e98", font=("Segoe UI Semibold", 9)).pack(anchor="w", pady=(0, 4))
        self.scope_box = ttk.Combobox(scope, textvariable=self.scope, state="readonly", values=["Вся библиотека"])
        self.scope_box.pack(fill="x")
        mode_row = ttk.Frame(main)
        mode_row.pack(fill="x", pady=(0, 10))
        ttk.Label(mode_row, text="Режим", foreground="#667892").pack(side="left", padx=(0, 10))
        self.answer_mode_box = ttk.Combobox(
            mode_row, textvariable=self.answer_mode,
            state="disabled" if DEMO_EXTRACTIVE else "readonly", width=38,
            values=list(VISIBLE_ANSWER_MODES.values()))
        self.answer_mode_box.pack(side="left")
        self.answer_mode_box.bind("<<ComboboxSelected>>", self.save_answer_mode)
        if DEMO_EXTRACTIVE:
            ttk.Label(mode_row, text="Без генерации ответа · проверьте исходный пункт",
                      foreground="#9b5d24").pack(side="left", padx=(12, 0))
        self.conversation = ScrolledText(main, height=8, wrap="word", font=("Segoe UI", 12),
                                         padx=24, pady=22, relief="flat", bg="white", fg="#243550", state="disabled",
                                         highlightthickness=1, highlightbackground="#e1e8f3", spacing1=4, spacing3=8)
        self.conversation.pack(fill="both", expand=True)
        self.conversation.tag_configure("question", foreground="#2459c0", background="#eef4ff", font=("Segoe UI Semibold", 12),
                                        lmargin1=12, lmargin2=12, spacing1=12, spacing3=14)
        self.conversation.tag_configure("notice", foreground="#7a8ba4", font=("Segoe UI", 9))
        question_label = ttk.Label(main, text="ВАШ ВОПРОС", foreground="#6b7e98", font=("Segoe UI Semibold", 9))
        question_label.pack(anchor="w", pady=(12, 5))
        self.question = tk.Text(main, height=2, wrap="word", font=("Segoe UI", 12), padx=14, pady=12,
                                bg="white", fg="#172640", relief="flat", highlightthickness=1,
                                highlightbackground="#d5dfef", highlightcolor="#3167e3", insertbackground="#3167e3")
        self.question.pack(fill="x", pady=(0, 8))
        self.question.bind("<Control-Return>", lambda _: self.ask())
        self.root.bind("<Control-l>", lambda _: self.question.focus_set())
        controls = ttk.Frame(main)
        controls.pack(side="bottom", fill="x", before=self.conversation)
        self.button(controls, "Отправить  →", self.ask, style="Accent.TButton").pack(side="right")
        self.question.pack_configure(side="bottom", before=self.conversation)
        question_label.pack_configure(side="bottom", before=self.conversation)
        ttk.Label(controls, text="Ctrl+Enter · Сверяйте с источниками", foreground="#7a8ba4", font=("Segoe UI", 9)).pack(side="left")
        self.button(controls, "Копировать ответ", self.copy_answer).pack(side="left", padx=12)
        self.button(sidebar, "Экспорт диалога…", self.export_chat).pack(fill="x", pady=(8, 0))
        self.show_turns([])

    def _build_docs(self, frame):
        ttk.Label(frame, text="Библиотека документов", font=("Segoe UI Semibold", 17)).pack(anchor="w")
        ttk.Label(frame, text=f"TXT, PDF с текстом и DOCX · до {MAX_DOCUMENT_BYTES // MIB} МиБ на файл · PDF до {MAX_PDF_PAGES} стр.",
                  foreground="#5a6678").pack(anchor="w", pady=(6, 14))
        toolbar = ttk.Frame(frame)
        toolbar.pack(fill="x", pady=(0, 12))
        for label, method in [("Добавить файлы…", self.add_files), ("Заменить…", self.replace_file),
                              ("Посмотреть текст", self.preview_doc), ("Удалить из базы", self.delete_doc)]:
            self.button(toolbar, label, method).pack(side="left", padx=(0, 8))
        catalog = Path(__file__).resolve().parent / "documents" / "rag-benchmark"
        if (catalog / "README.md").is_file():
            self.button(toolbar, "Папка корпуса ↗", lambda: os.startfile(catalog)).pack(side="right")
        self.doc_tree = ttk.Treeview(frame, columns=("name", "source", "date", "pages", "count"),
                                     show="headings", selectmode="browse")
        for column, title, width in [("name", "Файл", 230), ("source", "Источник", 260),
                                     ("date", "Добавлен (UTC)", 150), ("pages", "Страницы PDF", 108),
                                     ("count", "Фрагменты", 95)]:
            self.doc_tree.heading(column, text=title)
            self.doc_tree.column(column, width=width)
        self.doc_tree.pack(fill="both", expand=True)
        self.doc_tree.bind("<Double-1>", lambda _: self.preview_doc())
        self.doc_count = tk.StringVar(value="Документов: 0")
        ttk.Label(frame, textvariable=self.doc_count).pack(anchor="w", pady=10)
        ttk.Label(frame, text="Повторный файл не создаёт копию. Замена сохраняет ID документа. Исходные файлы не удаляются.\n"
                  "Сканированные PDF требуют OCR; пустые страницы PDF тоже отклоняются.",
                  foreground="#667085", wraplength=1000).pack(anchor="w")

    def _build_settings(self, frame):
        frame = self.scrollable(frame)
        ttk.Label(frame, text=("Поиск без генерации" if DEMO_EXTRACTIVE else "Локальная модель"),
                  font=("Segoe UI Semibold", 17)).pack(anchor="w")
        ttk.Label(frame, text=(
            "В демонстрации работают только точные выдержки. Для ответов Ollama и Qwen не вызываются."
            if DEMO_EXTRACTIVE else
            "Используется только Qwen3.5 4B через локальную Ollama. Автоматическая загрузка отключена."),
                  wraplength=850).pack(anchor="w", pady=(8, 16))
        row = ttk.Frame(frame)
        row.pack(anchor="w")
        self.model_box = ttk.Combobox(row, textvariable=self.model,
                                      state="disabled" if DEMO_EXTRACTIVE else "readonly", width=38)
        self.model_box.pack(side="left", padx=(0, 10))
        if not DEMO_EXTRACTIVE:
            self.button(row, "Обновить список", self.refresh_models).pack(side="left", padx=(0, 10))
            self.button(row, "Сохранить выбор", self.save_model).pack(side="left")
        self.model_notice = tk.StringVar(value=(
            "Qwen не требуется для режима выдержек." if DEMO_EXTRACTIVE else "Проверяю Ollama…"))
        ttk.Label(frame, textvariable=self.model_notice, wraplength=950).pack(anchor="w", pady=12)
        support = ttk.Frame(frame)
        support.pack(anchor="w", pady=(0, 12))
        self.button(support, "Проверить систему", self.check_health).pack(side="left", padx=(0, 10))
        self.button(support, "Сохранить отчёт для поддержки…", self.export_health).pack(side="left")
        ttk.Separator(frame).pack(fill="x", pady=14)
        ttk.Label(frame, text="Как пользоваться", font=("Segoe UI Semibold", 15)).pack(anchor="w")
        ttk.Label(frame, text=((
            "1. Откройте вкладку «Документы» и добавьте публичные PDF или DOCX.\n"
            "2. Выберите один конкретный документ над чатом.\n"
            "3. Задайте вопрос и прочитайте исходные выдержки.\n"
            "4. Проверьте все условия и исключения в оригинале.\n\n"
            "Поиск не формирует итоговых ответов. Найденная выдержка не доказывает полноты."
            ) if DEMO_EXTRACTIVE else
            "1. Откройте Ollama.\n2. На вкладке «Документы» добавьте файлы.\n"
                  "3. Задайте конкретный вопрос в чате. Нажмите на источник рядом с ответом, чтобы увидеть цитату.\n"
                  "4. Если сведений недостаточно, добавьте подходящий документ или уточните вопрос.\n\n"
                  "История сохраняется только на этом компьютере. Каждый вопрос обрабатывается отдельно: "
                  "для продолжения повторите нужные имена и условия. Источники в истории — снимок версии на момент ответа.\n\n"
                  "LLM может ошибаться даже при наличии настоящей цитаты. Проверяйте важные выводы.\n"
                  "Первый ответ требует загрузки модели в память; окно остаётся доступным. Тайм-аут — 180 секунд.\n"
                  "Модель приложения: Qwen3.5 4B.") +
                  f"\n\nДанные приложения: {self.data_root}\nСетевой сервер приложения не запускается.",
                  wraplength=950, justify="left").pack(anchor="w", pady=12)

    def scrollable(self, container):
        canvas = tk.Canvas(container, highlightthickness=0, bg="#f4f7fc")
        scrollbar = ttk.Scrollbar(container, orient="vertical", command=canvas.yview)
        scrollbar.pack(side="right", fill="y")
        canvas.pack(side="left", fill="both", expand=True)
        canvas.configure(yscrollcommand=scrollbar.set)
        frame = ttk.Frame(canvas)
        window_id = canvas.create_window((0, 0), window=frame, anchor="nw")
        frame.bind("<Configure>", lambda e: canvas.configure(scrollregion=canvas.bbox("all")))
        canvas.bind("<Configure>", lambda e: canvas.itemconfigure(window_id, width=e.width))
        def scroll(event):
            widget = event.widget
            if isinstance(widget, ttk.Combobox):
                return
            while widget is not None:
                if widget == container:
                    canvas.yview_scroll(-int(event.delta / 120), "units")
                    return "break"
                widget = getattr(widget, "master", None)
        self.root.bind("<MouseWheel>", scroll, add="+")
        return frame

    def _build_administration(self, frame):
        frame = self.scrollable(frame)
        ttk.Label(frame, text="Библиотеки и сохранность данных", font=("Segoe UI Semibold", 18)).pack(anchor="w")
        self.library_notice = tk.StringVar(value="Открываю библиотеку…")
        ttk.Label(frame, textvariable=self.library_notice, wraplength=1000).pack(anchor="w", pady=(12, 18))
        demo = ttk.Frame(frame)
        demo.pack(fill="x", pady=(0, 18))
        self.button(demo, "Открыть демонстрацию", self.create_demo, style="Accent.TButton").pack(side="left", padx=(0, 14))
        ttk.Label(demo, text="Готовые инструкции вымышленной компании. Ваша база сохранится.",
                  wraplength=580, foreground="#667892").pack(side="left")
        row = ttk.Frame(frame)
        row.pack(fill="x")
        self.library_choice = tk.StringVar()
        self.library_box = ttk.Combobox(row, textvariable=self.library_choice, state="readonly", width=48)
        self.library_box.pack(side="left", padx=(0, 10))
        self.button(row, "Открыть библиотеку", self.switch_library).pack(side="left")
        self.button(row, "Переименовать…", self.rename_library).pack(side="left", padx=8)
        self.button(row, "Открыть папку", self.open_library_folder).pack(side="left")
        ttk.Label(frame, text="Разбиение для новой библиотеки или копии",
                  font=("Segoe UI Semibold", 14)).pack(anchor="w", pady=(24, 8))
        row = ttk.Frame(frame)
        row.pack(fill="x")
        self.strategy_choice = tk.StringVar(value=INDEX_STRATEGIES[EVIDENCE])
        self.strategy_box = ttk.Combobox(row, textvariable=self.strategy_choice, state="readonly",
                                        values=list(INDEX_STRATEGIES.values()), width=30)
        self.strategy_box.pack(side="left", padx=(0, 10))
        self.button(row, "Создать и открыть", self.create_library).pack(side="left")
        ttk.Label(frame, text="Новый вариант сохраняет заголовки Word и разметку заголовков в DOCX и TXT. PDF делится по страницам.\n"
                  "Разбиение применяется при создании отдельной библиотеки или копии.",
                  wraplength=950, foreground="#667892").pack(anchor="w", pady=10)
        ttk.Separator(frame).pack(fill="x", pady=18)
        ttk.Label(frame, text="Переход существующей библиотеки", font=("Segoe UI Semibold", 14)).pack(anchor="w")
        ttk.Label(frame, text="Предпросмотр → резервная копия → отдельная новая база → ваш выбор, открывать ли её.\n"
                  "Прежняя библиотека сохраняется. Для старых загрузок нужна папка с исходными файлами.",
                  wraplength=950).pack(anchor="w", pady=10)
        self.button(frame, "Подготовить копию с выбранным разбиением…", self.preview_copy).pack(anchor="w")
        row = ttk.Frame(frame)
        row.pack(fill="x", pady=(24, 10))
        self.button(row, "Создать резервную копию…", self.make_backup).pack(side="left", padx=(0, 12))
        self.button(row, "Восстановить копию…", self.restore_backup).pack(side="left")
        ttk.Label(frame, text="Копия включает текущую библиотеку, векторы, историю и настройки. В новых базах сохраняются\n"
                  "также оригинальные файлы; в старых — только извлечённый текст. Восстановление создаёт отдельный каталог.\n"
                  "Резервные копии содержат ваши документы и не шифруются: выбирайте личную локальную папку.",
                  wraplength=1000, foreground="#667892").pack(anchor="w", pady=8)

    def set_libraries(self, value):
        self.library_ids = {row["label"]: row["id"] for row in value["rows"]}
        self.library_details = {row["id"]: row for row in value["rows"]}
        self.library_box.configure(values=list(self.library_ids))
        self.library_choice.set(next((label for label, key in self.library_ids.items() if key == value["active"]), ""))
        strategy = INDEX_STRATEGIES[value["strategy"]]
        self.library_notice.set(f"Открыта: {self.library_choice.get()} · {strategy}")
        self.active_library.set(self.library_notice.get())
        self.active_library_id = value["active"]

    def apply_library_state(self, value):
        self.new_chat()
        self.set_documents(value["documents"])
        self.set_libraries(value["libraries"])
        self.set_chats(value["chats"])

    def switch_library(self):
        key = self.library_ids.get(self.library_choice.get())
        if key:
            self.submit(lambda s, p: s.switch_library(key), self.apply_library_state)

    def create_library(self):
        strategy = self.index_strategy()
        name = simpledialog.askstring("Новая библиотека", "Название библиотеки и её папки", parent=self.root)
        if name is not None:
            self.submit(lambda s, p: s.create_library(strategy, p, name=name), self.apply_library_state)

    def rename_library(self):
        key = self.library_ids.get(self.library_choice.get())
        if not key:
            return
        if key == "knowledge_base":
            messagebox.showinfo("Основная база", "Переименовать можно дополнительные библиотеки.", parent=self.root)
            return
        name = simpledialog.askstring("Переименование", "Новое название библиотеки и её папки",
                                      initialvalue=self.library_details[key]["name"], parent=self.root)
        if name is not None:
            self.submit(lambda s, p: s.rename_library(key, name), self.set_libraries)

    def open_library_folder(self):
        key = self.library_ids.get(self.library_choice.get())
        if key:
            try:
                os.startfile(self.library_details[key]["path"])
            except OSError:
                messagebox.showinfo("Папка библиотеки", "Папку открыть не удалось.", parent=self.root)

    def index_strategy(self):
        return next(key for key, label in INDEX_STRATEGIES.items() if label == self.strategy_choice.get())

    def create_demo(self):
        def done(value):
            self.apply_library_state(value)
            self.tabs.select(0)
            self.question.insert("1.0", "За сколько минут нужно впервые ответить на критическую заявку?")
            self.status.set("Демо готово. Задайте вопрос или выберите режим точных выдержек.")
        self.submit(lambda s, p: s.create_demo(p), done)

    def preview_copy(self):
        strategy = self.index_strategy()
        folder = filedialog.askdirectory(title="Папка с оригиналами (Отмена — использовать сохранённые в базе)")
        self.submit(lambda s, p: s.preview_copy([folder] if folder else [], p, strategy=strategy), self.show_copy_preview)

    def show_copy_preview(self, value):
        window = tk.Toplevel(self.root)
        window.title("Предпросмотр копии библиотеки")
        window.geometry("850x580")
        ttk.Label(window, text=f"{INDEX_STRATEGIES[value['strategy']]} · Фрагменты {value['old_chunks']} → {value['new_chunks']}",
                  padding=14).pack(anchor="w")
        box = ScrolledText(window, wrap="word", font=("Segoe UI", 11), padx=14, pady=14)
        box.pack(fill="both", expand=True, padx=14)
        for doc in value["documents"]:
            box.insert("end", f"{doc['filename']}: {doc['old_chunks']} → {doc['new_chunks']}\n{doc['error']}\n\n")
        box.configure(state="disabled")
        def create():
            name = simpledialog.askstring("Копия библиотеки", "Название копии и её папки", parent=window)
            if name is not None:
                window.destroy()
                self.submit(lambda s, p: s.build_copy(value["token"], p, name=name), self.copy_created)
        ttk.Button(window, text="Создать отдельную копию с резервированием", command=create,
                   state="normal" if value["ready"] else "disabled").pack(pady=14)

    def copy_created(self, value):
        self.set_libraries(value["libraries"])
        if messagebox.askyesno("Копия готова", f"Документов: {value['result']['documents']}. "
                              f"Фрагментов: {value['result']['chunks']}.\n"
                              f"Резервная копия: {value['backup']['path']}\n\nОткрыть новую библиотеку?", parent=self.root):
            self.submit(lambda s, p: s.switch_library(value["key"]), self.apply_library_state)

    def make_backup(self):
        folder = filedialog.askdirectory(title="Куда сохранить резервную копию")
        if folder and messagebox.askyesno(
            "Сохранение резервной копии",
            "Копия содержит исходные документы и историю вопросов в обычных "
            "SQLite-файлах БЕЗ шифрования. Не помещайте её в общедоступную "
            "папку и не передавайте третьим лицам.\n\n"
            "Сохранить копию в выбранном каталоге?",
            parent=self.root,
        ):
            self.submit(lambda s, p: s.backup(folder), lambda result: messagebox.showinfo(
                "Копия проверена", f"Сохранено: {result['path']}\nДокументов: {result['documents']}. "
                f"Фрагментов: {result['chunks']}.", parent=self.root))

    def restore_backup(self):
        backup = filedialog.askdirectory(title="Папка резервной копии с backup.json")
        if not backup:
            return
        parent = filedialog.askdirectory(title="Где создать отдельный восстановленный каталог")
        if parent:
            self.submit(lambda s, p: s.restore(backup, parent), self.restore_created)

    def restore_created(self, value):
        if messagebox.askyesno("Восстановлено", f"Данные проверены: {value['path']}\n"
                              "Открыть восстановленное приложение в отдельном окне?", parent=self.root):
            import subprocess
            import sys
            command = [sys.executable]
            if not getattr(sys, "frozen", False):
                command.append(str(Path(__file__).resolve()))
            command.extend(["--data-root", value["path"]])
            subprocess.Popen(command,
                             creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))

    def _worker(self):
        service = None
        try:
            from desktop_service import DesktopService
            service = DesktopService(self.data_root)
            try:
                models, warning = service.models(), ""
            except OllamaError as exc:
                models, warning = [], str(exc)
            self.events.put(("init", (service.documents(), service.chats(), models, service.settings(), warning)))
            self.events.put(("libraries", service.libraries()))
            while True:
                job = self.jobs.get()
                if job is None:
                    break
                function, callback = job
                try:
                    value = function(service, lambda text: self.events.put(("status", text)))
                    self.events.put(("result", (callback, value)))
                except (AnswerError, OllamaError, IngestionError, IndexSyncError, UserActionError) as exc:
                    self.events.put(("error", str(exc)))
                except (ValueError, OSError, RuntimeError, sqlite3.Error) as exc:
                    reference = record_incident(self.data_root, exc)
                    self.events.put(("error", "Операция не выполнена. Проверьте файл, кеш моделей и доступ к базе. "
                                      f"При ошибке индекса перезапустите приложение. Код для поддержки: {reference}"))
                except Exception as exc:
                    reference = record_incident(self.data_root, exc)
                    self.events.put(("error", f"Не удалось завершить операцию. Перезапустите приложение. Код для поддержки: {reference}"))
        except Exception as exc:
            reference = record_incident(self.data_root, exc, "startup")
            self.events.put(("fatal", "Не удалось открыть базу. Закройте другие экземпляры приложения "
                              f"и проверьте доступ к каталогу данных. Код для поддержки: {reference}"))
        finally:
            try:
                if service:
                    service.close()
            except Exception as exc:
                # A failed cleanup must not strand the Tk event loop waiting
                # for the worker's terminal notification.
                try:
                    reference = record_incident(self.data_root, exc, "shutdown")
                    self.events.put(("error", f"Не удалось закрыть хранилище. Код для поддержки: {reference}"))
                except Exception:
                    pass
            finally:
                self.events.put(("closed", None))

    def _poll(self):
        try:
            while True:
                kind, value = self.events.get_nowait()
                if kind == "status":
                    self.status.set(value)
                elif kind == "libraries":
                    self.set_libraries(value)
                elif kind == "init":
                    docs, chats, models, settings, warning = value
                    self.set_documents(docs)
                    self.set_chats(chats)
                    self.set_models(models, settings.get("model", ""))
                    self.answer_mode.set(ANSWER_MODES.get(settings.get("answer_mode"), ANSWER_MODES[DEFAULT_ANSWER_MODE]))
                    if warning:
                        self.model_notice.set(warning)
                    self._set_busy(False)
                elif kind == "result":
                    callback, result = value
                    self._set_busy(False)
                    callback(result)
                elif kind in {"error", "fatal"}:
                    self._set_busy(False)
                    messagebox.showerror("Не удалось завершить", value, parent=self.root)
                    if kind == "fatal":
                        self.closing = True
                elif kind == "closed":
                    worker = getattr(self, "_worker_thread", None)
                    if worker is not None and worker is not threading.current_thread():
                        # The worker enqueues 'closed' in its finally block,
                        # just before Thread.run actually returns. Joining
                        # avoids a Tcl interpreter being collected from the
                        # worker thread during the final Tk teardown.
                        worker.join(timeout=0.1)
                        if worker.is_alive():
                            # Do not destroy Tk or spin in the current UI
                            # callback if the worker has not finished yet.
                            self.events.put(("closed", None))
                            self.root.after(75, self._poll)
                            return
                    # A running ttk progressbar owns a repeating Tk `after`
                    # callback. Cancel it before destroying the interpreter:
                    # otherwise it can fire after close and log a TclError.
                    self.progress.stop()
                    self.root.destroy()
                    # Finalize leftover Tk Variable cycles on this UI thread,
                    # not on a later worker's unrelated garbage collection.
                    gc.collect()
                    return
                if self.closing and not self.busy:
                    self.jobs.put(None)
                    self._set_busy(True)
        except queue.Empty:
            pass
        if self.busy:
            self.elapsed.set(f"{int(time.monotonic() - self.busy_started)} с")
        self.root.after(100, self._poll)

    def _set_busy(self, value):
        self.busy = value
        for button in self.buttons:
            button.configure(state="disabled" if value else "normal")
        self.model_box.configure(state="disabled" if value or DEMO_EXTRACTIVE else "readonly")
        self.chat_model_box.configure(state="disabled" if value or DEMO_EXTRACTIVE else "readonly")
        self.scope_box.configure(state="disabled" if value else "readonly")
        self.library_box.configure(state="disabled" if value else "readonly")
        self.strategy_box.configure(state="disabled" if value else "readonly")
        self.answer_mode_box.configure(state="disabled" if value or DEMO_EXTRACTIVE else "readonly")
        if value:
            self.busy_started = time.monotonic()
            self.progress.start(15)
        else:
            self.elapsed.set("")
            self.progress.stop()
            self.status.set("Готово · локальный режим")

    def submit(self, function, callback):
        if self.busy or self.closing:
            return
        self._set_busy(True)
        self.status.set("Выполняю…")
        self.jobs.put((function, callback))

    def set_models(self, models, preferred=""):
        self.model_box.configure(values=models)
        self.chat_model_box.configure(values=models)
        preferred = preferred or self.model.get()
        self.model.set(preferred if preferred in models else (
            DEFAULT_LLM_MODEL if DEFAULT_LLM_MODEL in models else (models[0] if models else "")))
        self.model_notice.set(
            "Демо выдержек: генерация Qwen отключена; Ollama не нужна для ответа."
            if DEMO_EXTRACTIVE else
            (f"Локальных моделей: {len(models)}" if models
             else "Ollama недоступна или нет локальных моделей. Откройте Ollama и обновите список."))

    def refresh_models(self):
        self.submit(lambda s, p: s.models(), self.set_models)

    def save_model(self):
        name = self.model.get()
        self.submit(lambda s, p: s.save_model(name), lambda _: self.status.set("Модель сохранена"))

    def save_answer_mode(self, _=None):
        mode = next(key for key, label in VISIBLE_ANSWER_MODES.items() if label == self.answer_mode.get())
        self.submit(lambda s, p: s.save_answer_mode(mode), lambda _: self.status.set("Режим ответа сохранён"))

    def check_health(self):
        from app_health import format_health
        self.submit(lambda s, p: s.health(), lambda report: self.text_window("Состояние приложения", format_health(report)))

    def export_health(self):
        def done(report):
            path = filedialog.asksaveasfilename(title="Отчёт без документов и вопросов", defaultextension=".json",
                                               initialfile="Состояние приложения.json", filetypes=[("JSON", "*.json")])
            if path:
                Path(path).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
                self.status.set("Отчёт сохранён без документов, вопросов и путей")
        self.submit(lambda s, p: s.health(), done)

    def export_chat(self):
        if not self.chat_id:
            messagebox.showinfo("Экспорт", "Откройте сохранённый диалог.", parent=self.root)
            return
        chat_id = self.chat_id
        def done(text):
            path = filedialog.asksaveasfilename(title="Сохранить диалог с цитатами", defaultextension=".txt",
                                               initialfile="Диалог.txt", filetypes=[("Текст", "*.txt")])
            if path:
                Path(path).write_text(text, encoding="utf-8")
                self.status.set("Диалог и ссылки на источники сохранены")
        self.submit(lambda s, p: s.export_chat(chat_id), done)

    def _callback_error(self, exc_type, exc, traceback):
        reference = record_incident(self.data_root, exc, "interface")
        messagebox.showerror("Ошибка интерфейса", "Не удалось выполнить действие. "
                             f"Код для поддержки: {reference}", parent=self.root)

    def set_documents(self, docs):
        self.docs = docs
        self.doc_tree.delete(*self.doc_tree.get_children())
        for doc in docs:
            pages = doc.get("indexed_pages", "—")
            if doc.get("unindexed_pages"):
                pages = f"{pages}/{doc['total_pages']} (!)"
            self.doc_tree.insert("", "end", iid=doc["doc_id"], values=(doc["filename"], doc["source"],
                doc["added_at"][:16].replace("T", " "), pages, len(doc["chunk_ids"])))
        self.doc_count.set(f"Документов: {len(docs)}")
        scope_ids = {"Вся библиотека": None}
        for index, doc in enumerate(docs, 1):
            label = short_title(doc["source"], 52)
            if label in scope_ids:
                label += f" ({index})"
            scope_ids[label] = doc["doc_id"]
        self.scope_ids = scope_ids
        self.scope_box.configure(values=list(scope_ids))
        if self.scope.get() not in scope_ids:
            self.scope.set("Вся библиотека")

    def set_chats(self, chats):
        self.chat_rows = chats
        self.history_list.delete(0, "end")
        for chat in chats:
            self.history_list.insert("end", short_title(chat["title"], 26))

    def new_chat(self):
        self.chat_id = None
        self.scope.set("Вся библиотека")
        self.history_list.selection_clear(0, "end")
        self.show_turns([])
        self.question.delete("1.0", "end")

    def load_chat(self, _=None):
        if self.busy or not self.history_list.curselection():
            return
        self.chat_id = self.chat_rows[self.history_list.curselection()[0]]["id"]
        chat_id = self.chat_id
        self.submit(lambda s, p: s.turns(chat_id), self.show_turns)

    def delete_chat(self):
        chat_id = self.chat_id
        if not chat_id:
            messagebox.showinfo("Диалог", "Выберите сохранённый диалог.")
            return
        if not messagebox.askyesno("Удалить диалог?", "Вопросы, ответы и сохранённые цитаты этого диалога будут удалены. Документы останутся в базе."):
            return
        def done(chats):
            self.new_chat()
            self.set_chats(chats)
        self.submit(lambda s, p: s.delete_chat(chat_id), done)

    def show_turns(self, turns):
        def valid_selection(selection):
            if not isinstance(selection, dict):
                return False
            headers = selection.get("headers")
            if (not isinstance(headers, list) or not headers
                    or any(not isinstance(header, str) for header in headers)
                    or not isinstance(selection.get("rows"), list)
                    or not isinstance(selection.get("unknown"), list)):
                return False
            identifiers = set()
            for row in [*selection["rows"], *selection["unknown"]]:
                if not isinstance(row, dict) or not isinstance(row.get("values"), list):
                    return False
                if (len(row["values"]) != len(headers)
                        or any(not isinstance(value, str) for value in row["values"])):
                    return False
                source = row.get("source")
                if (not isinstance(source, dict)
                        or any(not isinstance(source.get(key), str)
                               for key in ("source", "location", "doc_id", "text"))):
                    return False
                identifier = source.get("id")
                if type(identifier) not in {int, str} or not str(identifier).strip():
                    return False
                if str(identifier) in identifiers:
                    return False
                identifiers.add(str(identifier))
            return True

        def renderable(turn):
            if not isinstance(turn, dict) or not isinstance(turn.get("question"), str):
                return False
            result = turn.get("result")
            if (not isinstance(result, dict)
                    or not isinstance(result.get("status"), str)
                    or not isinstance(result.get("text"), str)
                    or not isinstance(result.get("sources"), list)):
                return False
            if any(not isinstance(source, dict)
                   or not isinstance(source.get("source"), str)
                   or not isinstance(source.get("location"), str)
                   or not isinstance(source.get("doc_id"), str)
                   or not isinstance(source.get("text"), str)
                   or "id" not in source for source in result["sources"]):
                return False
            identifiers = [source["id"] for source in result["sources"]]
            if (any(type(identifier) not in {int, str} or not str(identifier).strip()
                    for identifier in identifiers)
                    or len({str(identifier) for identifier in identifiers}) != len(identifiers)):
                return False
            if any(key in result and not isinstance(result[key], str)
                   for key in ("answer_mode", "model", "search_scope", "excerpt_notice")):
                return False
            diagnostics = result.get("diagnostics", {})
            if (not isinstance(diagnostics, dict)
                    or ("part_statuses" in diagnostics and (
                        not isinstance(diagnostics["part_statuses"], list)
                        or any(not isinstance(status, str)
                               for status in diagnostics["part_statuses"])))):
                return False
            if "part_statuses" in result and (
                    not isinstance(result["part_statuses"], list)
                    or any(not isinstance(status, str)
                           for status in result["part_statuses"])):
                return False
            if "index_warnings" in result:
                warnings = result["index_warnings"]
                if (not isinstance(warnings, list)
                        or any(not isinstance(item, dict)
                               or not isinstance(item.get("source"), str)
                               or not isinstance(item.get("unindexed_pages"), list)
                               or any(type(page) is not int or page < 1
                                      for page in item["unindexed_pages"])
                               for item in warnings)):
                    return False
            overview = result.get("overview_sections")
            if overview:
                if (not isinstance(overview, list)
                        or not isinstance(result.get("overview_summary"), str)
                        or any(not isinstance(section, dict)
                               or not isinstance(section.get("title"), str)
                               or not isinstance(section.get("text"), str)
                               or not isinstance(section.get("source_ids"), list)
                               or ("preview" in section and not isinstance(section["preview"], str))
                               or ("status" in section and not isinstance(section["status"], str))
                               for section in overview)):
                    return False
                allowed_overview_ids = {str(identifier) for identifier in identifiers}
                if any(type(source_id) not in {int, str}
                       or str(source_id) not in allowed_overview_ids
                       for section in overview for source_id in section["source_ids"]):
                    return False
            if "selection" in result and not valid_selection(result["selection"]):
                return False
            if "claims" in result:
                if (not isinstance(result["claims"], list)
                        or any(not isinstance(claim, dict)
                               or type(claim.get("source_id")) not in {int, str}
                               or not isinstance(claim.get("quote"), str)
                               or ("supporting_evidence" in claim and (
                                   not isinstance(claim["supporting_evidence"], list)
                                   or any(not isinstance(proof, dict)
                                          or type(proof.get("source_id")) not in {int, str}
                                          or not isinstance(proof.get("quote"), str)
                                          for proof in claim["supporting_evidence"])))
                               for claim in result["claims"])):
                    return False
                source_ids = {str(identifier) for identifier in identifiers}
                if any(str(proof["source_id"]) not in source_ids
                       for claim in result["claims"]
                       for proof in [claim, *claim.get("supporting_evidence", [])]):
                    return False
            if "excerpt_notice" in result and (
                    not isinstance(result.get("claims"), list)
                    or any(not isinstance(claim, dict)
                           or "source_id" not in claim
                           or not isinstance(claim.get("quote"), str)
                           for claim in result["claims"])):
                return False
            return True

        self.last_answer = (turns[-1]["result"]["text"]
                            if turns and renderable(turns[-1]) else "")
        self.conversation.configure(state="normal")
        self.conversation.delete("1.0", "end")
        if not turns:
            self.conversation.insert("end", "Что хотите найти?\n", "question")
            self.conversation.insert("end", "\n")
            self.conversation.insert("end", ("В демо отображаются только выдержки из исходных файлов.\n"
                                             "Не воспринимайте найденное как готовый ответ: "
                                             "сверяйте условия и исключения.\n\n"
                                             if DEMO_EXTRACTIVE else "") +
                                     "Найдите файл или задайте вопрос по загруженным материалам.\n\n"
                                     "• «Покажи документы» — найти файлы в библиотеке\n"
                                     "• Конкретный вопрос — увидеть цитаты из источников\n\n"
                                     "Для поиска внутри одного файла выберите документ над чатом.")
        for index, turn in enumerate(turns):
            question = turn.get("question") if isinstance(turn, dict) else None
            self.conversation.insert("end", (question if isinstance(question, str)
                                             else "Вопрос не удалось прочитать") + "\n", "question")
            self.conversation.insert("end", "\n")
            if not renderable(turn):
                self.conversation.insert("end", "Сохранённый результат диалога повреждён или несовместим. "
                                         "Проверьте резервную копию; неполные цитаты не отображаются.\n\n", "notice")
                continue
            result = turn["result"]
            badges = {"answered": "ОТВЕТ МОДЕЛИ · проверьте выводы по источникам",
                      "excerpts": "ТОЧНЫЕ ВЫДЕРЖКИ · без генерации",
                      "documents": "НАЙДЕНЫ ДОКУМЕНТЫ", "insufficient": "ОТВЕТ НЕ ПОДТВЕРЖДЁН",
                      "partial": "ЧАСТИЧНЫЙ ОТВЕТ", "conflict": "РАСХОЖДЕНИЕ В ИСТОЧНИКАХ",
                      "clarify": "НУЖНО УТОЧНЕНИЕ", "records": "ПОЛНАЯ ВЫБОРКА",
                      "evidence": "НАЙДЕННЫЕ МАТЕРИАЛЫ", "empty": "НЕТ КОНТЕКСТА ДЛЯ ОТВЕТА"}
            if result.get("answer_mode") in {"selected", "structured"} and result["status"] == "answered":
                badges["answered"] = "ЦИТАТЫ ПО ВОПРОСУ · выбраны моделью"
            if result.get("answer_mode") == "structured":
                badges["insufficient"] = "НЕДОСТАТОЧНО ДАННЫХ"
            if result.get("answer_mode") == "automatic":
                badges.update(answered="АНАЛИЗ ПО ДОКУМЕНТАМ · проверьте выводы по источникам",
                              insufficient="АВТОМАТИЧЕСКИЙ ОТВЕТ НЕ ПОДТВЕРЖДЁН")
            self.conversation.insert("end", badges.get(result["status"], "РЕЗУЛЬТАТ") + "\n\n", "notice")
            if result.get("overview_sections"):
                self.conversation.insert("end", result["overview_summary"] + "\n\n")
                for part, section in enumerate(result["overview_sections"]):
                    label = {"partial": " · частично", "insufficient": " · подтверждения не хватило"}
                    self.result_link(f"overview-{index}-{part}", section["title"] + label.get(section.get("status"), "")
                                     + "   ·   Раскрыть ↗",
                                     lambda s=section, r=result: self.show_overview_section(s, r))
                    if section.get("preview"):
                        self.conversation.insert("end", section["preview"] + "\n\n")
                self.result_link(f"overview-diagnostic-{index}", "Как составлен обзор ↗",
                                 lambda r=result: self.show_diagnostics(r))
                self.conversation.insert("end", "\n")
                continue
            valid_ids = {str(source["id"]) for source in result["sources"]}
            summary, text = present_answer(result)
            if summary:
                self.conversation.insert("end", summary + "\n\n", "notice")
            strict_hint = extractive_mode_hint(result)
            if strict_hint:
                self.conversation.insert("end", strict_hint + "\n\n", "notice")
            start = self.conversation.index("end-1c")
            if "excerpt_notice" in result:
                self.conversation.insert("end", result["excerpt_notice"] + "\n\n")
                for claim in result["claims"]:
                    number = claim["source_id"]
                    self.conversation.insert("end", f"«{claim['quote']}» ")
                    self.conversation.insert("end", f"[{number}]", f"source-{index}-{number}")
                    self.conversation.insert("end", "\n\n")
            else:
                cursor = 0
                for match in re.finditer(r"\[(\d+)\]", text):
                    if match[1] in valid_ids:
                        self.conversation.insert("end", text[cursor:match.start()])
                        self.conversation.insert("end", match[0], f"source-{index}-{match[1]}")
                        cursor = match.end()
                self.conversation.insert("end", text[cursor:] + "\n\n")
            # Original Word paragraph IDs are not retrieval-card source IDs.
            # Offer a separate authenticated original-document link instead
            # of decorating them as citations to nonexistent card numbers.
            word_preview = original_word_preview_link(result)
            if word_preview:
                self.result_link(
                    f"original-word-{index}",
                    "Проверить исходные абзацы Word и открыть документ ↗",
                    lambda info=word_preview, r=result: self.text_window(
                        f"{info['filename']} · исходные пункты",
                        info["snapshot_text"],
                        doc_id=info["doc_id"],
                        library_id=r.get("library_id", "knowledge_base"),
                        source_hash=info["content_hash"],
                    ))
                self.conversation.insert("end", "\n")
            if "selection" in result:
                self.result_link(f"selection-{index}", "Открыть список, фильтры и сортировку ↗",
                                 lambda r=result: self.show_selection(r))
                self.conversation.insert("end", "\n")
            if not summary and result["status"] == "answered":
                paragraph_end = self.conversation.search("\n\n", start, stopindex="end", exact=True)
                if paragraph_end:
                    self.conversation.tag_add("answer-lead", start, paragraph_end)
                    self.conversation.tag_configure("answer-lead", font=("Segoe UI Semibold", 11))
            if result["sources"] and result["status"] in {"evidence", "insufficient"}:
                self.conversation.insert("end", "Кандидаты поиска — не подтверждённый ответ:\n", "notice")
            elif result["sources"]:
                self.conversation.insert("end", "ИСТОЧНИКИ\n", "notice")
            for source in result["sources"]:
                tag = f"source-{index}-{source['id']}"
                self.conversation.insert("end", f"  [{source['id']}] {short_title(source['source'], 62)}\n"
                                          f"       {location_label(source['location'])}   ·   Открыть ↗\n", tag)
                self.conversation.tag_configure(tag, foreground="#3167d4", underline=False, spacing1=5, spacing3=8,
                                                font=("Segoe UI", 10))
                self.conversation.tag_bind(tag, "<Button-1>", lambda e, s=source, r=result: self.show_source(s, r))
                self.conversation.tag_bind(tag, "<Enter>", lambda e: self.conversation.configure(cursor="hand2"))
                self.conversation.tag_bind(tag, "<Leave>", lambda e: self.conversation.configure(cursor="arrow"))
            scope = result.get("search_scope", "Вся библиотека")
            tag = f"diagnostic-{index}"
            self.conversation.insert("end", "Как найден ответ ↗\n", tag)
            self.conversation.tag_configure(tag, foreground="#3167d4", font=("Segoe UI", 10))
            self.conversation.tag_bind(tag, "<Button-1>", lambda e, r=result: self.show_diagnostics(r))
            self.conversation.insert("end", f"\n{result.get('model', 'Поиск документов')} · {short_title(scope, 58)}\n\n", "notice")
        self.conversation.configure(state="disabled")
        self.conversation.see("end")

    def result_link(self, tag, label, command):
        self.conversation.insert("end", label + "\n", tag)
        self.conversation.tag_configure(tag, foreground="#3167d4", spacing3=7)
        self.conversation.tag_bind(tag, "<Button-1>", lambda _: command())
        self.conversation.tag_bind(tag, "<Enter>", lambda _: self.conversation.configure(cursor="hand2"))
        self.conversation.tag_bind(tag, "<Leave>", lambda _: self.conversation.configure(cursor="arrow"))

    def show_overview_section(self, section, result):
        window = tk.Toplevel(self.root)
        window.title(section["title"])
        window.geometry("780x540")
        box = ScrolledText(window, wrap="word", font=("Segoe UI", 11), padx=16, pady=12)
        box.pack(fill="both", expand=True)
        box.insert("1.0", section["text"])
        box.configure(state="disabled")
        section_source_ids = {str(identifier) for identifier in section["source_ids"]}
        for source in result["sources"]:
            if str(source["id"]) in section_source_ids:
                ttk.Button(window, text=f"[{source['id']}] {short_title(source['source'], 58)} · "
                           f"{location_label(source['location'])}",
                           command=lambda s=source: self.show_source(s, result)).pack(fill="x", padx=12, pady=3)

    def show_selection(self, result):
        selection = result["selection"]
        headers = selection["headers"]
        window = tk.Toplevel(self.root)
        window.title("Записи из загруженных документов")
        window.geometry("970x590")
        toolbar, footer = ttk.Frame(window, padding=9), ttk.Frame(window, padding=9)
        toolbar.pack(fill="x")
        footer.pack(side="bottom", fill="x")
        ttk.Label(toolbar, text="Колонка").pack(side="left")
        column = ttk.Combobox(toolbar, values=headers, state="readonly", width=19)
        column.current(0)
        column.pack(side="left", padx=5)
        operations = {"содержит": ("text", "contains"), "равно": ("text", "eq"),
                      "не меньше": ("number", "gte"), "не больше": ("number", "lte")}
        operation = ttk.Combobox(toolbar, values=list(operations), state="readonly", width=11)
        operation.current(0)
        operation.pack(side="left", padx=3)
        criterion = ttk.Entry(toolbar, width=18)
        criterion.pack(side="left", padx=5)
        view_unknown = tk.BooleanVar(master=window)
        counter = tk.StringVar(master=window)
        ttk.Label(footer, textvariable=counter).pack(side="left")
        table_frame = ttk.Frame(window)
        table_frame.pack(fill="both", expand=True, padx=9)
        ids = [f"c{i}" for i in range(len(headers))]
        grid = ttk.Treeview(table_frame, columns=ids, show="headings", selectmode="browse")
        xbar = ttk.Scrollbar(table_frame, orient="horizontal", command=grid.xview)
        ybar = ttk.Scrollbar(table_frame, orient="vertical", command=grid.yview)
        grid.configure(xscrollcommand=xbar.set, yscrollcommand=ybar.set)
        ybar.pack(side="right", fill="y")
        xbar.pack(side="bottom", fill="x")
        grid.pack(fill="both", expand=True)
        offset, sort_column, descending, refinement = 0, None, False, None
        visible = {}

        def show_page(delta=0):
            nonlocal offset
            rows = selection["unknown"] if view_unknown.get() else selection["rows"]
            if refinement:
                field = refinement["column"]
                rows = [row for row in rows if match_filter(row["values"][field], refinement, headers[field]) is True]
            offset = max(0, min(offset + delta, max(0, ((len(rows) - 1) // PAGE_SIZE) * PAGE_SIZE)))
            page = selection_page(rows, sort_column, descending, offset)
            grid.delete(*grid.get_children())
            visible.clear()
            for row in page:
                key = str(row["source"]["id"])
                visible[key] = row
                grid.insert("", "end", iid=key, values=[short_title(value.replace("\n", " "), 90) for value in row["values"]])
            counter.set(f"Показано {offset + 1 if page else 0}–{offset + len(page)} из {len(rows)}")
            back.configure(state="normal" if offset else "disabled")
            more.configure(state="normal" if offset + len(page) < len(rows) else "disabled")

        def sort(index):
            nonlocal offset, sort_column, descending
            descending = not descending if sort_column == index else False
            sort_column, offset = index, 0
            show_page()

        def refine(reset=False):
            nonlocal offset, refinement
            if reset:
                criterion.delete(0, "end")
            value = criterion.get().strip()
            kind, op = operations[operation.get()]
            rule = dict(column=column.current(), kind=kind, op=op, value=value)
            if value and not valid_filter(rule, len(headers)):
                messagebox.showinfo("Фильтр", "Введите значение в формате выбранной колонки.", parent=window)
                return
            refinement = rule if value else None
            offset = 0
            show_page()

        def details(_=None):
            selected = grid.selection()
            if selected:
                self.show_source(visible[selected[0]]["source"], result)

        for index, (key, header) in enumerate(zip(ids, headers)):
            grid.heading(key, text=header, command=lambda i=index: sort(i))
            grid.column(key, width=140, minwidth=95, stretch=False)
        ttk.Button(toolbar, text="Применить фильтр", command=refine).pack(side="left", padx=3)
        ttk.Button(toolbar, text="Сбросить", command=lambda: refine(True)).pack(side="left", padx=3)
        ttk.Checkbutton(toolbar, text=f"Требуют проверки ({len(selection['unknown'])})", variable=view_unknown,
                        command=show_page).pack(side="left", padx=10)
        back = ttk.Button(footer, text="Назад", command=lambda: show_page(-PAGE_SIZE))
        more = ttk.Button(footer, text="Следующие записи", command=lambda: show_page(PAGE_SIZE))
        for button in (back, more, ttk.Button(footer, text="Открыть запись и источник", command=details)):
            button.pack(side="left", padx=6)
        grid.bind("<Double-1>", details)
        show_page()

    def show_diagnostics(self, result):
        from search_explanation import explain
        self.text_window("Как найден ответ", explain(result))

    def copy_answer(self):
        if not self.last_answer:
            self.status.set("В диалоге пока нет ответа для копирования")
            return
        self.root.clipboard_clear()
        self.root.clipboard_append(self.last_answer)
        self.status.set("Текст ответа скопирован")

    def show_source(self, source, result):
        from answering import claim_proofs
        quotes = [proof['quote'] for claim in result.get('claims', []) for proof in claim_proofs(claim)
                  if str(proof['source_id']) == str(source['id'])]
        library = result.get("library_id", "knowledge_base")
        page = cited_page_number(source["location"])
        source_hash = source.get("content_hash")

        def show(text=None):
            title = f"{source['source']} · {location_label(source['location'])}"
            excerpts = "\n\n".join(quotes)
            if text:
                matches = quote_highlights(text, quotes)
                body = text
                if quotes and len(matches) < len(quotes):
                    body += "\n\nСохранённые цитаты из ответа\n" + excerpts
            else:
                section = f"Раздел «{source['section']}»\n" if source.get("section") else ""
                body = section + "Снимок источника на момент ответа.\n\n" + source["text"]
                if excerpts:
                    body += "\n\nЦитаты из ответа\n" + excerpts
                matches = quote_highlights(body, quotes)
            self.text_window(title, body, doc_id=source["doc_id"], library_id=library,
                             source_hash=source_hash, highlights=matches)

        if page and source_hash and library == getattr(self, "active_library_id", "knowledge_base") and not self.busy:
            self.submit(lambda s, p: s.cited_page(source["doc_id"], source_hash, page), show)
        else:
            show()

    def text_window(self, title, text, doc_id=None, library_id=None, source_hash=None, highlights=()):
        window = tk.Toplevel(self.root)
        window.title(title)
        window.geometry("780x580")
        if doc_id:
            library_id = library_id or getattr(self, "active_library_id", "knowledge_base")
            ttk.Button(window, text="Открыть весь документ (текущая версия)",
                       command=lambda: self.open_document(doc_id, library_id, source_hash)).pack(fill="x", padx=12, pady=8)
        box = ScrolledText(window, wrap="word", font=("Segoe UI", 11), padx=18, pady=18)
        box.pack(fill="both", expand=True)
        box.insert("1.0", text)
        first = None
        for snippet in highlights:
            length = tk.IntVar(master=window)
            start = box.search(snippet, "1.0", stopindex="end", count=length, exact=True)
            if start:
                box.tag_add("evidence", start, f"{start}+{length.get()}c")
                first = first or start
        if first:
            box.tag_configure("evidence", background="#fff0ad")
            box.see(first)
        box.configure(state="disabled")

    def open_document(self, doc_id, library_id=None, source_hash=None):
        if library_id and library_id != getattr(self, "active_library_id", "knowledge_base"):
            messagebox.showinfo("Источник из другой библиотеки", "Откройте библиотеку этого диалога. "
                               "Сохранённая цитата доступна в окне источника.", parent=self.root)
            return
        if self.busy:
            messagebox.showinfo("Документ", "Дождитесь завершения текущей операции и откройте документ ещё раз.")
            return
        def done(chunks):
            if not chunks:
                messagebox.showinfo("Документ", "Эта версия документа больше не находится в базе.")
                return
            self.text_window("Полный извлечённый текст",
                ("Текущая версия отличается от сохранённой цитаты.\n\n" if source_hash and source_hash != chunks[0].get("content_hash") else "")
                + "\n\n".join(f"{c['source']} · {location_label(c.get('location', 'text'))}\n{c['text']}" for c in chunks))
        self.submit(lambda s, p: s.preview(doc_id), done)

    def ask(self):
        if self.busy:
            return
        question, model, chat_id = self.question.get("1.0", "end").strip(), self.model.get(), self.chat_id
        # A stale display label must not turn a selected-document request into
        # an unrestricted library search. Only the explicit "all" entry maps
        # to None; unknown labels are invalid, not a search default.
        selection = self.scope.get()
        if selection not in self.scope_ids:
            messagebox.showinfo("Область поиска", "Выбранный документ недоступен. Выберите документ заново.")
            return
        doc_id = self.scope_ids[selection]
        if not question or len(question) > 2000:
            messagebox.showinfo("Вопрос", "Введите вопрос длиной от 1 до 2000 символов.")
            return
        def done(result):
            self.chat_id = result["chat_id"]
            self.question.delete("1.0", "end")
            self.set_chats(result["chats"])
            self.show_turns(result["turns"])
        mode = next(key for key, label in ANSWER_MODES.items() if label == self.answer_mode.get())
        self.submit(lambda s, p: s.ask(chat_id, question, model, p, doc_id=doc_id, answer_mode=mode), done)

    def selected_document(self):
        selected = self.doc_tree.selection()
        if not selected:
            messagebox.showinfo("Документ", "Выберите документ в библиотеке.")
            return None
        return selected[0]

    def add_files(self):
        paths = filedialog.askopenfilenames(title="Добавить документы", filetypes=[("Документы", "*.txt *.pdf *.docx")])
        if not paths:
            return
        def done(value):
            self.set_documents(value["documents"])
            report = value["report"]
            added = report["added"]
            warnings = report.get("warnings", [])
            self.status.set(f"Добавлено: {len(added)} · Страниц PDF: {sum(d.get('indexed_pages', 0) for d in added)} · "
                            f"Фрагментов: {sum(len(d['chunk_ids']) for d in added)} · "
                            f"Дублей: {len(report['duplicates'])} · Частичных PDF: {len(warnings)} · "
                            f"Ошибок: {len(report['errors'])}")
            if warnings:
                messagebox.showwarning("PDF проиндексирован не полностью", "\n\n".join(
                    f"{warning['filename']}: {warning['reason']}" for warning in warnings))
            if report["errors"]:
                messagebox.showwarning("Часть файлов не добавлена", "\n\n".join(
                    f"{error['filename']}: {error['reason']}" for error in report["errors"]))
        def work(s, p):
            report = s.add(paths, p)
            return dict(report=report, documents=s.documents())
        self.submit(work, done)

    def replace_file(self):
        doc_id = self.selected_document()
        if not doc_id:
            return
        path = filedialog.askopenfilename(title="Новая версия документа", filetypes=[("Документы", "*.txt *.pdf *.docx")])
        if not path or not messagebox.askyesno(
                "Заменить документ?",
                "Фрагменты активной базы будут заменены новой версией. "
                "Старые цитаты в истории диалогов и резервных копиях сохранятся. "
                "Исходный файл на диске не изменится."):
            return
        def work(s, p):
            record = s.replace(doc_id, path, p)
            return dict(documents=s.documents(), record=record)
        def done(value):
            self.set_documents(value["documents"])
            if warning := value["record"].get("extraction_warning"):
                messagebox.showwarning("PDF проиндексирован не полностью", warning)
        self.submit(work, done)

    def delete_doc(self):
        doc_id = self.selected_document()
        if not doc_id or not messagebox.askyesno(
                "Удалить из базы?",
                "Документ исчезнет из активной базы и поиска. "
                "Исходный файл на диске, старые цитаты в истории диалогов "
                "и резервные копии сохранятся."):
            return
        def work(s, p):
            s.delete(doc_id)
            return s.documents()
        self.submit(work, self.set_documents)

    def preview_doc(self):
        if self.busy:
            return
        doc_id = self.selected_document()
        if doc_id:
            record = next((doc for doc in self.docs if doc["doc_id"] == doc_id), None)
            if record and record.get("extraction_warning"):
                messagebox.showwarning("Неполный индекс PDF", record["extraction_warning"])
            self.submit(lambda s, p: s.preview(doc_id), lambda chunks: self.text_window("Извлечённый текст",
                "\n\n".join(f"{c['source']} · {location_label(c.get('location', 'text'))}\n{c['text']}" for c in chunks)))

    def close(self):
        if self.busy:
            if messagebox.askyesno("Завершить после операции?", "Приложение закроется после текущей операции. Дождаться и закрыть?"):
                self.closing = True
                self.status.set("Завершаю текущую операцию перед закрытием…")
        else:
            self.closing = True
            self._set_busy(True)
            self.jobs.put(None)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, default=default_data_root(
        Path(__file__).resolve().parent, demo=extractive_demo_enabled()))
    parser.add_argument("--test-window", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    root = tk.Tk()
    KnowledgeApp(root, args.data_root)
    if args.test_window:
        root.title("База знаний — проверка интерфейса · " + args.data_root.name)
    root.mainloop()


if __name__ == "__main__":
    main()
