"""Windows GUI entrypoint: report startup failures hidden by pythonw.exe.

Normal application startup stays unchanged. Incident data contains only the
exception type, stage and random reference, never exception messages or files.
"""
from pathlib import Path
import os
import sys
from runtime_paths import default_data_root


ROOT = Path(__file__).resolve().parent


def _startup_data_root():
    """Mirror --data-root without importing the GUI during a startup failure."""
    args = sys.argv[1:]
    for index, argument in enumerate(args):
        if argument == "--data-root" and index + 1 < len(args):
            value = args[index + 1]
            if value and not value.startswith("--"):
                return Path(value)
        elif argument.startswith("--data-root=") and argument.split("=", 1)[1]:
            return Path(argument.split("=", 1)[1])
    return default_data_root(ROOT, demo=os.environ.get("RAG_EXTRACTIVE_DEMO") == "1")


def _record_failure(error):
    from app_errors import record_incident
    return record_incident(_startup_data_root(), error, stage="startup")


def _startup_incident_hint():
    root = _startup_data_root()
    if root == ROOT / "data":
        return "data/desktop/incidents.jsonl"
    if root == ROOT / "demo_data":
        return "demo_data/desktop/incidents.jsonl"
    return "desktop/incidents.jsonl в выбранном каталоге данных"


def _show_notice(message):
    if os.name == "nt":
        import ctypes
        ctypes.windll.user32.MessageBoxW(
            None, message, "База знаний — ошибка запуска", 0x00000010)
    elif sys.stderr is not None:
        sys.stderr.write(message + "\n")


def run_gui(*, main=None, report=None, notify=None):
    """Return 0 on normal exit, 1 when early GUI startup fails."""
    try:
        if main is None:
            from desktop_app import main
        main()
        return 0
    except (Exception, SystemExit) as error:
        # argparse raises SystemExit(2) on invalid startup arguments. pythonw
        # has no console, so a nonzero exit otherwise vanishes without a notice.
        if isinstance(error, SystemExit) and error.code in (None, 0):
            return 0
        # A bad configuration or missing package must not reveal its paths
        # or document text through the user-facing dialog.
        reference = None
        try:
            reference = (report or _record_failure)(error)
        except Exception:
            pass  # Logging is best-effort, never a second fatal startup error.
        message = ("Не удалось запустить Базу знаний.\n"
                   "Проверьте установленное окружение и повторите запуск.\n"
                   "Подробности диагностики: " + _startup_incident_hint() + ".")
        if reference:
            message += "\nНомер ошибки: " + str(reference)
        try:
            (notify or _show_notice)(message)
        except Exception:
            if sys.stderr is not None:
                try:
                    sys.stderr.write("Startup failed. See data/desktop/incidents.jsonl.\n")
                except OSError:
                    pass
        return 1


if __name__ == "__main__":
    raise SystemExit(run_gui())
