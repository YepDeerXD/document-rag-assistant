"""Named library folders with identifiers independent of their paths."""
import json
import re
from collections import Counter
from pathlib import Path
from tempfile import NamedTemporaryFile
import unicodedata
import uuid


KEY = re.compile(r"libraries/[0-9a-f]{32}\Z")
INVALID = re.compile(r'[<>:"/\\|?*\x00-\x1f]')
DEVICES = {"CON", "PRN", "AUX", "NUL", "CONIN$", "CONOUT$"}
DEVICES.update(prefix + digit for prefix in ("COM", "LPT") for digit in "123456789¹²³")


def library_name(value):
    if not isinstance(value, str):
        raise ValueError("Введите название библиотеки.")
    name = unicodedata.normalize("NFC", value).strip()
    if (not name or len(name.encode("utf-16-le")) > 140 or name.startswith(".") or name.endswith(".")
            or INVALID.search(name) or name.split(".", 1)[0].rstrip().upper() in DEVICES):
        raise ValueError("Введите имя папки до 70 символов без системных имён и знаков < > : \" / \\ | ? *.")
    return name


def libraries_directory(root):
    directory = root.resolve() / "libraries"
    if directory.resolve() != directory:
        raise ValueError("Каталог библиотек должен находиться внутри папки данных.")
    return directory


def library_entries(root):
    directory = libraries_directory(root)
    entries = []
    for path in sorted(directory.iterdir(), key=lambda item: item.name.casefold()) if directory.is_dir() else ():
        try:
            database = path / "documents.sqlite3"
            if (path.name.startswith(".") or path.resolve() != path or not database.is_file()
                    or database.resolve() != database):
                continue
            metadata_path = path / "library.json"
            if metadata_path.resolve() != metadata_path:
                continue
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
            legacy_key = "libraries/" + path.name
            key = metadata.get("id", legacy_key)
            if not isinstance(key, str) or not KEY.fullmatch(key):
                continue
            label = str(metadata["label"])[:70] if legacy_key == key else path.name
            entries.append(dict(id=key, name=label, path=path, metadata=metadata))
        except (AttributeError, ValueError, OSError, KeyError):
            continue
    counts = Counter(row["id"] for row in entries)
    return [row for row in entries if counts[row["id"]] == 1]


def target_folder(root, name, *, current=None, unique=False):
    directory = libraries_directory(root)
    name = library_name(name)
    used = {unicodedata.normalize("NFC", path.name).casefold() for path in directory.iterdir()
            if current is None or path.name != current.name} if directory.is_dir() else set()
    used.update(unicodedata.normalize("NFC", row["name"]).casefold() for row in library_entries(root)
                if current is None or row["path"] != current)
    used.add("основная база")
    candidate = name
    number = 2
    while candidate.casefold() in used:
        if not unique:
            raise ValueError("Библиотека или папка с таким именем уже существует.")
        candidate = f"{name} ({number})"
        number += 1
    path = directory / candidate
    if path.resolve().parent != directory:
        raise ValueError("Библиотека должна находиться внутри каталога библиотек.")
    return path


def new_library_id():
    return "libraries/" + uuid.uuid4().hex


def save_metadata(path, metadata):
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path, prefix=".library-", delete=False) as temporary:
        stage = Path(temporary.name)
        try:
            json.dump(metadata, temporary, ensure_ascii=False)
        except Exception:
            temporary.close()
            stage.unlink(missing_ok=True)
            raise
    try:
        stage.replace(path / "library.json")
    finally:
        stage.unlink(missing_ok=True)
