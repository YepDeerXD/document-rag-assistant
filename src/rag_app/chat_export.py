"""Plain-text export of the exact saved conversation and citation snapshots."""
import re

from answering import claim_proofs
from app_errors import UserActionError


def export_turns(turns):
    """Export only structurally readable history, never a truncated artifact."""
    try:
        return _build_export(turns)
    except (KeyError, TypeError, AttributeError, ValueError, IndexError) as exc:
        raise UserActionError(
            "История диалога повреждена или несовместима. Проверьте резервную копию."
        ) from exc


def _build_export(turns):
    lines = ["БАЗА ЗНАНИЙ — ЭКСПОРТ ДИАЛОГА", "", "Ответы и источники сохранены на момент вопроса.",
             "Проверка цитат не гарантирует правильность выводов модели.", ""]
    for turn in turns:
        result = turn["result"]
        lines += ["ВОПРОС", turn["question"], "", "РЕЗУЛЬТАТ", result["text"], "", "ИСТОЧНИКИ"]
        raw_sources = result.get("sources", [])
        display_ids = []
        for source in raw_sources:
            identifier = source["id"]
            if type(identifier) not in {int, str} or not str(identifier).strip():
                raise ValueError("Invalid citation identifier in saved history")
            display_ids.append(str(identifier))
        if len(display_ids) != len(set(display_ids)):
            raise ValueError("Ambiguous duplicate citation identifier in saved history")
        sources = {s["id"]: s for s in raw_sources}
        for claim in result.get("claims", []):
            for proof in claim_proofs(claim):
                if str(proof["source_id"]) not in display_ids:
                    raise ValueError("Citation proof points outside saved sources")
        for number, source in sources.items():
            lines.append(f"[{number}] {source['source']} · {source.get('location', 'text')}")
            digest = source.get("content_hash")
            # A source filename by itself cannot identify the exact version
            # cited in a saved turn. Attach the authentic SHA when available,
            # without accepting malformed or caller-injected freeform text.
            if isinstance(digest, str) and re.fullmatch(r"[0-9a-f]{64}", digest):
                lines.append("SHA-256 оригинала: " + digest)
            for claim in result.get("claims", []):
                for proof in claim_proofs(claim):
                    if str(proof['source_id']) == str(number):
                        lines.append('Цитата: ' + proof['quote'])
        if selection := result.get("selection"):
            for label, records in (("ПОДТВЕРЖДЁННЫЕ ЗАПИСИ", selection["rows"]),
                                   ("ЗАПИСИ ДЛЯ ПРОВЕРКИ", selection["unknown"])):
                if records:
                    lines += ["", label, "\t".join(selection["headers"])]
                    for row in records:
                        source = row["source"]
                        lines.append("\t".join(row["values"]) + f"\t[{source['id']}] "
                                     f"{source['source']} · {source['location']}")
        if result.get("model"):
            lines.append("Модель: " + result["model"])
        lines += ["", "─" * 48, ""]
    return "\n".join(lines)
