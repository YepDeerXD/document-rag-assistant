"""Human-readable explanation of a saved retrieval snapshot."""
from ui_formatting import location_label


def explain(result):
    trace = result.get("diagnostics")
    if not trace:
        return "Этот ответ сохранён до появления диагностики. Для новой проверки задайте вопрос ещё раз."
    modes = {"document_discovery": "Поиск документов по названию; модель не вызывалась.",
             "answer_context": "Поиск по содержимому и сборка контекста для модели.",
             "strict_excerpts": "Поиск выдержек в индексе. Генерация отключена.",
             "section_context": "Контекст ограничен выбранным разделом документа.",
             "overview": "Материалы отобраны и проверены отдельными группами.",
             "records": "Фильтры применены к строкам распознанных таблиц.",
             "empty": "Для ответа нет доступного контекста."}
    lines = [modes.get(trace["mode"], "Диагностика поиска"),
             "Это снимок поиска на момент ответа, а не повторный поиск.", ""]
    routes = {"fact": "Факт", "linked": "Связанный вопрос", "compound": "Несколько частей",
              "comparison": "Сравнение", "list": "Список", "procedure": "Порядок действий",
              "overview": "Обзор", "records": "Полная выборка"}
    if trace.get("route") in routes:
        lines.append(f"Способ поиска · {routes[trace['route']]} · вызовов модели {trace.get('model_calls', 0)}")
    for section in trace.get("sections", []):
        lines.append(f"Граница раздела · {location_label(section['location'])}")
    for index, call in enumerate(trace["calls"], 1):
        counts = call["trace"]["counts"]
        label = "выбранные документы" if call["document_ids"] is not None else "вся библиотека"
        lines.append(f"Поиск {index}: {label}")
        lines.append("Векторный: {vector} · По словам: {bm25} · Объединено: {rrf} · После уточнения: {final}".format(**counts))
        lines.append(f"Время поиска: {call['trace']['timings_ms'].get('total', 0):.0f} мс")
    lines += ["", f"В контексте документов: {len(trace['context_doc_ids'])}; фрагментов: {len(trace['context_chunk_ids'])}."]
    if trace["mode"] == "strict_excerpts":
        lines.append(f"Показано {trace['context_chars']} символов. Лимит выдачи: {trace['source_limit']} фрагментов.")
    elif trace["context_limit_chars"] is not None:
        lines.append(f"Контекст: {trace['context_chars']} из {trace['context_limit_chars']} символов; "
                     f"до {trace['source_limit']} фрагментов. Предложено цитат: {trace['evidence_cards']}.")
    states = {"answered": "найдены выдержки", "conflict": "найдено расхождение",
              "insufficient": "недостаточно данных", "evidence": "проверка не завершена",
              "clarify": "требуется уточнить раздел"}
    for index, status in enumerate(trace.get("part_statuses", []), 1):
        lines.append(f"Часть {index} · {states.get(status, status)}")
    recovery = {"search": "Повторный поиск дал подтверждение", "rewrite": "Уточнён ответ по найденным выдержкам",
                "no_new_evidence": "Повторный поиск не дал новых выдержек",
                "covered": "Проверка сочла имеющиеся сведения достаточными"}
    for index, action in enumerate(trace.get("part_recovery", []), 1):
        if action:
            lines.append(f"Часть {index} · {recovery.get(action, 'Дополнительное подтверждение не получено')}")
    for source in result.get("sources", []):
        lines.append(f"• {source['source']} · {location_label(source.get('location', 'text'))}")
    reasons = {"evidence_validation": "Ответ модели не прошёл проверку ссылок/цитат. Показаны найденные материалы.",
               "answer_review_rejected": "Дополнительная модельная проверка отклонила ответ. Показаны материалы.",
               "answer_review_unavailable": "Дополнительная проверка не завершена. Вывод не показан.",
               "model_error": "Модель недоступна или не завершила ответ. Показаны найденные материалы."}
    if result.get("excerpt_notice"):
        lines += ["", result["excerpt_notice"]]
    elif trace.get("fallback_reason"):
        lines += ["", reasons.get(trace["fallback_reason"], "Показаны материалы вместо ответа.")]
    elif trace["status"] == "insufficient":
        lines += ["", "Модель не подтвердила ответ по этому контексту. Это не доказывает отсутствие ответа во всей базе."]
    lines += ["", "Найденный фрагмент и оценка поиска не доказывают правильность ответа. Проверяйте выводы по цитатам."]
    return "\n".join(lines)
