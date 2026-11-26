"""Persisted ingestion policy. Existing stores remain legacy until explicitly copied."""
import hashlib
import json
from dataclasses import replace
from ingestion import load_document_bytes, extract_docx_blocks, validate_document_bytes
from structured_chunker import (
    ChunkingConfig, EVIDENCE_CONFIG, MARKDOWN_TITLE, MULTIFORMAT_CONFIG, SECTION_CONFIG,
    structured_chunks, structured_text_chunks,
)

LEGACY = "cl100k_base:512:50"
STRUCTURED = "structured-docx-v1"
MULTIFORMAT = "structured-multiformat-v2"
SECTIONS = "structured-multiformat-v3"
EVIDENCE = "structured-multiformat-v4"
CONFIGS = {STRUCTURED: ChunkingConfig(), MULTIFORMAT: MULTIFORMAT_CONFIG, SECTIONS: SECTION_CONFIG,
           EVIDENCE: EVIDENCE_CONFIG}


def describe(strategy, counter=None):
    if strategy == "legacy":
        return LEGACY
    if strategy not in CONFIGS or counter is None:
        raise ValueError("Для структурного разбиения нужен tokenizer поисковой модели.")
    config = CONFIGS[strategy]
    return json.dumps(dict(strategy=strategy, version=config.version, tokens=config.max_tokens,
                           overlap=config.overlap_tokens, tokenizer=counter.identity,
                           model_limit=counter.max_length), sort_keys=True)


def strategy_name(saved):
    if saved == LEGACY:
        return "legacy"
    try:
        policy = json.loads(saved)
        name = policy["strategy"]
        config = CONFIGS[name]
        if (policy["version"] == config.version and policy["tokens"] == config.max_tokens
                and policy["overlap"] == config.overlap_tokens and isinstance(policy["tokenizer"], str)):
            return name
    except (ValueError, TypeError, KeyError):
        pass
    raise ValueError("Неизвестная версия разбиения; автоматическое изменение запрещено.")


def parse(data, *, suffix, source, policy, counter=None, coverage=None):
    name = strategy_name(policy)
    if name == "legacy":
        return load_document_bytes(data, suffix=suffix, source=source, coverage=coverage)
    if counter is None or describe(name, counter) != policy:
        raise ValueError("Tokenizer или настройки разбиения несовместимы с базой.")
    validate_document_bytes(data, suffix)
    if suffix != ".docx":
        if name == STRUCTURED:
            return load_document_bytes(data, suffix=suffix, source=source, coverage=coverage)
        return structured_text_chunks(data, suffix=suffix, source=source, counter=counter,
                                      config=CONFIGS[name], coverage=coverage)
    blocks = extract_docx_blocks(data)
    if name == EVIDENCE:
        blocks = [replace(block, kind="heading", level=len(mark[1]))
                  if block.kind == "paragraph" and (mark := MARKDOWN_TITLE.fullmatch(block.text.strip()))
                  else block for block in blocks]
    return structured_chunks(blocks, source=source,
                             content_hash=hashlib.sha256(data).hexdigest(), counter=counter, config=CONFIGS[name])
