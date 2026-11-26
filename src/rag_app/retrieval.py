"""Shared lexical retrieval, rank fusion and reranking; no benchmark startup."""
import re
import time
from collections import defaultdict
from rank_bm25 import BM25Okapi

BM25_TOP_K = 20
RRF_CANDIDATE_K = 20
FINAL_TOP_K = 5
RRF_K = 60

def tokenize(text: str) -> list[str]:
    return re.findall(r"\w+", text.lower(), flags=re.UNICODE)


def build_bm25_index(chunks: list[dict]):
    tokenized_corpus = [tokenize(item["text"]) for item in chunks]
    return BM25Okapi(tokenized_corpus), chunks


def bm25_search(
    query: str,
    bm25,
    chunks: list[dict],
    top_k: int = BM25_TOP_K,
) -> list[dict]:
    query_tokens = tokenize(query)
    scores = bm25.get_scores(query_tokens)

    ranked_indices = sorted(
        range(len(scores)),
        key=lambda index: scores[index],
        reverse=True,
    )

    results = []
    for index in ranked_indices:
        # BM25 can return zero/negative scores for documents with no useful
        # lexical overlap, especially on small corpora.
        if not query_tokens:
            break
        chunk_tokens = set(tokenize(chunks[index]["text"]))
        if not (set(query_tokens) & chunk_tokens):
            continue

        item = chunks[index]
        results.append({
            **item,  # Keep structural version, source spans and tokenizer provenance through RRF.
            "doc_id": item["doc_id"],
            "source": item["source"],
            "text": item["text"],
            "score": float(scores[index]),
            "method": "bm25",
        })

        if len(results) >= top_k:
            break

    return results


def reciprocal_rank_fusion(
    result_lists: list[list[dict]],
    top_k: int = RRF_CANDIDATE_K,
    *,
    identity_key: str = "doc_id",
) -> list[dict]:
    fused_scores = defaultdict(float)
    documents = {}

    for results in result_lists:
        for rank, item in enumerate(results, start=1):
            doc_id = item[identity_key]
            fused_scores[doc_id] += 1.0 / (RRF_K + rank)
            documents[doc_id] = item

    ranked_ids = sorted(
        fused_scores,
        key=lambda doc_id: fused_scores[doc_id],
        reverse=True,
    )

    fused = []
    for doc_id in ranked_ids[:top_k]:
        item = dict(documents[doc_id])
        item["score"] = fused_scores[doc_id]
        item["method"] = "hybrid_rrf"
        fused.append(item)

    return fused


def rerank_results(
    query: str,
    candidates: list[dict],
    reranker_model,
    final_top_k: int = FINAL_TOP_K,
) -> tuple[list[dict], float]:
    if not candidates:
        return [], 0.0

    pairs = [
        (query, item["text"])
        for item in candidates
    ]

    start = time.perf_counter()
    scores = reranker_model.predict(
        pairs,
        show_progress_bar=False,
    )
    elapsed_ms = (time.perf_counter() - start) * 1000

    ranked = []
    for item, score in zip(candidates, scores):
        result = dict(item)
        result["reranker_score"] = float(score)
        ranked.append(result)

    ranked.sort(
        key=lambda item: item["reranker_score"],
        reverse=True,
    )

    return ranked[:final_top_k], elapsed_ms

