"""Ephemeral local search over user-selected TXT files; no external API."""
import argparse
import logging
from pathlib import Path
import uuid
from time import perf_counter

from qdrant_client import QdrantClient, models
from sentence_transformers import SentenceTransformer, CrossEncoder

from ingestion import SourceChunk, load_directory, IngestionError
from retrieval import build_bm25_index, bm25_search, reciprocal_rank_fusion, rerank_results
from search_diagnostics import SearchTrace

LOGGER = logging.getLogger(__name__)
EMBEDDING_MODEL = "intfloat/multilingual-e5-small"
RERANKER_MODEL = "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"


class LocalSearch:
    """One local session; indexes chunks rather than collapsing whole documents."""

    collection = "local_chunks"

    def __init__(self, chunks: list[SourceChunk], embedding, reranker=None):
        if not chunks:
            raise ValueError("Нет фрагментов для индексации.")
        if len({c["chunk_id"] for c in chunks}) != len(chunks):
            raise ValueError("Повторяющиеся идентификаторы фрагментов.")
        self.chunks = [dict(c) for c in chunks]
        self.embedding = embedding
        self.reranker = reranker
        self.bm25, _ = build_bm25_index(self.chunks)
        self.client = QdrantClient(location=":memory:")
        try:
            vectors = embedding.encode(
                ["passage: " + c["text"] for c in self.chunks],
                normalize_embeddings=True, convert_to_numpy=True,
            )
            if len(vectors) != len(chunks):
                raise ValueError("Число векторов не соответствует числу фрагментов.")
            self.client.create_collection(
                self.collection, vectors_config=models.VectorParams(
                    size=len(vectors[0]), distance=models.Distance.COSINE,
                ),
            )
            self.client.upsert(self.collection, points=[models.PointStruct(
                id=str(uuid.uuid5(uuid.NAMESPACE_URL, c["chunk_id"])),
                vector=v.tolist(), payload=c,
            ) for c, v in zip(self.chunks, vectors)])
        except Exception:
            self.client.close()
            raise

    def close(self) -> None:
        self.client.close()

    def search(self, query: str, *, top_k: int = 5, candidate_k: int = 20,
               document_ids: list[str] | None = None) -> list[dict]:
        return self.trace_search(query, top_k=top_k, candidate_k=candidate_k,
                                 document_ids=document_ids).results

    def trace_search(self, query: str, *, top_k: int = 5, candidate_k: int = 20,
                     document_ids: list[str] | None = None) -> SearchTrace:
        started = perf_counter()
        timings = {}
        if top_k <= 0 or candidate_k < top_k:
            raise ValueError("Нужны candidate_k >= top_k > 0.")
        if not query.strip() or not self.chunks:
            return SearchTrace()
        if document_ids is not None and not document_ids:
            return SearchTrace()
        chunks, lexical_index = self.chunks, self.bm25
        query_filter = None
        if document_ids is not None:
            selected = set(document_ids)
            chunks = [c for c in self.chunks if c["doc_id"] in selected]
            if not chunks:
                return SearchTrace()
            lexical_index, _ = build_bm25_index(chunks)
            query_filter = models.Filter(must=[models.FieldCondition(
                key="doc_id", match=models.MatchAny(any=list(selected)),
            )])
        stage = perf_counter()
        vector = self.embedding.encode(
            ["query: " + query], normalize_embeddings=True, convert_to_numpy=True,
        )[0]
        timings["query_embedding"] = (perf_counter() - stage) * 1000
        stage = perf_counter()
        points = self.client.query_points(
            self.collection, query=vector.tolist(), limit=candidate_k, with_payload=True,
            query_filter=query_filter,
        ).points
        timings["vector_lookup"] = (perf_counter() - stage) * 1000
        semantic = [dict(p.payload, score=float(p.score), method="vector") for p in points]
        stage = perf_counter()
        lexical = bm25_search(query, lexical_index, chunks, top_k=candidate_k)
        timings["bm25"] = (perf_counter() - stage) * 1000
        stage = perf_counter()
        fused = reciprocal_rank_fusion(
            [semantic, lexical], top_k=candidate_k, identity_key="chunk_id",
        )
        timings["fusion"] = (perf_counter() - stage) * 1000
        if self.reranker is None:
            ranked = fused
            timings["rerank"] = 0.0
        else:
            ranked, timings["rerank"] = rerank_results(query, fused, self.reranker, final_top_k=candidate_k)
        timings["total"] = (perf_counter() - started) * 1000
        return SearchTrace(dict(vector=semantic, bm25=lexical, rrf=fused,
                                reranked=ranked, final=ranked[:top_k]), timings)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Локальный поиск по TXT/PDF/DOCX, без LLM.")
    parser.add_argument("directory", type=Path)
    parser.add_argument("query")
    parser.add_argument("--rerank", action="store_true", help="Включить Cross-Encoder")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    try:
        chunks = load_directory(args.directory)
        LOGGER.info("Подготовлено фрагментов: %d", len(chunks))
        embedding = SentenceTransformer(EMBEDDING_MODEL, local_files_only=True)
        reranker = CrossEncoder(RERANKER_MODEL, local_files_only=True) if args.rerank else None
        engine = LocalSearch(chunks, embedding, reranker)
        try:
            results = engine.search(args.query)
            print("Найденные фрагменты; это не готовый ответ и не оценка уверенности.")
            for index, item in enumerate(results, 1):
                print(f"\n{index}. {item['source']} | чанк {item['chunk_id'][:12]} | "
                      f"{item.get('location', 'text')} | токены {item['start_token']}–{item['end_token']}")
                print(item["text"])
        finally:
            engine.close()
    except IngestionError as exc:
        LOGGER.error("%s", exc)
        return 1
    except (OSError, ValueError):
        # Parser/model exceptions can contain document paths or user data.
        LOGGER.error("Не удалось выполнить поиск. Проверьте формат, лимиты файла и кеш моделей.")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
