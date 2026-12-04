from dataclasses import dataclass
import re
from rank_bm25 import BM25Okapi
from src.retrieval.embedder import GeminiEmbedder
from src.retrieval.vector_store import ChromaVectorStore


@dataclass
class RetrievedChunk:
    chunk_id: str
    text: str
    source: str
    page: int
    score: float
    method: str # "vector", "bm25" , "hybrid"

def tokenize(text: str) -> list[str]:
    """Verilen metni kelimelere ayırır ve küçük harfe çevirir."""
    return re.findall(r'\w+', text.lower())

def reciprocal_rank_fusion(
        ranked_lists: list[list[RetrievedChunk]],
        rrf_k: int = 60,
        top_k: int = 5,
) -> list[RetrievedChunk]:
    """"Farklı arama yöntemlerinin sonuç listesinde RRF ile tek sıralamada birleştirir."""
    fused_scores: dict[str, float] = {}
    chunk_map: dict[str, RetrievedChunk] = {}

    for results in ranked_lists:
        for rank, item in enumerate(results, start=1):
            fused_scores[item.chunk_id] = fused_scores.get(item.chunk_id, 0.0) + (
                1.0 / (rrf_k + rank)
            )
            if item.chunk_id not in chunk_map:
                chunk_map[item.chunk_id] = item

    sorted_ids = sorted(fused_scores.items(), key=lambda x: x[1], reverse=True)[:top_k]

    return [
        RetrievedChunk(
            chunk_id=chunk_id,
            text=chunk_map[chunk_id].text,
            source=chunk_map[chunk_id].source,
            page=chunk_map[chunk_id].page,
            score=round(score, 6),
            method="hybrid",
        )
        for chunk_id, score in sorted_ids
    ]


class HybridRetriever:
    def __init__(self, vector_store: ChromaVectorStore, embedder: GeminiEmbedder):
        self.vector_store = vector_store
        self.embedder = embedder
        self._chunks: list[dict] = []
        self._bm25: BM25Okapi | None = None
        self.refresh_bm25_index()

    def refresh_bm25_index(self) -> None:
        """Yeni doküman eklendiğinde BM25 indeksini ChromaDB ile senkronlar."""
        self._chunks = self.vector_store.get_all_chunks()
        if self._chunks:
            tokenized_corpus = [tokenize(c["text"]) for c in self._chunks]
            self._bm25 = BM25Okapi(tokenized_corpus)
        else:
            self._bm25 = None

    def vector_search(self, query: str, top_k: int = 5) -> list[RetrievedChunk]:
        query_vec = self.embedder.embed_query(query)
        raw_hits = self.vector_store.query_by_embedding(query_vec, top_k=top_k)
        return [
            RetrievedChunk(
                chunk_id=h["chunk_id"],
                text=h["text"],
                source=h["source"],
                page=h["page"],
                score=h["score"],
                method="vector",
            )
            for h in raw_hits
        ]

    def bm25_search(self, query: str, top_k: int = 5) -> list[RetrievedChunk]:
        if not self._bm25 or not self._chunks:
            return []

        query_tokens = tokenize(query)
        if not query_tokens:
            return []

        scores = self._bm25.get_scores(query_tokens)
        ranked_indices = sorted(
            range(len(scores)), key=lambda i: scores[i], reverse=True
        )

        results: list[RetrievedChunk] = []
        for idx in ranked_indices:
            if scores[idx] <= 0:
                break
            chunk = self._chunks[idx]
            results.append(
                RetrievedChunk(
                    chunk_id=chunk["chunk_id"],
                    text=chunk["text"],
                    source=chunk["source"],
                    page=chunk["page"],
                    score=round(float(scores[idx]), 4),
                    method="bm25",
                )
            )
            if len(results) >= top_k:
                break
        return results

    def hybrid_search(
        self,
        query: str,
        top_k: int = 5,
        candidate_k: int = 15,
        rrf_k: int = 60,
    ) -> list[RetrievedChunk]:
        vector_hits = self.vector_search(query, top_k=candidate_k)
        bm25_hits = self.bm25_search(query, top_k=candidate_k)
        return reciprocal_rank_fusion([vector_hits, bm25_hits], rrf_k=rrf_k, top_k=top_k)


if __name__ == "__main__":
    store = ChromaVectorStore()
    embedder = GeminiEmbedder()
    retriever = HybridRetriever(vector_store=store, embedder=embedder)

    test_queries = [
        "What are the three core components of an agent?",
        "manager pattern vs decentralized handoffs",
        "guardrails for preventing unsafe actions",
    ]

    for q in test_queries:
        print("=" * 70)
        print(f"SORGU: {q}")

        vec_hits = retriever.vector_search(q, top_k=3)
        bm25_hits = retriever.bm25_search(q, top_k=3)
        hyb_hits = retriever.hybrid_search(q, top_k=3)

        print("\n[Vector Top-3]")
        for h in vec_hits:
            print(f"  - Sayfa {h.page:2d} | Skor: {h.score:.4f} | {h.text[:80].replace(chr(10), ' ')}...")

        print("\n[BM25 Top-3]")
        for h in bm25_hits:
            print(f"  - Sayfa {h.page:2d} | Skor: {h.score:.4f} | {h.text[:80].replace(chr(10), ' ')}...")

        print("\n[Hybrid (RRF) Top-3]")
        for h in hyb_hits:
            print(f"  - Sayfa {h.page:2d} | RRF:  {h.score:.6f} | {h.text[:80].replace(chr(10), ' ')}...")

