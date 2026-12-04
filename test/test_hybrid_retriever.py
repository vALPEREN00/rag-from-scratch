from src.ingestion.chunker import Chunk
from src.retrieval.vector_store import ChromaVectorStore
from src.retrieval.hybrid_retriever import (
    HybridRetriever,
    RetrievedChunk,
    reciprocal_rank_fusion,
)


class FakeEmbedder:
    """Testlerde gerçek API çağrısı yapmadan sabit vektör üreten sahte embedder."""

    def embed_query(self, query: str) -> list[float]:
        # İlk chunk'ın vektörüne en yakın yönü döndürür
        return [1.0, 0.0, 0.0]


def test_rrf_boosts_documents_found_by_both_methods():
    c1 = RetrievedChunk("id1", "doc1", "a.pdf", 1, 0.9, "vector")
    c2 = RetrievedChunk("id2", "doc2", "a.pdf", 2, 0.8, "vector")
    c3 = RetrievedChunk("id3", "doc3", "a.pdf", 3, 5.0, "bm25")

    # id2 her iki listede de var -> sadece tek listede 1. olan id1 ve id3'ü geçmeli
    fused = reciprocal_rank_fusion([[c1, c2], [c3, c2]], rrf_k=60, top_k=3)
    assert fused[0].chunk_id == "id2"
    assert fused[0].method == "hybrid"


def test_hybrid_retriever_combines_vector_and_bm25(tmp_path):
    store = ChromaVectorStore(
        persist_dir=str(tmp_path / "test_chroma"), collection_name="test_hybrid"
    )
    chunks = [
        Chunk("c0", "Agents use tools and instructions to act.", "doc.pdf", 1, 0),
        Chunk("c1", "Guardrails validate inputs and block prompt injection.", "doc.pdf", 2, 1),
        Chunk("c2", "Decentralized handoffs transfer control between agents.", "doc.pdf", 3, 2),
    ]
    embeddings = [
        [1.0, 0.0, 0.0],  # c0 -> FakeEmbedder buna en yakın
        [0.0, 1.0, 0.0],  # c1 -> "prompt injection" için BM25 bunu 1. yapacak
        [0.0, 0.0, 1.0],  # c2
    ]
    store.upsert_chunks(chunks, embeddings)

    retriever = HybridRetriever(vector_store=store, embedder=FakeEmbedder())

    bm25_hits = retriever.bm25_search("prompt injection", top_k=2)
    assert bm25_hits[0].chunk_id == "c1"

    hybrid_hits = retriever.hybrid_search("prompt injection", top_k=2)
    returned_ids = {h.chunk_id for h in hybrid_hits}
    assert "c0" in returned_ids  # Vector'den geldi
    assert "c1" in returned_ids  # BM25'ten geldi