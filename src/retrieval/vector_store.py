from pathlib import Path
import os
os.environ["ANONYMIZED_TELEMETRY"] = "False"
import chromadb
from chromadb.config import Settings

from src.ingestion.chunker import Chunk, chunk_documents
from src.ingestion.pdf_loader import load_pdf
from src.retrieval.embedder import GeminiEmbedder

class ChromaVectorStore:
    def __init__(self, persist_dir: str = "chroma_db", collection_name: str = "rag_docs"):
        Path(persist_dir).mkdir(parents=True, exist_ok= True)
        self.client = chromadb.PersistentClient(path= persist_dir)
        self.collection = self.client.get_or_create_collection(
            name = collection_name,
            metadata= {"hnsw:space":"cosine"} #Kosinüs Sim
        )

    def upsert_chunks(self, chunks: list[Chunk], embeddings: list[list[float]]) -> None:
        """Chunnkları, vektörleri ve metadatayı DB'ye yazar ve günceller."""
        if len(chunks) != len(embeddings):
            raise ValueError("Chunk sayısı ile embedding sayısı eşit olmalıdır.")

        self.collection.upsert(
            ids=[c.chunk_id for c in chunks],
            documents = [c.text for c in chunks],
            embeddings = embeddings,
            metadatas = [
                {"source": c.source, "page": c.page, "chunk_index": c.chunk_index} for c in chunks
            ],
        )

    def count(self) -> int:
        return self.collection.count()


    def query_by_embedding(self, query_embedding: list[float], top_k: int=5) -> list[dict]:
        """Verilen sorgu vektörüne k benzerliği en yakın olan top_k chunk'ı döndürür."""
        total = self.count()
        if total == 0:
            return []

        results = self.collection.query(
            query_embeddings = [query_embedding],
            n_results = min(top_k, total),
            include = ["documents", "metadatas", "distances"]
        )

        hits: list[dict] = []
        ids = results["ids"][0]
        docs = results["documents"][0]
        metas = results["metadatas"][0]
        distances = results["distances"][0]

        for chunk_id, text, meta, distance in zip(ids, docs, metas, distances):
            hits.append({
                "chunk_id": chunk_id,
                "text": text,
                "source": meta["source"],
                "page": meta["page"],
                "score": round(1 - distance, 4)
            })

        return hits

    def get_all_chunks(self) -> list[dict]:
        """BM25 indeksini oluşturmak için DB'deki tüm chunk'ları ve metadata'yı döndürür."""
        if self.count( ) == 0:
            return []

        data = self.collection.get(include=["documents", "metadatas"])
        return[
            {
                "chunk_id": chunk_id,
                "text": text,
                "source": meta["source"],
                "page": meta["page"],
            }
            for chunk_id, text, meta in zip(data["ids"], data["documents"], data["metadatas"])
        ]


if __name__ == "__main__":
    pages = load_pdf("data/raw/openai_agents_guide.pdf")
    chunks = chunk_documents(pages, chunk_size=512, overlap= 64)

    embedder = GeminiEmbedder()
    vectors = embedder.embed_texts([c.text for c in chunks])

    store = ChromaVectorStore()
    store.upsert_chunks(chunks, vectors)

    print(f"Embedding boyutu: {len(vectors[0])}")
    print(f"ChromaDB'deki toplam kayıtlı chunk: {store.count()}")

    