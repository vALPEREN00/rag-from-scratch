from src.ingestion.chunker import Chunk
from src.retrieval.vector_store import ChromaVectorStore

def test_vector_store_upsert_and_incremental_update(tmp_path):
    store = ChromaVectorStore(persist_dir=str(tmp_path / "test_chroma"), collection_name="test_col")

    chunks = [
        Chunk(chunk_id="doc1_p1_c0", text="Agent nedir?", source="doc1.pdf", page=1, chunk_index=0),
        Chunk(chunk_id="doc1_p2_c1", text="Tool kullanımı.", source="doc1.pdf", page=2, chunk_index=1),
    ]
    fake_embeddings = [[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]]

    # İlk yazma
    store.upsert_chunks(chunks, fake_embeddings)
    assert store.count() == 2

    # Aynı ID ile tekrar upsert edildiğinde kopya oluşmamalı (incremental update)
    store.upsert_chunks([chunks[0]], [[0.9, 0.8, 0.7]])
    assert store.count() == 2