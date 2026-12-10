from dataclasses import dataclass
from typing import Literal
from src.generation.llm_client import GeminiLLMClient
from src.generation.prompt_builder import (
    INSUFFICIENT_CONTEXT_TOKEN,
    NO_ANSWER_MESSAGE,
    SYSTEM_PROMPT,
    build_user_prompt,
    extract_citations,
)
from src.retrieval.embedder import GeminiEmbedder
from src.retrieval.hybrid_retriever import HybridRetriever, RetrievedChunk
from src.retrieval.vector_store import ChromaVectorStore

SearchMode = Literal["hybrid", "vector", "bm25"]


@dataclass
class RAGResponse:
    question: str
    answer: str
    sources: list[dict]
    contexts: list[str]
    search_mode: SearchMode
    has_answer: bool

    def format_output(self) -> str:
        if not self.has_answer or not self.sources:
            return self.answer
        source_lines = "\n".join(
            f"- {s['source']} (Sayfa {s['page']})" for s in self.sources
        )
        return f"{self.answer}\n\nKaynaklar:\n{source_lines}"


class RAGPipeline:
    def __init__(self, retriever: HybridRetriever, llm_client: GeminiLLMClient):
        self.retriever = retriever
        self.llm_client = llm_client

    def _retrieve(
        self, query: str, top_k: int, search_mode: SearchMode
    ) -> list[RetrievedChunk]:
        if search_mode == "vector":
            return self.retriever.vector_search(query, top_k=top_k)
        if search_mode == "bm25":
            return self.retriever.bm25_search(query, top_k=top_k)
        return self.retriever.hybrid_search(query, top_k=top_k)

    def ask(
        self,
        question: str,
        top_k: int = 5,
        search_mode: SearchMode = "hybrid",
    ) -> RAGResponse:
        chunks = self._retrieve(question, top_k=top_k, search_mode=search_mode)
        contexts = [c.text for c in chunks]

        # Hiç parça bulunamadıysa LLM'i boşuna çağırmadan "Bilmiyorum" dön
        if not chunks:
            return RAGResponse(
                question=question,
                answer=NO_ANSWER_MESSAGE,
                sources=[],
                contexts=[],
                search_mode=search_mode,
                has_answer=False,
            )

        user_prompt = build_user_prompt(question, chunks)
        raw_answer = self.llm_client.generate(
            system_prompt=SYSTEM_PROMPT,
            user_prompt=user_prompt,
        )

        # Bağlam yetersizse sahte kaynak göstermeden temiz ret dön
        if not raw_answer or INSUFFICIENT_CONTEXT_TOKEN in raw_answer:
            return RAGResponse(
                question=question,
                answer=NO_ANSWER_MESSAGE,
                sources=[],
                contexts=contexts,
                search_mode=search_mode,
                has_answer=False,
            )

        sources = extract_citations(raw_answer, chunks)
        return RAGResponse(
            question=question,
            answer=raw_answer,
            sources=sources,
            contexts=contexts,
            search_mode=search_mode,
            has_answer=True,
        )


if __name__ == "__main__":
    store = ChromaVectorStore()
    embedder = GeminiEmbedder()
    retriever = HybridRetriever(vector_store=store, embedder=embedder)
    llm = GeminiLLMClient()
    rag = RAGPipeline(retriever=retriever, llm_client=llm)

    test_questions = [
        # 1. Doküman içi (İngilizce)
        "What are the three core components of an agent?",
        # 2. Doküman içi (Türkçe çapraz dil testi)
        "Manager pattern ile decentralized pattern arasındaki temel fark nedir?",
        # 3. Doküman dışı (Halüsinasyon / Bilmiyorum testi - model cevabı normalde bilir!)
        "Türkiye'nin başkenti neresidir ve yüzölçümü ne kadardır?",
    ]

    for q in test_questions:
        print("=" * 75)
        print(f"SORU: {q}\n")
        result = rag.ask(q, top_k=5, search_mode="hybrid")
        print(result.format_output())
        print(f"\n[Durum] has_answer={result.has_answer} | Getirilen bağlam sayısı={len(result.contexts)}")