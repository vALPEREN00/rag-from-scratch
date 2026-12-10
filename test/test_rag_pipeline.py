from src.generation.prompt_builder import (
    INSUFFICIENT_CONTEXT_TOKEN,
    NO_ANSWER_MESSAGE,
    build_user_prompt,
)
from src.generation.rag_pipeline import RAGPipeline
from src.retrieval.hybrid_retriever import RetrievedChunk


class FakeRetriever:
    def __init__(self, chunks: list[RetrievedChunk]):
        self._chunks = chunks

    def hybrid_search(self, query: str, top_k: int = 5) -> list[RetrievedChunk]:
        return self._chunks[:top_k]

    def vector_search(self, query: str, top_k: int = 5) -> list[RetrievedChunk]:
        return self._chunks[:top_k]

    def bm25_search(self, query: str, top_k: int = 5) -> list[RetrievedChunk]:
        return self._chunks[:top_k]


class FakeLLM:
    def __init__(self, reply: str):
        self.reply = reply
        self.called = False

    def generate(self, system_prompt: str, user_prompt: str, **kwargs) -> str:
        self.called = True
        return self.reply


def test_grounded_answer_extracts_citations():
    chunks = [
        RetrievedChunk("c1", "An agent consists of model, tools, and instructions.", "guide.pdf", 7, 0.9, "hybrid"),
        RetrievedChunk("c2", "Guardrails ensure safety.", "guide.pdf", 24, 0.7, "hybrid"),
    ]
    llm = FakeLLM("An agent has three components: model, tools, and instructions [guide.pdf, p. 7].")
    rag = RAGPipeline(retriever=FakeRetriever(chunks), llm_client=llm)

    res = rag.ask("What are the core components?")
    assert res.has_answer is True
    assert res.sources == [{"source": "guide.pdf", "page": 7}]
    assert "Kaynaklar:" in res.format_output()
    assert len(res.contexts) == 2


def test_refusal_when_context_is_insufficient():
    chunks = [
        RetrievedChunk("c1", "Agents use tools.", "guide.pdf", 7, 0.5, "hybrid"),
    ]
    llm = FakeLLM(INSUFFICIENT_CONTEXT_TOKEN)
    rag = RAGPipeline(retriever=FakeRetriever(chunks), llm_client=llm)

    res = rag.ask("Türkiye'nin başkenti neresidir?")
    assert res.has_answer is False
    assert res.answer == NO_ANSWER_MESSAGE
    assert res.sources == []
    assert "Kaynaklar:" not in res.format_output()


def test_empty_retrieval_skips_llm_call():
    llm = FakeLLM("Bu hiç dönmemeli")
    rag = RAGPipeline(retriever=FakeRetriever([]), llm_client=llm)

    res = rag.ask("Herhangi bir soru")
    assert res.has_answer is False
    assert llm.called is False
    assert res.sources == []


def test_prompt_contains_metadata():
    chunks = [RetrievedChunk("c1", "Test metni", "doc.pdf", 12, 0.8, "hybrid")]
    prompt = build_user_prompt("Soru?", chunks)
    assert "doc.pdf" in prompt
    assert "Sayfa: 12" in prompt