import json
from pathlib import Path
import time
import pandas as pd
import streamlit as st
from src.generation.llm_client import GeminiLLMClient
from src.generation.rag_pipeline import RAGPipeline
from src.retrieval.embedder import GeminiEmbedder
from src.retrieval.hybrid_retriever import HybridRetriever
from src.retrieval.vector_store import ChromaVectorStore

SUMMARY_REPORT_PATH = Path("data/eval/summary_report.json")


def load_summary_report(path: Path = SUMMARY_REPORT_PATH) -> dict | None:
    """Kaydedilmiş Ragas değerlendirme özetini okur."""
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


@st.cache_resource
def init_pipeline() -> tuple[RAGPipeline, ChromaVectorStore, GeminiLLMClient]:
    """Vektör veritabanı, retriever ve LLM istemcisini tek seferde yükler."""
    store = ChromaVectorStore()
    embedder = GeminiEmbedder()
    retriever = HybridRetriever(vector_store=store, embedder=embedder)
    llm = GeminiLLMClient()
    rag = RAGPipeline(retriever=retriever, llm_client=llm)
    return rag, store, llm


def render_chat_tab(rag: RAGPipeline, search_mode: str, top_k: int) -> None:
    if "messages" not in st.session_state:
        st.session_state.messages = []

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg["role"] == "assistant" and msg.get("meta"):
                meta = msg["meta"]
                status_text = "Cevaplandı" if meta["has_answer"] else "Doküman Dışı Ret"
                st.caption(
                    f"Mod: `{meta['search_mode']}` | Durum: **{status_text}** | "
                    f"Süre: `{meta['latency']}s` | Bağlam: `{len(meta['contexts'])} parça`"
                )
                if meta["sources"]:
                    src_str = " · ".join(
                        f"`{s['source']} (p. {s['page']})`" for s in meta["sources"]
                    )
                    st.markdown(f"**Kaynaklar:** {src_str}")
                if meta["contexts"]:
                    with st.expander("Getirilen Bağlam Parçalarını İncele"):
                        for i, ctx in enumerate(meta["contexts"], start=1):
                            st.markdown(f"**Parça {i}**")
                            st.text(ctx)
                            if i < len(meta["contexts"]):
                                st.divider()

    prompt = st.chat_input("Doküman hakkında bir soru sor (TR veya EN)...")
    if not prompt:
        return

    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Bağlam aranıyor ve cevap üretiliyor..."):
            start = time.perf_counter()
            res = rag.ask(prompt, top_k=top_k, search_mode=search_mode)
            elapsed = round(time.perf_counter() - start, 2)

        st.markdown(res.answer)
        status_text = "Cevaplandı" if res.has_answer else "Doküman Dışı Ret"
        st.caption(
            f"Mod: `{res.search_mode}` | Durum: **{status_text}** | "
            f"Süre: `{elapsed}s` | Bağlam: `{len(res.contexts)} parça`"
        )

        if res.sources:
            src_str = " · ".join(
                f"`{s['source']} (p. {s['page']})`" for s in res.sources
            )
            st.markdown(f"**Kaynaklar:** {src_str}")

        if res.contexts:
            with st.expander("Getirilen Bağlam Parçalarını İncele"):
                for i, ctx in enumerate(res.contexts, start=1):
                    st.markdown(f"**Parça {i}**")
                    st.text(ctx)
                    if i < len(res.contexts):
                        st.divider()

        st.session_state.messages.append(
            {
                "role": "assistant",
                "content": res.answer,
                "meta": {
                    "search_mode": res.search_mode,
                    "has_answer": res.has_answer,
                    "sources": res.sources,
                    "contexts": res.contexts,
                    "latency": elapsed,
                },
            }
        )


def render_eval_tab() -> None:
    report = load_summary_report()
    if not report or "vector" not in report or "hybrid" not in report:
        st.info(
            "Değerlendirme raporu bulunamadı. Önce `python -m src.evaluation.evaluate_ragas` "
            "komutunu çalıştırarak `data/eval/summary_report.json` dosyasını oluşturun."
        )
        return

    vec = report["vector"]
    hyb = report["hybrid"]

    st.subheader("Hybrid Search vs. Vector-Only (30 Soruluk Golden Dataset)")

    col1, col2, col3, col4 = st.columns(4)
    v_rec = vec["ragas"].get("context_recall", 0.0)
    h_rec = hyb["ragas"].get("context_recall", 0.0)
    col1.metric("Context Recall", f"{h_rec:.2%}", f"{h_rec - v_rec:+.2%}")

    v_faith = vec["ragas"].get("faithfulness", 0.0)
    h_faith = hyb["ragas"].get("faithfulness", 0.0)
    col2.metric("Faithfulness", f"{h_faith:.2%}", f"{h_faith - v_faith:+.2%}")

    v_prec = vec["ragas"].get("llm_context_precision_with_reference", 0.0)
    h_prec = hyb["ragas"].get("llm_context_precision_with_reference", 0.0)
    col3.metric("Context Precision", f"{h_prec:.2%}", f"{h_prec - v_prec:+.2%}")

    h_ref = hyb["refusal"].get("refusal_accuracy", 0.0)
    v_ref = vec["refusal"].get("refusal_accuracy", 0.0)
    col4.metric("Refusal Accuracy", f"{h_ref:.2%}", f"{h_ref - v_ref:+.2%}")

    comparison_df = pd.DataFrame(
        {
            "Vector-Only": {
                "Context Recall": v_rec,
                "Faithfulness": v_faith,
                "Context Precision": v_prec,
                "Refusal Accuracy": v_ref,
            },
            "Hybrid (RRF)": {
                "Context Recall": h_rec,
                "Faithfulness": h_faith,
                "Context Precision": h_prec,
                "Refusal Accuracy": h_ref,
            },
        }
    )

    st.bar_chart(comparison_df)
    st.dataframe(comparison_df.style.format("{:.4f}"), use_container_width=True)

    st.caption(
        f"False Refusals → Vector: {vec['refusal']['false_refusals']}/{vec['refusal']['answerable_total']} | "
        f"Hybrid: {hyb['refusal']['false_refusals']}/{hyb['refusal']['answerable_total']}"
    )


def main() -> None:
    st.set_page_config(
        page_title="RAG From Scratch",
        page_icon="🔎",
        layout="wide",
    )
    st.title("🔎 RAG From Scratch")
    st.caption(
        "ChromaDB + BM25 (RRF Hybrid Search) + Gemini API + Strict Citations & Refusal Guard"
    )

    try:
        rag, store, llm = init_pipeline()
    except Exception as e:
        st.error(f"Pipeline başlatılamadı: {e}")
        st.stop()

    with st.sidebar:
        st.header("Ayarlar")
        search_mode = st.selectbox(
            "Arama Modu",
            options=["hybrid", "vector", "bm25"],
            index=0,
            help="Hybrid mod, vektör ve BM25 sonuçlarını Reciprocal Rank Fusion (RRF) ile birleştirir.",
        )
        top_k = st.slider("Top-K Bağlam Sayısı", min_value=1, max_value=10, value=5)

        st.divider()
        st.subheader("Sistem Durumu")
        st.metric("İndekslenen Chunk", store.count())
        st.text(f"LLM: {llm.model_name}")

        if st.button("Sohbeti Temizle", use_container_width=True):
            st.session_state.messages = []
            st.rerun()

    tab_chat, tab_eval = st.tabs(["💬 Soru-Cevap", "📊 Ragas Değerlendirme"])
    with tab_chat:
        render_chat_tab(rag, search_mode=search_mode, top_k=top_k)
    with tab_eval:
        render_eval_tab()


if __name__ == "__main__":
    main()