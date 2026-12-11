import re
from src.retrieval.hybrid_retriever import RetrievedChunk

INSUFFICIENT_CONTEXT_TOKEN = "INSUFFICIENT_CONTEXT"

NO_ANSWER_MESSAGE = (
    "Bilmiyorum. Bu sorunun cevabı sağlanan dokümnanlarda bulunmamaktadır."
)

SYSTEM_PROMPT = f""" Sen yalnızca sağlanan doküman parçalarına dayanarak cevap veren titiz bir RAG asistanısın.

Kurallar:
1. SADECE aşağıda verilen "Bağlam" (Context) içindeki bilgileri kullan. Kendi genel bilgini veya dış kaynaklı bilgileri ASLA kullanma.
2. Kullanıcının sorduğu dilde cevap ver (soru Türkçeyse Türkçe, İngilizceyse İngilizce cevapla).
3. Verdiğin her önemli bilginin sonuna mutlaka kaynak ve sayfa referansı ekle. Format birebir şöyle olmalı: [dosya_adi, p. sayfa_no] (örnek: [openai_agents_guide.pdf, p. 7]).
4. Eğer sorunun cevabı verilen bağlamda yoksa veya bağlam kesin bir cevap vermek için yetersizse, başka hiçbir şey yazmadan SADECE şu kelimeyi döndür: {INSUFFICIENT_CONTEXT_TOKEN}
"""

def build_context_block(chunks: list[RetrievedChunk]) -> str:
    """ Bulunan parçaları LLM'in okuyabileceği numaraları ve kaynaklı formata çevirir."""
    blocks: list[str] = []
    for idx, chunk in enumerate(chunks, start=1):
        blocks.append(
            f"[Parça {idx} | Kaynak: {chunk.source} | Sayfa: {chunk.page}]\n{chunk.text}"
        )
    return "\n\n".join(blocks)

def build_user_prompt(query: str, chunks: list[RetrievedChunk]) -> str:
    context = build_context_block(chunks)
    return f"Bağlam:\n{context}\n\nSoru: {query}\n\nCevap:"

def extract_citations(answer: str, retrieved_chunks: list[RetrievedChunk]) -> list[dict]:
    """
    Cevap metnindeki atıfları yakalar.
    Eğer cevap verildiyse ama model etiket formatını atladıysa getirilen kaynaklara düşer.
    """

    pattern = r"\[([^,\]]+),\s*p\.\s*(\d+)\]"
    matches = re.findall(pattern, answer)

    seen: set[tuple[str,int]] = set()
    sources: list[dict] = []

    for source, page_str in matches:
        key = (source.strip(), int(page_str))
        if key not in seen:
            seen.add(key)
            sources.append({"source": key[0], "page": key[1]})

    if not sources:
        for chunk in retrieved_chunks:
            key = (chunk.source, chunk.page)
            if key not in seen:
                seen.add(key)
                sources.append({"source": key[0], "page": key[1]})

    return sorted(sources, key=lambda x: (x["source"], x["page"]))