import argparse
import json
import time
from pathlib import Path
from src.generation.llm_client import GeminiLLMClient
from src.generation.rag_pipeline import RAGPipeline, SearchMode
from src.retrieval.embedder import GeminiEmbedder
from src.retrieval.hybrid_retriever import HybridRetriever
from src.retrieval.vector_store import ChromaVectorStore

DATASET_PATH = Path("data/eval/eval_dataset.json")
EVAL_DIR = Path("data/eval")

def load_json(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return json.loads(path.read_text(encoding="utf-8"))


def save_json(path: Path, data: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data,ensure_ascii=False, indent= 2), encoding="utf-8")

def compute_refusal_metrics(records: list[dict]) -> dict:
    """Doküman dışı sorularda bilmiyorum doğruluğunu cevaplanabilir sorulardaki yanlış ret oranını hesaplar."""
    unanswerable = [r for r in records if not r["answerable"]]
    answerable = [r for r in records if r["answerable"]]

    correct_refusals = sum(1 for r in unanswerable if not r["has_answer"])
    false_refusals = sum(1 for r in answerable if not r["has_answer"])

    return{
        "unanswerable_total": len(unanswerable),
        "correct_refusals": correct_refusals,
        "refusal_accuracy": round(correct_refusals / len(unanswerable), 4)
        if unanswerable
        else 0.0,
        "answerable_total": len(answerable),
        "false_refusals": false_refusals,
        "answer_rate": round(
            (len(answerable) - false_refusals) / len(answerable), 4
        )
        if answerable
        else 0.0,
    }

def run_mode(
    rag: RAGPipeline,
    dataset: list[dict],
    mode: SearchMode,
    top_k: int = 5,
    sleep_sec: float = 2.0,
) -> list[dict]:
    out_path = EVAL_DIR / f"results_{mode}.json"
    existing = load_json(out_path)
    done_by_id = {row["id"]: row for row in existing}

    print(f"\n=== Inference Başlıyor | Mod: {mode} | Tamamlanan: {len(done_by_id)}/{len(dataset)} ===")

    for idx, item in enumerate(dataset, start=1):
        qid = item["id"]
        if qid in done_by_id:
            continue

        start = time.perf_counter()
        res = rag.ask(item["question"], top_k=top_k, search_mode=mode)
        elapsed = round(time.perf_counter() - start, 2)

        record = {
            "id": qid,
            "category": item["category"],
            "answerable": item["answerable"],
            "question": item["question"],
            "ground_truth": item["ground_truth"],
            "answer": res.answer,
            "contexts": res.contexts,
            "sources": res.sources,
            "has_answer": res.has_answer,
            "search_mode": mode,
            "latency_sec": elapsed,
        }
        done_by_id[qid] = record

        # Her sorudan sonra checkpoint kaydet
        ordered = [done_by_id[d["id"]] for d in dataset if d["id"] in done_by_id]
        save_json(out_path, ordered)

        status = "CEVAPLANDI" if res.has_answer else "REDDEDILDI"
        print(f"[{idx:02d}/{len(dataset)}] {qid} ({item['category']}) -> {status} ({elapsed}s)")

        if idx < len(dataset):
            time.sleep(sleep_sec)

    final_records = [done_by_id[d["id"]] for d in dataset if d["id"] in done_by_id]
    metrics = compute_refusal_metrics(final_records)
    print(f"\n[{mode.upper()} ÖZET] Refusal Accuracy: {metrics['refusal_accuracy']:.2%} "
          f"({metrics['correct_refusals']}/{metrics['unanswerable_total']}) | "
          f"False Refusals: {metrics['false_refusals']}/{metrics['answerable_total']}")
    return final_records


def main() -> None:
    parser = argparse.ArgumentParser(description="RAG değerlendirme inference çalıştırıcısı")
    parser.add_argument(
        "--mode",
        choices=["vector", "hybrid", "both"],
        default="both",
        help="Çalıştırılacak arama modu",
    )
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--sleep", type=float, default=2.0)
    args = parser.parse_args()

    dataset = load_json(DATASET_PATH)
    if not dataset:
        raise FileNotFoundError(f"Veri seti bulunamadı: {DATASET_PATH}")

    store = ChromaVectorStore()
    embedder = GeminiEmbedder()
    retriever = HybridRetriever(vector_store=store, embedder=embedder)
    llm = GeminiLLMClient()
    rag = RAGPipeline(retriever=retriever, llm_client=llm)

    modes: list[SearchMode] = ["vector", "hybrid"] if args.mode == "both" else [args.mode]
    for mode in modes:
        run_mode(rag, dataset, mode=mode, top_k=args.top_k, sleep_sec=args.sleep)


if __name__ == "__main__":
    main()