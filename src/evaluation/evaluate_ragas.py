import json
import os
from pathlib import Path
from dotenv import load_dotenv
import argparse
import pandas as pd
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from ragas import EvaluationDataset, SingleTurnSample, evaluate
from ragas.embeddings import LangchainEmbeddingsWrapper
from ragas.llms import LangchainLLMWrapper
from ragas.metrics import (
    Faithfulness,
    LLMContextPrecisionWithReference,
    LLMContextRecall,
    ResponseRelevancy,
)
from ragas.run_config import RunConfig
from src.evaluation.run_inference import compute_refusal_metrics, load_json



load_dotenv(override=True)

EVAL_DIR = Path("data/eval")
SUMMARY_PATH = EVAL_DIR / "summary_report.json"


def build_ragas_evaluators():
    api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    if not api_key:
        raise ValueError("GEMINI_API_KEY .env dosyasında bulunamadı.")

    llm_model = os.getenv("LLM_MODEL", "gemini-3.5-flash-lite")
    embed_model = os.getenv("EMBEDDING_MODEL", "gemini-embedding-001")
    if not embed_model.startswith("models/"):
        embed_model = f"models/{embed_model}"

    llm = LangchainLLMWrapper(
        ChatGoogleGenerativeAI(
            model=llm_model,
            google_api_key=api_key,
            temperature=0.0,
        )
    )
    embeddings = LangchainEmbeddingsWrapper(
        GoogleGenerativeAIEmbeddings(
            model=embed_model,
            google_api_key=api_key,
        )
    )
    return llm, embeddings


def evaluate_mode(mode: str, evaluator_llm, evaluator_embeddings) -> dict:
    results_path = EVAL_DIR / f"results_{mode}.json"
    records = load_json(results_path)
    if not records:
        raise FileNotFoundError(
            f"{results_path} bulunamadı. Önce run_inference.py çalıştırın."
        )

    refusal_stats = compute_refusal_metrics(records)
    answerable_records = [r for r in records if r["answerable"]]

    samples = [
        SingleTurnSample(
            user_input=r["question"],
            response=r["answer"],
            retrieved_contexts=r["contexts"],
            reference=r["ground_truth"],
        )
        for r in answerable_records
    ]
    eval_dataset = EvaluationDataset(samples=samples)

    metrics = [
        Faithfulness(),
        LLMContextRecall(),
        LLMContextPrecisionWithReference(),
        ResponseRelevancy(strictness = 1),
    ]

    # Free tier rate-limit'e takılmamak için tek worker + yüksek retry
    run_config = RunConfig(
        timeout=180,
        max_retries=6,
        max_wait=60,
        max_workers=1,
    )

    print(f"\n=== Ragas Değerlendirmesi Başlıyor | Mod: {mode} ({len(samples)} soru) ===")
    result = evaluate(
        dataset=eval_dataset,
        metrics=metrics,
        llm=evaluator_llm,
        embeddings=evaluator_embeddings,
        run_config=run_config,
        raise_exceptions=False,
    )

    df = result.to_pandas()
    df.to_csv(EVAL_DIR / f"ragas_detailed_{mode}.csv", index=False, encoding="utf-8")

    metric_cols = [
        col
        for col in df.columns
        if col not in ("user_input", "response", "retrieved_contexts", "reference")
    ]
    ragas_scores = {
        col: round(float(df[col].dropna().mean()), 4)
        for col in metric_cols
        if not df[col].dropna().empty
    }

    avg_latency = round(
        sum(r["latency_sec"] for r in records) / len(records), 2
    )

    return {
        "mode": mode,
        "ragas": ragas_scores,
        "refusal": refusal_stats,
        "avg_latency_sec": avg_latency,
    }


def print_comparison_table(report: dict[str, dict]) -> None:
    vec = report.get("vector", {})
    hyb = report.get("hybrid", {})

    print("\n" + "=" * 72)
    print(f"{'METRİK':<38} | {'VECTOR':>10} | {'HYBRID':>10} | {'FARK':>8}")
    print("-" * 72)

    all_ragas_keys = sorted(
        set(vec.get("ragas", {}).keys()) | set(hyb.get("ragas", {}).keys())
    )
    for k in all_ragas_keys:
        v = vec.get("ragas", {}).get(k, 0.0)
        h = hyb.get("ragas", {}).get(k, 0.0)
        diff = h - v
        print(f"{k:<38} | {v:>10.4f} | {h:>10.4f} | {diff:>+8.4f}")

    v_ref = vec.get("refusal", {}).get("refusal_accuracy", 0.0)
    h_ref = hyb.get("refusal", {}).get("refusal_accuracy", 0.0)
    print(f"{'refusal_accuracy (unanswerable)':<38} | {v_ref:>10.4f} | {h_ref:>10.4f} | {h_ref - v_ref:>+8.4f}")

    v_lat = vec.get("avg_latency_sec", 0.0)
    h_lat = hyb.get("avg_latency_sec", 0.0)
    print(f"{'avg_latency_sec':<38} | {v_lat:>10.2f} | {h_lat:>10.2f} | {h_lat - v_lat:>+8.2f}")
    print("=" * 72)

def load_saved_mode_summary(mode: str) -> dict:
    records = load_json(EVAL_DIR / f"results_{mode}.json")
    df = pd.read_csv(EVAL_DIR / f"ragas_detailed_{mode}.csv")
    metric_cols = [
        col
        for col in df.columns
        if col not in ("user_input", "response", "retrieved_contexts", "reference")
    ]
    ragas_scores = {
        col: round(float(df[col].dropna().mean()), 4)
        for col in metric_cols
        if not df[col].dropna().empty
    }
    avg_latency = round(sum(r["latency_sec"] for r in records) / len(records), 2)
    return {
        "mode": mode,
        "ragas": ragas_scores,
        "refusal": compute_refusal_metrics(records),
        "avg_latency_sec": avg_latency,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--mode",
        choices=["vector", "hybrid", "summary"],
        default="hybrid",
        help="Tek mod çalıştır veya kayıtlı CSV'lerden özet tablo üret",
    )
    args = parser.parse_args()

    if args.mode in ("vector", "hybrid"):
        evaluator_llm, evaluator_embeddings = build_ragas_evaluators()
        evaluate_mode(args.mode, evaluator_llm, evaluator_embeddings)

    report = {}
    for m in ("vector", "hybrid"):
        csv_path = EVAL_DIR / f"ragas_detailed_{m}.csv"
        if csv_path.exists():
            report[m] = load_saved_mode_summary(m)

    if report:
        SUMMARY_PATH.write_text(
            json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        print_comparison_table(report)
        print(f"\nRapor kaydedildi: {SUMMARY_PATH}")


if __name__ == "__main__":
    main()