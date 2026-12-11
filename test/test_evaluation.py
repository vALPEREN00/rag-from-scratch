import json
from pathlib import Path
from src.evaluation.run_inference import DATASET_PATH, compute_refusal_metrics


def test_eval_dataset_schema_and_balance():
    assert DATASET_PATH.exists(), "data/eval/eval_dataset.json bulunamadı"
    data = json.loads(Path(DATASET_PATH).read_text(encoding="utf-8"))

    assert len(data) >= 30
    ids = [item["id"] for item in data]
    assert len(ids) == len(set(ids)), "Tekrarlanan soru ID'si var"

    answerable = [item for item in data if item["answerable"]]
    unanswerable = [item for item in data if not item["answerable"]]
    assert len(answerable) >= 20
    assert len(unanswerable) >= 5

    for item in answerable:
        assert item["question"].strip()
        assert item["ground_truth"].strip()


def test_compute_refusal_metrics():
    sample_records = [
        {"answerable": True, "has_answer": True},
        {"answerable": True, "has_answer": True},
        {"answerable": True, "has_answer": False},   # false refusal
        {"answerable": False, "has_answer": False},  # correct refusal
        {"answerable": False, "has_answer": True},   # hallucination!
    ]
    stats = compute_refusal_metrics(sample_records)
    assert stats["correct_refusals"] == 1
    assert stats["refusal_accuracy"] == 0.5
    assert stats["false_refusals"] == 1
    assert stats["answer_rate"] == round(2 / 3, 4)