from pathlib import Path
from app import load_summary_report


def test_load_summary_report_returns_none_for_missing_file(tmp_path: Path):
    assert load_summary_report(tmp_path / "nonexistent.json") is None


def test_load_summary_report_parses_existing_report():
    report = load_summary_report()
    assert report is not None
    assert "vector" in report
    assert "hybrid" in report
    assert report["hybrid"]["ragas"]["faithfulness"] >= 0.9