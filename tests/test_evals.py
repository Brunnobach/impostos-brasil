from __future__ import annotations

from evals.runner import run_evals


def test_offline_evals_meet_v1_thresholds() -> None:
    report = run_evals()
    failures = [
        case
        for case in report.cases
        if (not case.expect_refusal and not case.retrieval_hit) or not case.refusal_correct
    ]
    assert report.total == 20
    assert report.retrieval_hit_rate >= 0.8, failures
    assert report.citation_presence_rate >= 0.8, failures
    assert report.refusal_accuracy >= 0.8, failures
    assert all(case.refusal_correct for case in report.cases if case.expect_refusal)
