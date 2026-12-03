"""Verification test for R9 Mini Evaluation Harness in offline fake-LLM mode."""

from __future__ import annotations

from evals.run_eval import run_evaluations


async def test_eval_harness_passes_all_five_cases_offline() -> None:
    results = await run_evaluations(llm_mode="fake")
    assert len(results) == 5
    for result in results:
        assert result.passed is True, f"{result.case_id} failed: {result.detail}"
