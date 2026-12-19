import asyncio

import pytest

from ai_gateway.evaluation import run_all_benchmarks, safe_calculate, write_reports


def test_safe_calculator_allows_basic_arithmetic_and_rejects_code():
    assert safe_calculate("2 + 3 * 4") == 14
    with pytest.raises(ValueError):
        safe_calculate("__import__('os').system('whoami')")


def test_twenty_task_benchmark_compares_quality_and_cost():
    summaries, cases = asyncio.run(run_all_benchmarks())
    by_policy = {summary.policy: summary for summary in summaries}

    assert len(cases) == 60
    assert {summary.total for summary in summaries} == {20}
    assert by_policy["always-cheap"].passed == 15
    assert by_policy["always-strong"].passed == 20
    assert by_policy["router"].passed == 20
    assert by_policy["router"].estimated_cost_usd < by_policy["always-strong"].estimated_cost_usd


def test_benchmark_writes_csv_and_summary(tmp_path):
    summaries, cases = asyncio.run(run_all_benchmarks())
    cases_path, summary_path, chart_path = write_reports(summaries, cases, tmp_path)

    assert cases_path.is_file()
    assert summary_path.is_file()
    assert chart_path.is_file()
    summary = summary_path.read_text(encoding="utf-8").lower()
    assert "always-strong" in summary
    assert "mock benchmark" in summary
