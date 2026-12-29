import pytest
from src.agent import build_agent

agent = build_agent()


@pytest.mark.parametrize(
    "query,expected_source",
    [
        ("What should happen when ETL finds NULL prices?", "etl_runbook.md"),
        ("How many retries for flaky Playwright tests in CI?", "qa_policy.md"),
        ("What normalization standard is required for SQL tables?", "db_standards.md"),
    ],
)
def test_grounded_retrieval(query, expected_source):
    result = agent.invoke({"query": query})
    assert result["status"] == "grounded"
    assert result["source"] == expected_source
    assert expected_source in result["answer"]


def test_out_of_scope_triggers_fallback():
    result = agent.invoke({"query": "Best recipe for biryani with air fryer potatoes"})
    assert result["status"] == "fallback"
    assert "Escalating" in result["answer"]