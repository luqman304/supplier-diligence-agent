import pytest
from conftest import SIREN, evidence, memo

from diligence.guardrails import check_memo, figures, strip_unsupported


def by_id(**kw):
    return {e["evidence_id"]: e for e in evidence(**kw).values()}


def rules(m, **kw):
    return {i.rule for i in check_memo(m, by_id(**kw), SIREN)}


@pytest.mark.parametrize("text,value", [
    ("€22.5 billion", 22.5e9), ("22,5 milliards d'euros", 22.5e9), ("22 522 000 000 €", 22522e6),
    ("1,177,470,588 euros", 1177470588), ("a loss of -4.2 million", 4.2e6), ("3.5 M€", 3.5e6), ("145 contracts", 145),
])
def test_reads_english_and_french_figures(text, value):
    assert [v for _, v, _ in figures(text)] == [pytest.approx(value)]


def test_dates_are_not_figures():
    assert figures("Created on 1984-09-19, amended 3 mars") == []


def test_supported_claim_passes():
    assert rules(memo()) == set()


@pytest.mark.parametrize("text,ids,rule", [
    ("Revenue was 31 billion euros in 2024.", [f"REG-{SIREN}"], "unsupported_figure"),
    ("Net loss was -9.9 million euros in 2024.", [f"REG-{SIREN}"], "unsupported_figure"),
    ("It won 145 contracts.", [f"REG-{SIREN}"], "unsupported_figure"),  # true, but the wrong source is cited
    ("It was created on 1985-09-19.", [f"REG-{SIREN}"], "unsupported_date"),
    ("It is well regarded.", [], "uncited"),
    ("It was sanctioned.", ["WEB-invented"], "unknown_evidence"),
])
def test_unsupported_claims_are_caught(text, ids, rule):
    assert rule in rules(memo(text, ids))


def test_insolvency_cannot_be_hidden_or_waved_through():
    assert rules(memo(), insolvency=2) == {"ignored_insolvency", "undisclosed_insolvency"}
    honest = memo("A liquidation ruling was published on 2026-05-04.", [f"BODACC-{SIREN}"], "escalate")
    assert rules(honest, insolvency=2) == set()


def test_closed_company_must_be_escalated():
    assert "closed_company" in rules(memo(), active=False)


def test_mandatory_sources():
    partial = {k: v for k, v in by_id().items() if not k.startswith("BODACC")}
    assert "missing_source" in {i.rule for i in check_memo(memo(), partial, SIREN)}


def test_stripping_leaves_only_supported_claims():
    bad = memo("Revenue was 31 billion euros.")
    issues = check_memo(bad, by_id(), SIREN)
    cleaned = strip_unsupported(bad, issues, by_id())
    assert cleaned.recommendation == "escalate" and cleaned.sections == []
    assert check_memo(cleaned, by_id(), SIREN) == []
