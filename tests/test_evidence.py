"""The checks that stand between a model's answer and the reader."""
import pytest

from rag.chunking import Chunk
from rag.numbers import figures
from rag.verify import Evidence, check_claim, check_rewrite
from tools.calculator import calculate


def values(text):
    return [(f.value, f.unit) for f in figures(text)]


@pytest.mark.parametrize("text,expected", [
    ("Revenue was $4.2m, up 35%", [(4_200_000, ""), (35, "%")]),
    ("A$1,234,567.50 in FY2026", [(1_234_567.5, "")]),
    ("three customers and 12 staff", [(3, ""), (12, "")]),
    ("$3 million to 1.5bn", [(3_000_000, ""), (1_500_000_000, "")]),
    ("section 4 of ISO27001 v2.1", [(4, "")]),
    ("5 monkeys", [(5, "")]),
    ("no numbers", []),
])
def test_reading_figures(text, expected):
    assert values(text) == expected


@pytest.mark.parametrize("claim,source,ok", [
    ("$4.2m", "4,213,000", True),
    ("$4.2m", "4,260,000", False),
    ("$5m", "4.6m", False),
    ("35%", "35", False),
    ("about 35%", "34.8%", True),
    ("35%", "34.4%", False),
    ("12", "12.4", False),
    ("4,213,000", "$4.213m", True),
])
def test_rounding_is_allowed_but_changing_is_not(claim, source, ok):
    assert figures(claim)[0].matches(figures(source)[0]) is ok


@pytest.fixture
def evidence():
    found = Evidence()
    found.add_passage(Chunk("a#1", "deck.md", "Investor deck", "FY2026 results",
                            "Annual recurring revenue reached **$4,213,000**.\nNet churn was 2.1% a month.", {}))
    found.add_passage(Chunk("b#1", "lease.md", "Lease", "Term", "The lease ends on 30 June 2029 unless renewed.", {}))
    return found


def claim(text, *citations):
    return {"text": text, "citations": [{"source": s, "quote": q} for s, q in citations]}


def test_a_supported_claim_passes(evidence):
    assert check_claim(claim("ARR was $4.2m in FY2026", ("P1", "recurring revenue reached $4,213,000")), evidence) == []


@pytest.mark.parametrize("bad,reason", [
    (claim("ARR was $4.2m"), "cites nothing"),
    (claim("ARR was $4.2m", ("P9", "recurring revenue reached")), "not a passage"),
    (claim("ARR was $4.2m", ("P2", "recurring revenue reached $4,213,000")), "not in that passage"),
    (claim("ARR was $4.2m", ("P1", "revenue grew to $4,213,000")), "not in that passage"),
    (claim("ARR was $4.2m", ("P1", "$4")), "too short"),
    (claim("ARR was $5.2m", ("P1", "recurring revenue reached $4,213,000")), "figure $5.2m"),
    (claim("Churn was 2.1% a year from 40 customers", ("P1", "Net churn was 2.1% a month")), "figure 40"),
    (claim("", ("P1", "Net churn was 2.1% a month")), "empty"),
    ({"text": "ARR was $4.2m", "citations": "P1"}, "cites nothing"),
])
def test_unsupported_claims_fail_with_a_usable_reason(evidence, bad, reason):
    assert reason in " ".join(check_claim(bad, evidence))


def test_a_year_from_the_question_is_not_a_new_fact(evidence):
    good = claim("In 2027 churn was 2.1% a month", ("P1", "Net churn was 2.1% a month"))
    assert check_claim(good, evidence, "What was churn in 2027?") == []
    assert "2027" in " ".join(check_claim(good, evidence, "What was churn?"))


def test_calculations_need_known_inputs_and_support_claims(evidence):
    assert calculate("4213000 / 12", evidence) == "C1 = 351,083"
    assert calculate("C1 * 2", evidence).startswith("C2 = 702,167")
    with pytest.raises(ValueError, match="999 is not in any passage"):
        calculate("4213000 * 999", evidence)
    supported = claim("Monthly recurring revenue is about $351k", ("C1", ""), ("P1", "revenue reached $4,213,000"))
    assert check_claim(supported, evidence) == []
    assert "at least one quoted passage" in check_claim(claim("It is $351k", ("C1", "")), evidence)[0]


@pytest.mark.parametrize("expression", ["__import__('os')", "(1).real", "1/0", "2**1000", "[1]", "lambda: 1", "C9"])
def test_the_calculator_only_does_arithmetic(evidence, expression):
    with pytest.raises((ValueError, SyntaxError)):
        calculate(expression, evidence)


def test_a_report_may_not_add_figures_or_citations():
    findings = ["- ARR was $4.2m [t1.1]\n- Churn was 2.1% [t1.2]"]
    marks = ["t1.1", "t1.2"]
    assert check_rewrite("1. ARR is $4.2m [t1.1].\n2. There are 3 risks.", findings, marks) == []
    assert "figure $6.0m" in check_rewrite("ARR is $6.0m [t1.1]", findings, marks)[0]
    assert "[t9.1] does not exist" in check_rewrite("ARR is $4.2m [t9.1] [t1.1]", findings, marks)[0]
    assert "no finding is cited" in check_rewrite("ARR is $4.2m", findings, marks)[0]
