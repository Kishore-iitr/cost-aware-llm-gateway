"""Grader cases: equivalent answers must pass, near-misses must fail."""

import pytest

from llmrouter.grade import grade_gsm8k, grade_item, grade_math500, grade_mmlu_pro, normalize_math


@pytest.mark.parametrize(
    "text, gold, correct",
    [
        (r"\boxed{72}", "72", True),
        (r"\boxed{72.0}", "72", True),
        (r"\boxed{\$1,234}", "1234", True),
        ("The answer is 18 dollars.", "18", True),
        (r"\boxed{71}", "72", False),
        (r"\boxed{720}", "72", False),
        ("no answer", "72", False),
        (r"\boxed{-3}", "-3", True),
    ],
)
def test_grade_gsm8k(text, gold, correct):
    assert grade_gsm8k(text, gold).correct is correct


@pytest.mark.parametrize(
    "pred, gold, correct",
    [
        (r"\dfrac{14}{3}", r"\frac{14}{3}", True),  # string fast path
        ("0.5", r"\frac{1}{2}", True),
        ("5", "x=5", True),
        ("x=5", "5", True),
        ("18.90", r"\$18.90", True),
        ("145", r"145^\circ", True),
        ("B", r"\text{(B)}", True),
        ("C", r"\text{(B)}", False),
        ("Evelyn", r"\text{Evelyn}", True),
        ("-2, 1", "1,-2", True),
        ("10080", r"10,\!080", True),
        (r"(-\infty,2)\cup(3,\infty)", r"(-\infty, 2) \cup (3, \infty)", True),
        ("(3,4)", "(3,4]", False),  # open vs half-open interval
        (r"\frac{1}{3}", r"\frac{1}{2}", False),
        (r"\frac{1}{\sqrt{3}}", r"\frac{\sqrt{3}}{3}", True),
        (r"1+\sqrt{19}, 1-\sqrt{19}", r"1 \pm \sqrt{19}", True),
        ("40", "4", False),
        # ordinal suffixes (math-verify reads 12^{th} as a power)
        (r"12^{\text{th}} \text{ grade}", "12", True),  # math500-test/prealgebra/1865
        (r"12^{th} grade", "12", True),
        (r"12^\text{th}", "12", True),
        (r"12^{\mathrm{th}}", "12", True),
        ("12th", "12", True),
        (r"13^{\text{th}} \text{ grade}", "12", False),
        ("12^2", "12", False),
        # gold is one option letter: grade the single option letter in the reply
        (r"\text{(E) Hyperbola}", r"\text{(E)}", True),  # math500-test/precalculus/452
        ("(E)", r"\text{(E)}", True),
        (r"(A) Line", r"\text{(E)}", False),
        (r"(E) or (C)", r"\text{(E)}", False),  # two options named: not an answer
        (r"\text{Hyperbola}", r"\text{(E)}", False),  # option text without its letter
    ],
)
def test_grade_math500(pred, gold, correct):
    g = grade_math500("Work... \\boxed{" + pred + "}", gold)
    assert g.correct is correct, g


def test_grade_math500_no_answer():
    g = grade_math500("I am not sure.", "4")
    assert g.correct is False and g.pred is None and g.method == "none"


def test_normalize_math():
    assert normalize_math(r"\left( 3, \dfrac{\pi}{2} \right)") == r"(3,\frac{\pi}{2})"
    assert normalize_math(r"\text{even}") == "even"


@pytest.mark.parametrize(
    "text, gold, n, correct",
    [
        ("The answer is (C)", "C", 10, True),
        ("The answer is (D)", "C", 10, False),
        ("C", "C", 4, True),
        ("no letter given", "C", 10, False),
    ],
)
def test_grade_mmlu_pro(text, gold, n, correct):
    assert grade_mmlu_pro(text, gold, n).correct is correct


def test_grade_item_dispatch():
    item = {"source": "mmlu_pro", "gold": "B", "options": ["x", "y", "z"]}
    assert grade_item(item, "The answer is (B)").correct
    with pytest.raises(ValueError):
        grade_item({"source": "other", "gold": "1"}, "1")
