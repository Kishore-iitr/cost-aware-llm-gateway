"""Hand cases for the answer extractors (they decide every accuracy number)."""

import pytest

from llmrouter.extract import extract_choice, extract_math, extract_number, last_boxed, to_number

# ---------------------------------------------------------------- \boxed{}


@pytest.mark.parametrize(
    "text, expected",
    [
        (r"so the answer is \boxed{42}.", "42"),
        (r"\boxed{\frac{14}{3}}", r"\frac{14}{3}"),
        (r"nested \boxed{\left(3, \frac{\pi}{2}\right)} done", r"\left(3, \frac{\pi}{2}\right)"),
        (r"first \boxed{1} then corrected \boxed{2}", "2"),  # last box wins
        (r"$\boxed 5$", "5"),  # brace-less form
        (r"\fbox{7}", "7"),
        (r"\boxed{x \in [-2,7]}", r"x \in [-2,7]"),
        (r"\boxed{\text{(B)}}", r"\text{(B)}"),
        ("no box here", None),
        (r"broken \boxed{12", None),  # unbalanced braces
    ],
)
def test_last_boxed(text, expected):
    assert last_boxed(text) == expected


# ---------------------------------------------------------------- math answers


@pytest.mark.parametrize(
    "text, expected, method",
    [
        (r"Thus $x = 3$, so \boxed{3}", "3", "boxed"),
        ("The answer is 17.", "17", "phrase"),
        ("Final answer: $\\frac{1}{2}$", "\\frac{1}{2}", "phrase"),
        ("**Final Answer:** 6+9i", "6+9i", "phrase"),
        ("The final answer is $\\boxed{204_5}$.", "204_5", "boxed"),
        ("I computed 5 and then 7 but am unsure.", None, "none"),  # no last-number fallback
        ("", None, "none"),
        (None, None, "none"),
    ],
)
def test_extract_math(text, expected, method):
    assert extract_math(text) == (expected, method)


# ---------------------------------------------------------------- GSM8K numbers and units


@pytest.mark.parametrize(
    "s, expected",
    [
        ("72", 72.0),
        ("1,234", 1234.0),
        (r"\$1,234.50", 1234.5),
        (r"18 \text{ dollars}", 18.0),
        ("18 dollars", 18.0),
        (r"75\%", 75.0),
        ("75%", 75.0),
        (r"\frac{3}{4}", 0.75),
        (r"-\frac{3}{4}", -0.75),
        ("3/4", 0.75),
        (r"10,\!080", 10080.0),
        ("−5", -5.0),  # unicode minus
        (r"5 \text{ cm}", 5.0),
        ("no number", None),
    ],
)
def test_to_number(s, expected):
    assert to_number(s) == expected


@pytest.mark.parametrize(
    "text, expected, method",
    [
        (r"She earns 3*6 = 18 dollars. \boxed{18}", 18.0, "boxed"),
        (r"\boxed{\$18.00}", 18.0, "boxed"),
        ("The answer is 1,250 apples.", 1250.0, "phrase"),
        ("Total = 5 + 7 = 12\n#### 12", 12.0, "hashes"),
        ("He has 3 cats and 4 dogs, so 7 pets", 7.0, "last_number"),
        ("I cannot tell.", None, "none"),
    ],
)
def test_extract_number(text, expected, method):
    assert extract_number(text) == (expected, method)


# ---------------------------------------------------------------- multiple choice letters


@pytest.mark.parametrize(
    "text, n, expected, method",
    [
        ("Reasoning... The answer is (C)", 10, "C", "answer_is"),
        ("The answer is C.", 10, "C", "answer_is"),
        ("the correct answer is: **(J)**", 10, "J", "answer_is"),
        ("The answer is option B", 10, "B", "answer_is"),
        ("At first the answer is (A)... wait. The answer is (D)", 10, "D", "answer_is"),
        ("Answer: E", 10, "E", "answer_colon"),
        ("**Answer:** (F)", 10, "F", "answer_colon"),
        (r"\boxed{G}", 10, "G", "boxed"),
        (r"\boxed{\text{(H)}}", 10, "H", "boxed"),
        ("C", 10, "C", "lone"),
        ("(B)", 10, "B", "lone"),
        ("B.", 10, "B", "lone"),
        ("Long reasoning here.\n\nA. Paris", 10, "A", "last_line"),
        ("Long reasoning.\n**D**", 10, "D", "last_line"),
        ("I think A is plausible but I am not sure", 10, None, "none"),  # no stray-letter guess
        ("The answer is (J)", 4, None, "invalid_letter"),  # letter beyond the options
        ("The answer is a function of x", 10, None, "none"),  # lowercase 'a' is a word
        ("", 10, None, "none"),
    ],
)
def test_extract_choice(text, n, expected, method):
    assert extract_choice(text, n) == (expected, method)
