"""Answer keys for the 3-sample agreement check (escalation, M4).

A thinking-off tier is sampled 3 times (seeds 0, 1, 2). If the three final answers are not all
the same, the request escalates to qwen4b-think. The gateway and the offline R+E evaluation
both call `answer_key`, so they make the same decision for the same replies. The gateway does
not know a request's dataset, so the task kind comes from the prompt (`infer_kind`).
"""

from __future__ import annotations

import re

from .data import LETTERS
from .extract import extract_choice, extract_math, to_number

_OPTION_LINE = re.compile(r"^([A-J])\. ", re.M)
_PURE_NUMBER = re.compile(r"-?\d+(?:\.\d+)?|-?\\[dt]?frac\{-?\d+(?:\.\d+)?\}\{\d+(?:\.\d+)?\}")


def infer_kind(prompt: str) -> tuple[str, int]:
    """('mcq', n_options) if the prompt lists lettered options after 'Options:', else
    ('math', 0)."""
    if "\nOptions:\n" in prompt:
        tail = prompt.split("\nOptions:\n", 1)[1]
        letters = _OPTION_LINE.findall(tail)
        if letters and letters[0] == "A":
            return "mcq", len(letters)
    return "math", 0


def _norm_math(s: str) -> str:
    s = s.strip().strip("$").strip()
    s = re.sub(r"\\(?:left|right)\b", "", s)
    s = re.sub(r"\\[,;!:]|\\ |~", "", s)
    s = s.replace("\\dfrac", "\\frac").replace("\\tfrac", "\\frac").replace("\u2212", "-")
    s = re.sub(r"\\(?:text|mathrm|textbf|mbox)\{([^{}]*)\}", r"\1", s)
    s = re.sub(r"\s+", "", s).rstrip(".")
    s = re.sub(r"(?<=\d),(?=\d{3}(?!\d))", "", s)  # thousands separators
    s = re.sub(r"\^\{?\\circ\}?|°|\\%|%", "", s)  # units that don't change the value
    if _PURE_NUMBER.fullmatch(s):
        v = to_number(s)
        if v is not None:
            return f"{round(v, 9):g}"
    return s


def answer_key(text: str | None, kind: str, n_options: int = 10) -> str | None:
    """Comparable final answer: an option letter (mcq) or a normalized math answer.
    None when no answer can be extracted (counts as disagreement)."""
    if kind == "mcq":
        letter, _ = extract_choice(text, n_options or len(LETTERS))
        return letter
    ans, _ = extract_math(text)
    return _norm_math(ans) if ans else None


def agree(keys: list[str | None]) -> bool:
    """All samples gave the same, extractable answer."""
    return bool(keys) and all(k is not None for k in keys) and len(set(keys)) == 1
