"""Graders: one per source, shared by every tier and baseline.

- gsm8k:    numeric match of the extracted number with the '####' gold (relative tol 1e-6).
- math500:  extracted final answer vs gold: normalized-string match, else math-verify
            equivalence (sympy). math-verify's own timeouts need signals/processes that do
            not work on Windows, so it runs in a daemon thread with a wall-clock limit.
- mmlu_pro: letter match.
"""

from __future__ import annotations

import logging
import re
import threading
from dataclasses import asdict, dataclass

from .extract import extract_choice, extract_math, extract_number, to_number

MATH_VERIFY_TIMEOUT_S = 5.0
MAX_MATH_ANSWER_CHARS = 300


@dataclass
class Grade:
    correct: bool
    pred: str | None
    method: str  # which extraction rule fired ("none" = no answer found)
    note: str = ""

    def to_dict(self) -> dict:
        return asdict(self)


# ---------------------------------------------------------------- GSM8K


def numbers_equal(a: float, b: float, rel: float = 1e-6) -> bool:
    return abs(a - b) <= rel * max(1.0, abs(b))


def grade_gsm8k(text: str | None, gold: str) -> Grade:
    val, method = extract_number(text)
    if val is None:
        return Grade(False, None, method)
    gold_val = to_number(gold)
    assert gold_val is not None, gold
    pred = f"{val:g}" if abs(val) < 1e15 else str(val)
    return Grade(numbers_equal(val, gold_val), pred, method)


# ---------------------------------------------------------------- MATH-500


def normalize_math(s: str) -> str:
    """Light string normalization for the fast path (math-verify does the real work)."""
    s = s.strip()
    s = re.sub(r"\\(?:text|textbf|mathrm|mbox)\{([^{}]*)\}", r"\1", s)
    s = re.sub(r"\\[dt]frac", r"\\frac", s)
    s = re.sub(r"\\left|\\right|\\!|\\,|\\;|\\:|\\ |\s+", "", s)
    s = s.replace("^\\circ", "").replace("^{\\circ}", "").replace("\\$", "").replace("$", "")
    s = s.rstrip(".")
    return s


_mv_lock = threading.Lock()


def _math_verify_equal(gold: str, pred: str) -> tuple[bool | None, str]:
    """math-verify equivalence in a daemon thread. Returns (equal or None on timeout, note)."""
    logging.getLogger("math_verify").setLevel(logging.ERROR)
    from math_verify import parse, verify

    out: dict = {}

    def run() -> None:
        try:
            g = parse("$" + gold + "$", parsing_timeout=None)
            p = parse("\\boxed{" + pred + "}", parsing_timeout=None)
            out["eq"] = bool(g and p and verify(g, p, timeout_seconds=None))
        except Exception as e:  # noqa: BLE001 - any parser failure means "not shown equal"
            out["eq"], out["err"] = False, type(e).__name__

    t = threading.Thread(target=run, daemon=True)
    t.start()
    t.join(MATH_VERIFY_TIMEOUT_S)
    if t.is_alive():
        return None, "math_verify_timeout"
    return out.get("eq", False), out.get("err", "")


def grade_math500(text: str | None, gold: str) -> Grade:
    pred, method = extract_math(text)
    if pred is None:
        return Grade(False, None, method)
    if normalize_math(pred) == normalize_math(gold):
        return Grade(True, pred, method, "string_match")
    if len(pred) > MAX_MATH_ANSWER_CHARS:
        return Grade(False, pred[:MAX_MATH_ANSWER_CHARS], method, "too_long_for_math_verify")
    with _mv_lock:  # sympy is not thread-safe; one check at a time
        eq, note = _math_verify_equal(gold, pred)
    if eq is None:
        return Grade(False, pred, method, note)
    return Grade(eq, pred, method, "math_verify" + (f":{note}" if note else ""))


# ---------------------------------------------------------------- MMLU-Pro


def grade_mmlu_pro(text: str | None, gold: str, n_options: int) -> Grade:
    letter, method = extract_choice(text, n_options)
    return Grade(letter == gold, letter, method)


# ---------------------------------------------------------------- dispatch


def grade_item(item: dict, text: str | None) -> Grade:
    src = item["source"]
    if src == "gsm8k":
        return grade_gsm8k(text, item["gold"])
    if src == "math500":
        return grade_math500(text, item["gold"])
    if src == "mmlu_pro":
        return grade_mmlu_pro(text, item["gold"], len(item["options"]))
    raise ValueError(f"unknown source {src}")
