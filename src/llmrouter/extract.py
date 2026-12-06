"""Answer extractors. One extractor per task kind, shared by every tier.

Each returns (answer, method) where method names the rule that fired, or (None, "none").
The prompt asks for \\boxed{...} (math) or "The answer is (X)" (multiple choice); the other
rules are fallbacks, and the per-item method is logged so fallback use can be audited.
"""

from __future__ import annotations

import re

LETTERS = "ABCDEFGHIJ"

# ---------------------------------------------------------------- \boxed{...}

_BOX_RE = re.compile(r"\\(?:boxed|fbox)\s*")


def last_boxed(text: str) -> str | None:
    """Content of the last \\boxed{...} / \\fbox{...} (balanced braces), or `\\boxed 5`."""
    starts = [m for m in _BOX_RE.finditer(text)]
    for m in reversed(starts):
        i = m.end()
        if i < len(text) and text[i] == "{":
            depth = 0
            for j in range(i, len(text)):
                if text[j] == "{":
                    depth += 1
                elif text[j] == "}":
                    depth -= 1
                    if depth == 0:
                        return text[i + 1 : j].strip()
            continue  # unbalanced: try an earlier box
        tail = re.match(r"([^\s$]+)", text[i:])
        if tail:
            return tail.group(1).strip()
    return None


# ---------------------------------------------------------------- math (GSM8K, MATH-500)

_ANSWER_PHRASE_RE = re.compile(
    r"(?i:final answer|the answer)\s*(?:is|:)\s*:?\s*(?P<ans>[^\n]+)",
)


def _clean_phrase_answer(s: str) -> str:
    s = s.strip()
    s = re.sub(r"^\*+|\*+$", "", s).strip()  # markdown bold
    # strip math delimiters around the whole answer
    for left, right in (("$$", "$$"), ("$", "$"), ("\\(", "\\)"), ("\\[", "\\]")):
        if s.startswith(left) and s.endswith(right) and len(s) > len(left) + len(right):
            s = s[len(left) : -len(right)].strip()
    s = re.sub(r"\s*[.。]\s*$", "", s)
    return s.strip()


def extract_math(text: str | None) -> tuple[str | None, str]:
    """Final answer string for a math problem (MATH-500): boxed, else 'the answer is ...'."""
    if not text:
        return None, "none"
    boxed = last_boxed(text)
    if boxed:
        return boxed, "boxed"
    matches = list(_ANSWER_PHRASE_RE.finditer(text))
    if matches:
        ans = _clean_phrase_answer(matches[-1].group("ans"))
        if ans:
            boxed = last_boxed(ans)
            return (boxed or ans), "phrase"
    return None, "none"


_NUM_RE = re.compile(r"-?\d+(?:\.\d+)?|-?\.\d+")
_FRAC_RE = re.compile(
    r"(-?)\\[dt]?frac\s*\{\s*(-?\d+(?:\.\d+)?)\s*\}\s*\{\s*(-?\d+(?:\.\d+)?)\s*\}"
)


def to_number(s: str | None) -> float | None:
    """Parse the first number in an answer string: '$1,234.50', '18 \\text{dollars}', '75\\%',
    '\\frac{3}{4}', '3/4'. Returns None if there is no number."""
    if s is None:
        return None
    s = s.replace("\u2212", "-").replace("\\!", "").replace("\\,", "").replace("{,}", "")
    s = re.sub(
        r"\\text\{([^{}]*)\}|\\mbox\{([^{}]*)\}", lambda m: m.group(1) or m.group(2) or "", s
    )
    m = _FRAC_RE.search(s)
    if m:
        num, den = float(m.group(2)), float(m.group(3))
        if den != 0:
            return (-1 if m.group(1) else 1) * num / den
    s = re.sub(r"(?<=\d),(?=\d{3}(?!\d))", "", s)  # thousands separators
    m = re.search(r"(-?\d+(?:\.\d+)?)\s*/\s*(\d+(?:\.\d+)?)", s)
    if m and float(m.group(2)) != 0:
        return float(m.group(1)) / float(m.group(2))
    m = _NUM_RE.search(s)
    return float(m.group(0)) if m else None


def extract_number(text: str | None) -> tuple[float | None, str]:
    """GSM8K: number from boxed / 'the answer is' / '####', else the last number in the text."""
    if not text:
        return None, "none"
    ans, method = extract_math(text)
    if ans is not None:
        val = to_number(ans)
        if val is not None:
            return val, method
    m = list(re.finditer(r"####\s*([^\n]+)", text))
    if m:
        val = to_number(m[-1].group(1))
        if val is not None:
            return val, "hashes"
    cleaned = re.sub(r"(?<=\d),(?=\d{3}(?!\d))", "", text.replace("\u2212", "-"))
    nums = _NUM_RE.findall(cleaned)
    if nums:
        return float(nums[-1]), "last_number"
    return None, "none"


# ---------------------------------------------------------------- multiple choice (MMLU-Pro)

_L = "([A-J])"
_CHOICE_PATTERNS = [
    # "The answer is (C)", "the correct answer is: **C**", "answer is option C"
    (
        "answer_is",
        re.compile(
            r"(?i:answer\s+is)\s*:?\s*(?i:option\s*)?[*\s]*\(?\s*" + _L + r"\s*\)?(?![A-Za-z0-9])"
        ),
    ),
    # "Answer: C", "**Answer:** (C)"
    (
        "answer_colon",
        re.compile(
            r"(?i:answer)\s*\**\s*:\s*\**\s*(?i:option\s*)?\(?\s*" + _L + r"\s*\)?(?![A-Za-z0-9])"
        ),
    ),
]
_LONE_RE = re.compile(r"^[*\s]*\(?\s*([A-J])\s*\)?[*\s]*(?:[.):][^\n]*)?$")


def _box_letter(boxed: str) -> str | None:
    s = re.sub(r"\\text(?:bf)?\{([^{}]*)\}", r"\1", boxed)
    s = s.strip().strip("()").strip().rstrip(".").strip()
    return s if len(s) == 1 and s in LETTERS else None


def extract_choice(text: str | None, n_options: int) -> tuple[str | None, str]:
    """Letter A..J for an n-option question. Rules, in order: boxed letter, 'answer is (X)'
    (last match), 'Answer: X' (last match), whole reply or its last line is a lone letter.
    There is deliberately no 'last capital letter anywhere' fallback ('A', 'I' are words)."""
    if not text:
        return None, "none"
    valid = LETTERS[:n_options]

    boxed = last_boxed(text)
    if boxed is not None:
        letter = _box_letter(boxed)
        if letter:
            return (letter, "boxed") if letter in valid else (None, "invalid_letter")

    for name, rx in _CHOICE_PATTERNS:
        found = rx.findall(text)
        if found:
            letter = found[-1]
            return (letter, name) if letter in valid else (None, "invalid_letter")

    lines = [ln for ln in text.strip().splitlines() if ln.strip()]
    for name, candidate in (("lone", text.strip()), ("last_line", lines[-1] if lines else "")):
        m = _LONE_RE.match(candidate)
        if m and (name == "last_line" or "\n" not in candidate):
            letter = m.group(1)
            return (letter, name) if letter in valid else (None, "invalid_letter")
    return None, "none"
