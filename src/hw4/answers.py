"""Answer parsing and canonical formatting.

Nothing in this module solves a problem. It only
  * extracts the number the model wrote (CoT text) or the value its program returned,
  * converts it to an exact Fraction,
  * writes it in the competition's canonical format.

Canonical format (from the competition page + train.csv):
  * integer             -> "1220"
  * decimal             -> "17.7"  (dot, no trailing zeros)
  * fraction            -> "9/10"  (lowest terms)
Which of decimal / fraction is used for a non-integer value is a *formatting*
convention of the dataset: if the statement contains a decimal number
(e.g. "41,15 : 100") the answer is a decimal, otherwise (e.g. "207 : 10",
"дробова частина 25/2") it is a fraction. `tests/test_core.py` checks that
this rule reproduces every gold answer in train.csv.
"""
from __future__ import annotations

import re
from decimal import Decimal, InvalidOperation
from fractions import Fraction
from typing import Optional

_DECIMAL_IN_TEXT = re.compile(r"\d+,\d+|\d+\.\d+")
# number token: optional sign, digits with optional space/nbsp thousands groups,
# optional decimal part, optional "/denominator"
_NUM = r"-?\d+(?:[ \u00a0\u202f]\d{3})*(?:[.,]\d+)?(?:\s*/\s*\d+(?:[ \u00a0\u202f]\d{3})*)?"
_NUM_RE = re.compile(_NUM)
_MIXED_RE = re.compile(r"(-?\d+)\s+(\d+)\s*/\s*(\d+)")
_ANSWER_MARKERS = re.compile(
    r"(?:Відповідь|Остаточна відповідь|Answer|ВІДПОВІДЬ)\s*[:：]?\s*\**\s*", re.IGNORECASE
)


def statement_has_decimal(statement: str) -> bool:
    return bool(_DECIMAL_IN_TEXT.search(statement or ""))


def _is_terminating(fr: Fraction) -> bool:
    d = fr.denominator
    for p in (2, 5):
        while d % p == 0:
            d //= p
    return d == 1


def _decimal_str(fr: Fraction) -> str:
    # exact conversion of a terminating fraction to a decimal string
    d = Decimal(fr.numerator) / Decimal(fr.denominator)
    s = format(d.normalize(), "f")
    if "." in s:
        s = s.rstrip("0").rstrip(".")
    return "0" if s in ("-0", "") else s


def format_value(value: Optional[Fraction], statement: str = "") -> Optional[str]:
    """Write an exact value in the canonical answer format."""
    if value is None:
        return None
    if value.denominator == 1:
        return str(value.numerator)
    if statement_has_decimal(statement) and _is_terminating(value):
        return _decimal_str(value)
    return f"{value.numerator}/{value.denominator}"


def parse_number(text: str) -> Optional[Fraction]:
    """Parse one number written by a model: '1 220', '17,7', '3.50', '9/10', '5 1/2', '-3'."""
    if text is None:
        return None
    t = str(text).strip().replace("−", "-").replace("–", "-")
    t = t.replace("\\frac{", "").replace("}{", "/").replace("}", "")  # \frac{a}{b}
    m = _MIXED_RE.fullmatch(t)
    if m:
        whole, num, den = int(m.group(1)), int(m.group(2)), int(m.group(3))
        if den == 0:
            return None
        sign = -1 if whole < 0 else 1
        return Fraction(whole) + sign * Fraction(num, den)
    m = _NUM_RE.search(t)
    if not m:
        return None
    tok = re.sub(r"[ \u00a0\u202f]", "", m.group(0)).replace(",", ".")
    try:
        if "/" in tok:
            a, b = tok.split("/")
            if Fraction(b) == 0:
                return None
            return Fraction(Decimal(a)) / Fraction(Decimal(b))
        return Fraction(Decimal(tok))
    except (InvalidOperation, ValueError, ZeroDivisionError):
        return None


def extract_answer_text(response: str) -> Optional[str]:
    """Return the substring holding the final answer of a chain-of-thought response."""
    if not response:
        return None
    text = response.replace("**", "").replace("$", "")
    text = re.sub(r"\\[dt]?frac\{([^}]*)\}\{([^}]*)\}", r"\1/\2", text)
    marks = list(_ANSWER_MARKERS.finditer(text))
    if marks:
        tail = text[marks[-1].end():]
        m = _MIXED_RE.match(tail.strip()) or _NUM_RE.search(tail)
        if m:
            return m.group(0)
    boxed = re.findall(r"\\boxed\{([^}]*)\}", response)
    if boxed:
        return boxed[-1]
    nums = _NUM_RE.findall(text)
    return nums[-1] if nums else None


def parse_cot_answer(response: str) -> Optional[Fraction]:
    return parse_number(extract_answer_text(response))


def value_from_program(type_name: str, text: str) -> Optional[Fraction]:
    """Convert the value returned by an executed program (type name + str()) to a Fraction."""
    if text is None:
        return None
    try:
        if type_name in ("int", "Fraction", "Decimal", "Integer", "Rational"):
            return Fraction(str(text).strip())
        if type_name in ("float", "float64", "float32"):
            x = float(text)
            if x != x or x in (float("inf"), float("-inf")):
                return None
            # floating-point noise (26.38 - 23.3 = 3.0799999999999983) -> exact value
            digits = format(round(x, 9), ".9f").rstrip("0")
            fr = Fraction(Decimal(digits))
            if len(digits.split(".")[1]) == 9:  # does not terminate early: repeating decimal?
                approx = Fraction(x).limit_denominator(1000)
                if abs(float(approx) - x) < 1e-9:
                    fr = approx  # 0.6666666666666666 -> 2/3
            return fr
        if type_name == "bool":
            return None
    except (ValueError, InvalidOperation, ZeroDivisionError):
        return None
    return parse_number(text)  # str / unknown: parse like model text


def normalize_gold(answer: str) -> str:
    return str(answer).strip()


def is_correct(pred: Optional[str], gold: str) -> bool:
    return pred is not None and str(pred).strip() == normalize_gold(gold)
