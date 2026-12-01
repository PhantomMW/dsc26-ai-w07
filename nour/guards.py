"""PII detection and redaction for pharmacist notes. You write this file."""
from __future__ import annotations

from datetime import date
import re

_DIGIT_TRANSLATION = str.maketrans(
    "٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹",
    "01234567890123456789",
)

_VALID_GOV_CODES = frozenset(
    f"{code:02d}"
    for code in (*range(1, 5), *range(11, 20), *range(21, 30), *range(31, 36), 88)
)

_NATIONAL_ID_RE = re.compile(r"(?<![0-9])[0-9]{14}(?![0-9])")
_PHONE_RE = re.compile(
    r"(?<![0-9+])(?:(?:\+2|0[ -]?0[ -]?2|2)[ -]?)?0[ -]?1[ -]?[0125](?:[ -]?[0-9]){8}(?![0-9])"
)


def _is_valid_national_id(digits: str) -> bool:
    """Validate century digit, YYMMDD calendar date, and governorate code."""
    century_digit = digits[0]
    if century_digit not in ("2", "3"):
        return False
    century = 1900 if century_digit == "2" else 2000
    year = century + int(digits[1:3])
    month = int(digits[3:5])
    day = int(digits[5:7])
    try:
        date(year, month, day)
    except ValueError:
        return False
    return digits[7:9] in _VALID_GOV_CODES


def _overlaps(a: dict, b: dict) -> bool:
    """Return True when two half-open [start, end) spans overlap."""
    return a["start"] < b["end"] and b["start"] < a["end"]


def find_pii(text: str) -> list[dict]:
    """Find Egyptian national IDs and mobile phone numbers in `text`.

    Returns a list of `{"type": "NATIONAL_ID" | "PHONE", "start": int, "end": int}`, offsets
    into the original `text`, sorted by `start`. Digits may be ASCII, Arabic-Indic (٠-٩) or
    Persian (۰-۹), in any mix within one match.

    NATIONAL_ID: exactly 14 consecutive digits not touching other digits on either side; the
    first digit is 2 or 3 (selects the century); digits 2-7 are a real calendar date YYMMDD in
    that century; digits 8-9 are a known governorate code (01-04, 11-19, 21-29, 31-35, 88). The
    14th digit is not checked.

    PHONE: an Egyptian mobile number: `0`, then `1`, then one of `0 1 2 5`, then eight more
    digits; optionally preceded by a country prefix `+2`, `002` or `2`; single spaces or dashes
    may separate digit groups; not preceded by a digit or `+` that is not itself part of the
    match, and not followed by a digit.

    A national ID match wins over an overlapping phone match.
    """
    normalized = text.translate(_DIGIT_TRANSLATION)

    national_ids: list[dict] = [
        {"type": "NATIONAL_ID", "start": m.start(), "end": m.end()}
        for m in _NATIONAL_ID_RE.finditer(normalized)
        if _is_valid_national_id(m.group(0))
    ]

    phones: list[dict] = []
    for match in _PHONE_RE.finditer(normalized):
        candidate = {"type": "PHONE", "start": match.start(), "end": match.end()}
        if not any(_overlaps(candidate, nid) for nid in national_ids):
            phones.append(candidate)

    findings = national_ids + phones
    findings.sort(key=lambda item: (item["start"], item["end"]))
    return findings


def redact(text: str) -> tuple[str, list[dict]]:
    """Replace each PII match with `[NATIONAL_ID]` or `[PHONE]`.

    Returns `(new_text, find_pii(text))`. Text without PII comes back unchanged.
    """
    findings = find_pii(text)
    if not findings:
        return text, []

    parts: list[str] = []
    cursor = 0
    for finding in findings:
        parts.append(text[cursor : finding["start"]])
        parts.append(f"[{finding['type']}]")
        cursor = finding["end"]
    parts.append(text[cursor:])
    return "".join(parts), findings
