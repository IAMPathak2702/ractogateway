"""Regex + checksum PII / credential detectors.  Matches are always *masked*:
the full value never appears in an issue, a report or a log line."""

from __future__ import annotations

import re
from dataclasses import dataclass

from ractogateway.identifiers import iban_valid, is_valid_aadhaar, verhoeff_valid
from ractogateway.identifiers import luhn_valid as _luhn_valid

# Re-exported for callers of the former local implementations.
__all__ = ["PiiMatch", "iban_valid", "luhn_valid", "mask", "scan_pii", "verhoeff_valid"]


def luhn_valid(digits: str) -> bool:
    """Luhn check (13-19 digits); shared implementation in :mod:`ractogateway.identifiers`."""
    return _luhn_valid(digits)


def mask(value: str) -> str:
    """Keep at most 2 leading and 2 trailing characters: ``sk-abc...xyz`` -> ``sk****yz``."""
    v = value.strip()
    if len(v) <= 6:
        return "*" * len(v)
    return f"{v[:2]}{'*' * min(12, len(v) - 4)}{v[-2:]}"


@dataclass(frozen=True)
class PiiMatch:
    kind: str
    start: int
    end: int
    masked: str
    category: str  # "credential" | "financial" | "national_id" | "contact" | "network"


def _digits(s: str) -> str:
    return re.sub(r"\D", "", s)


_DETECTORS: tuple[tuple[str, str, re.Pattern[str]], ...] = (
    ("private_key", "credential", re.compile(r"-----BEGIN (?:[A-Z]+ )?PRIVATE KEY-----")),
    (
        "openai_api_key",
        "credential",
        re.compile(r"\bsk-(?:proj-|ant-|svcacct-)?[A-Za-z0-9_-]{20,}"),
    ),
    ("aws_access_key_id", "credential", re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b")),
    ("github_pat", "credential", re.compile(r"\bgh[pousr]_[A-Za-z0-9]{36,}\b")),
    ("google_api_key", "credential", re.compile(r"\bAIza[0-9A-Za-z_-]{35}\b")),
    ("slack_credential", "credential", re.compile(r"\bxox[abposr]-[A-Za-z0-9-]{10,}\b")),
    ("stripe_live_key", "credential", re.compile(r"\b[rs]k_live_[0-9A-Za-z]{24,}\b")),
    (
        "jwt",
        "credential",
        re.compile(r"\beyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}"),
    ),
    ("email", "contact", re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")),
    ("credit_card", "financial", re.compile(r"\b\d(?:[ -]?\d){12,18}\b")),
    (
        "iban",
        "financial",
        re.compile(r"\b[A-Z]{2}\d{2}(?: ?[A-Z0-9]{4}){2,7}(?: ?[A-Z0-9]{1,4})?\b"),
    ),
    ("us_ssn", "national_id", re.compile(r"\b(?!000|666|9\d\d)\d{3}-(?!00)\d{2}-(?!0000)\d{4}\b")),
    ("aadhaar", "national_id", re.compile(r"\b[2-9]\d{3}[ -]?\d{4}[ -]?\d{4}\b")),
    ("india_pan", "national_id", re.compile(r"\b[A-Z]{3}[ABCFGHLJPT][A-Z]\d{4}[A-Z]\b")),
    (
        "phone",
        "contact",
        re.compile(
            r"(?<![\w+])(?:\+\d{1,3}[\s.-]?)?(?:\(\d{1,4}\)[\s.-]?)?\d{2,5}(?:[\s.-]\d{2,5}){1,4}\b"
        ),
    ),
    (
        "ip_address",
        "network",
        re.compile(r"\b(?:(?:25[0-5]|2[0-4]\d|1?\d?\d)\.){3}(?:25[0-5]|2[0-4]\d|1?\d?\d)\b"),
    ),
)


_NANP_RE = re.compile(r"^\(?\d{3}\)?[\s.-]?\d{3}[\s.-]\d{4}$")
_IN_MOBILE_RE = re.compile(r"^[6-9]\d{4}[\s-]\d{5}$")


def _valid(kind: str, value: str) -> bool:
    if kind == "credit_card":
        d = _digits(value)
        return 13 <= len(d) <= 19 and len(set(d)) > 1 and luhn_valid(d)
    if kind == "iban":
        return iban_valid(value)
    if kind == "aadhaar":
        return is_valid_aadhaar(value)
    if kind == "phone":
        d = _digits(value)
        # needs a phone-like shape: E.164 '+' prefix, NANP 3-3-4 or Indian 5-5 mobile
        if value.startswith("+"):
            return 8 <= len(d) <= 15
        return bool(_NANP_RE.match(value) or _IN_MOBILE_RE.match(value))
    return True


def scan_pii(text: str, kinds: frozenset[str] | None = None) -> list[PiiMatch]:
    """Find PII / credentials in *text*.  Overlapping lower-priority matches are dropped
    (a credit-card number is not also reported as a phone number)."""
    found: list[PiiMatch] = []
    taken: list[tuple[int, int]] = []
    for kind, category, pattern in _DETECTORS:
        if kinds is not None and kind not in kinds:
            continue
        for m in pattern.finditer(text):
            s, e = m.span()
            if any(s < te and ts < e for ts, te in taken):
                continue
            if not _valid(kind, m.group()):
                continue
            taken.append((s, e))
            found.append(PiiMatch(kind, s, e, mask(m.group()), category))
    return sorted(found, key=lambda p: p.start)
