"""Identifier checksums and typed fields — Aadhaar, Aadhaar VID, cards, IBAN.

One implementation of each check, shared by the guardrails
(:class:`~ractogateway.guardrails.PIIRedactor`), the ingestion PII scanner
and the mail kit, and usable directly in your own Pydantic models::

    from pydantic import BaseModel
    from ractogateway.identifiers import AadhaarNumber

    class KycRecord(BaseModel):
        name: str
        aadhaar: AadhaarNumber          # "2345 6789 0124" -> validated, normalised

    rec = KycRecord(name="A", aadhaar="2345-6789-0124")
    rec.aadhaar                         # Aadhaar('XXXX XXXX 0124')  (masked repr)
    rec.aadhaar.digits                  # "234567890124"
    rec.model_dump()                    # {"name": "A", "aadhaar": "XXXX XXXX 0124"}
    rec.model_dump(context={"reveal_pii": True})  # full number, only when asked

Aadhaar rules applied: 12 digits, the first digit is 2-9 (UIDAI never
issues numbers starting 0 or 1), the last digit is the Verhoeff check digit,
and spaces or hyphens may group the digits 4-4-4.  A Virtual ID (VID) is 16
digits with a Verhoeff check digit.  Passing these checks says the number is
*well formed*, not that UIDAI issued it.

Pydantic echoes the rejected input in ``ValidationError`` messages; set
``model_config = ConfigDict(hide_input_in_errors=True)`` on models that hold
Aadhaar numbers so a mistyped number does not end up in logs.
"""

from __future__ import annotations

import re
from typing import Annotated, Any

from pydantic import GetCoreSchemaHandler, GetJsonSchemaHandler, SerializationInfo
from pydantic_core import PydanticCustomError, core_schema
from typing_extensions import Self

_VERHOEFF_D = (
    (0, 1, 2, 3, 4, 5, 6, 7, 8, 9),
    (1, 2, 3, 4, 0, 6, 7, 8, 9, 5),
    (2, 3, 4, 0, 1, 7, 8, 9, 5, 6),
    (3, 4, 0, 1, 2, 8, 9, 5, 6, 7),
    (4, 0, 1, 2, 3, 9, 5, 6, 7, 8),
    (5, 9, 8, 7, 6, 0, 4, 3, 2, 1),
    (6, 5, 9, 8, 7, 1, 0, 4, 3, 2),
    (7, 6, 5, 9, 8, 2, 1, 0, 4, 3),
    (8, 7, 6, 5, 9, 3, 2, 1, 0, 4),
    (9, 8, 7, 6, 5, 4, 3, 2, 1, 0),
)
_VERHOEFF_P = (
    (0, 1, 2, 3, 4, 5, 6, 7, 8, 9),
    (1, 5, 7, 6, 2, 8, 3, 0, 9, 4),
    (5, 8, 0, 3, 7, 9, 6, 1, 4, 2),
    (8, 9, 1, 6, 0, 4, 3, 5, 2, 7),
    (9, 4, 5, 3, 1, 2, 6, 8, 7, 0),
    (4, 2, 8, 6, 5, 7, 3, 9, 0, 1),
    (2, 7, 9, 3, 8, 0, 6, 4, 1, 5),
    (7, 0, 4, 6, 9, 1, 3, 2, 5, 8),
)
_VERHOEFF_INV = (0, 4, 3, 2, 1, 5, 6, 7, 8, 9)

_AADHAAR_LEN = 12
_VID_LEN = 16
_CARD_MIN, _CARD_MAX = 13, 19
_IBAN_MIN, _IBAN_MAX = 15, 34
_AADHAAR_SHAPE = re.compile(r"^[2-9]\d{3}([ -]?)\d{4}\1\d{4}$")
_VID_SHAPE = re.compile(r"^\d{4}([ -]?)\d{4}\1\d{4}\1\d{4}$")


def digits_only(value: str) -> str:
    """*value* with everything except ASCII digits removed."""
    return "".join(c for c in value if "0" <= c <= "9")


def verhoeff_valid(number: str) -> bool:
    """``True`` when the digits of *number* end in a correct Verhoeff check digit."""
    digits = digits_only(number)
    if not digits:
        return False
    check = 0
    for i, ch in enumerate(reversed(digits)):
        check = _VERHOEFF_D[check][_VERHOEFF_P[i % 8][int(ch)]]
    return check == 0


def verhoeff_check_digit(number: str) -> str:
    """The Verhoeff check digit to append to the digits of *number*."""
    check = 0
    for i, ch in enumerate(reversed(digits_only(number))):
        check = _VERHOEFF_D[check][_VERHOEFF_P[(i + 1) % 8][int(ch)]]
    return str(_VERHOEFF_INV[check])


def luhn_valid(number: str) -> bool:
    """Luhn (mod 10) check used by payment cards; 13-19 digits."""
    digits = [int(c) for c in digits_only(number)]
    if not _CARD_MIN <= len(digits) <= _CARD_MAX:
        return False
    total = 0
    for i, digit in enumerate(reversed(digits)):
        value = digit * 2 if i % 2 == 1 else digit
        total += value - 9 if value > 9 else value  # noqa: PLR2004
    return total % 10 == 0


def iban_valid(iban: str) -> bool:
    """ISO 13616 mod-97 check."""
    s = iban.replace(" ", "").upper()
    if not _IBAN_MIN <= len(s) <= _IBAN_MAX or not s.isalnum() or not s.isascii():
        return False
    rearranged = s[4:] + s[:4]
    try:
        number = int("".join(str(int(ch, 36)) for ch in rearranged))
    except ValueError:
        return False
    return number % 97 == 1


def is_valid_aadhaar(value: str) -> bool:
    """``True`` for a well-formed Aadhaar number (shape, first digit, Verhoeff)."""
    value = value.strip()
    return bool(_AADHAAR_SHAPE.match(value)) and verhoeff_valid(value)


def is_valid_aadhaar_vid(value: str) -> bool:
    """``True`` for a well-formed 16-digit Aadhaar Virtual ID."""
    value = value.strip()
    return bool(_VID_SHAPE.match(value)) and verhoeff_valid(value)


def mask_aadhaar(value: str) -> str:
    """UIDAI-style masked form: ``XXXX XXXX 1234`` (only the last 4 digits kept)."""
    digits = digits_only(value)
    return f"XXXX XXXX {digits[-4:]}" if len(digits) >= 4 else "XXXX XXXX XXXX"  # noqa: PLR2004


class Aadhaar(str):
    """A validated Aadhaar number, stored as its 12 digits.

    ``str(a)`` / comparisons use the digits; ``repr(a)`` and Pydantic
    serialisation show the masked form unless ``context={"reveal_pii": True}``
    is passed to ``model_dump``, so the number does not leak into logs.
    """

    __slots__ = ()

    def __new__(cls, value: str) -> Self:
        if not isinstance(value, str) or not is_valid_aadhaar(value):
            raise ValueError("not a valid Aadhaar number")
        return super().__new__(cls, digits_only(value))

    @property
    def digits(self) -> str:
        """The 12 digits, no separators."""
        return str.__str__(self)

    @property
    def masked(self) -> str:
        """``XXXX XXXX 1234``."""
        return mask_aadhaar(self.digits)

    @property
    def formatted(self) -> str:
        """``2345 6789 0124``."""
        d = self.digits
        return f"{d[:4]} {d[4:8]} {d[8:]}"

    def __repr__(self) -> str:
        return f"Aadhaar({self.masked!r})"

    @classmethod
    def __get_pydantic_core_schema__(
        cls, source: Any, handler: GetCoreSchemaHandler
    ) -> core_schema.CoreSchema:
        def validate(value: Any) -> Aadhaar:
            if isinstance(value, Aadhaar):
                return value
            if isinstance(value, int) and not isinstance(value, bool):
                value = str(value)
            if not isinstance(value, str) or not is_valid_aadhaar(value):
                raise PydanticCustomError(
                    "aadhaar",
                    "not a valid Aadhaar number (12 digits, first digit 2-9, Verhoeff check)",
                )
            return cls(value)

        def serialize(value: Aadhaar, info: SerializationInfo) -> str:
            context = info.context if isinstance(info.context, dict) else {}
            return value.digits if context.get("reveal_pii") else value.masked

        return core_schema.no_info_plain_validator_function(
            validate,
            serialization=core_schema.plain_serializer_function_ser_schema(
                serialize, info_arg=True
            ),
        )

    @classmethod
    def __get_pydantic_json_schema__(
        cls, schema: core_schema.CoreSchema, handler: GetJsonSchemaHandler
    ) -> dict[str, Any]:
        return {
            "type": "string",
            "pattern": r"^[2-9]\d{3}[ -]?\d{4}[ -]?\d{4}$",
            "description": "Aadhaar number (12 digits, Verhoeff check digit)",
        }


#: Pydantic field type for an Aadhaar number (see :class:`Aadhaar`).
AadhaarNumber = Annotated[Aadhaar, "aadhaar"]


__all__ = [
    "Aadhaar",
    "AadhaarNumber",
    "digits_only",
    "iban_valid",
    "is_valid_aadhaar",
    "is_valid_aadhaar_vid",
    "luhn_valid",
    "mask_aadhaar",
    "verhoeff_check_digit",
    "verhoeff_valid",
]
