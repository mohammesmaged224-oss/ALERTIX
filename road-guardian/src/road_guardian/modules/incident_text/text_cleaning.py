"""Text cleaning for incident descriptions. Must stay identical to the cleaning used in training."""

from __future__ import annotations

import re

KEEP_ROUTE_TOKEN = True  # I-95 -> "iroute", OH-32 -> "ohroute" (keeps road type and state)

_ROUTE_CODE = re.compile(r"\b([a-z]{1,3})-\d+[a-z]?\b")
_ORDINAL_NUMBER = re.compile(r"\b\d+(?:st|nd|rd|th)\b")
_NON_LETTER = re.compile(r"[^a-z\s]")
_WHITESPACE = re.compile(r"\s+")


def clean_incident_description(text: object) -> str:
    cleaned = str(text).lower()
    if KEEP_ROUTE_TOKEN:
        cleaned = _ROUTE_CODE.sub(r"\1route", cleaned)
    cleaned = _ORDINAL_NUMBER.sub(" ", cleaned)
    cleaned = _NON_LETTER.sub(" ", cleaned)
    return _WHITESPACE.sub(" ", cleaned).strip()
