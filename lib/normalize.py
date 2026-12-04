"""Owner name and address normalization."""
from __future__ import annotations

import re

_PUNCT = re.compile(r"[^\w\s&#/-]")
_WS = re.compile(r"\s+")

# Order matters: longer phrases first.
NAME_SUBS = [
    (r"\bLIMITED LIABILITY (COMPANY|CO)\b", "LLC"),
    (r"\bL\s?L\s?C\b", "LLC"),
    (r"\bL\s?L\s?L\s?P\b", "LLLP"),
    (r"\bL\s?P\b", "LP"),
    (r"\bLIMITED PARTNERSHIP\b", "LP"),
    (r"\bINCORPORATED\b", "INC"),
    (r"\bCORPORATION\b", "CORP"),
    (r"\bCOMPANY\b", "CO"),
    (r"\bLIMITED\b", "LTD"),
    (r"\b(REVOCABLE|REVOC|REV)\s+(LIVING\s+)?(TRUST|TR|TRST)\b", "TRUST"),
    (r"\b(LIVING|FAMILY|IRREVOCABLE|IRREV)\s+(TRUST|TR|TRST)\b", r"\1 TRUST"),
    (r"\bTRST\b|\bTR\b", "TRUST"),
    (r"\bTRUSTEES?\b", "TRUSTEE"),
    (r"\s*&\s*", " AND "),
    (r"^THE\s+", ""),
    (r"\bET\s?AL\b", ""),
    (r"\bET\s?UX\b", ""),
]
NAME_SUBS = [(re.compile(a), b) for a, b in NAME_SUBS]

ENTITY_RE = re.compile(
    r"\b(LLC|LLLP|LP|LTD|INC|CORP|CO|PARTNERS|PARTNERSHIP|HOLDINGS|PROPERTIES|PROPERTY|"
    r"INVESTMENTS?|ENTERPRISES|REALTY|GROUP|VENTURES|CAPITAL|FUND|HOMES|RENTALS?|ASSETS|"
    r"MANAGEMENT|BORROWER|OWNER|SERIES|PLLC|PC|BANK|ASSOCIATION|ASSN)\b"
)
TRUST_RE = re.compile(r"\b(TRUST|TRUSTEE|ESTATE OF|ESTATE)\b")


def norm_name(raw: str | None) -> str:
    if not raw:
        return ""
    s = str(raw).upper().replace(".", "").replace(",", " ")
    s = _PUNCT.sub(" ", s)
    s = _WS.sub(" ", s).strip()
    for pat, rep in NAME_SUBS:
        s = pat.sub(rep, s)
    return _WS.sub(" ", s).strip()


def owner_type(norm: str) -> str:
    """entity | trust | individual. Trusts with an entity word count as entity."""
    if not norm:
        return "unknown"
    if ENTITY_RE.search(norm):
        return "entity"
    if TRUST_RE.search(norm):
        return "trust"
    return "individual"


STREET_SUBS = {
    "STREET": "ST", "AVENUE": "AVE", "AV": "AVE", "BOULEVARD": "BLVD", "DRIVE": "DR", "ROAD": "RD",
    "LANE": "LN", "COURT": "CT", "CIRCLE": "CIR", "PLACE": "PL", "PARKWAY": "PKWY", "HIGHWAY": "HWY",
    "TERRACE": "TER", "TRAIL": "TRL", "WAY": "WAY", "SQUARE": "SQ", "POINT": "PT",
    "NORTH": "N", "SOUTH": "S", "EAST": "E", "WEST": "W",
    "SUITE": "#", "STE": "#", "UNIT": "#", "APT": "#", "APARTMENT": "#", "NO": "#",
}
_POBOX = re.compile(r"\bP\s?O\s?BOX\b|\bPOST OFFICE BOX\b|\bPOB\b")


def norm_addr(raw: str | None) -> str:
    if not raw:
        return ""
    s = str(raw).upper().replace(".", "").replace(",", " ")
    s = _POBOX.sub("PO BOX", s)
    s = _PUNCT.sub(" ", s)
    toks = _WS.sub(" ", s).strip().split(" ")
    toks = [STREET_SUBS.get(t, t) for t in toks]
    s = " ".join(toks)
    s = re.sub(r"\s*#\s*", " #", s)
    return _WS.sub(" ", s).strip()


def street_core(addr_norm: str) -> str:
    """House number plus street, unit removed. Used to compare mailing vs situs."""
    return addr_norm.split(" #")[0].strip()


def zip5(z) -> str:
    if z is None:
        return ""
    s = re.sub(r"\D", "", str(z))
    return s[:5] if len(s) >= 5 else ""
