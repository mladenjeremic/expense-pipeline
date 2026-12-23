"""Detects the same document submitted in more than one claim."""

import hashlib
import re
from collections import defaultdict

from .models import DocumentFacts


def find_duplicates(pdfs: dict[str, bytes],
                    facts: dict[str, DocumentFacts]) -> dict[str, list[str]]:
    """Map each claim id to the ids of other claims that use the same document.

    Two documents are the same if the files are identical, or if the vendor, document
    number, date and total are equal (the same invoice exported or scanned again).
    """
    groups: dict[tuple, list[str]] = defaultdict(list)
    for claim_id, pdf in pdfs.items():
        groups[("file", hashlib.sha256(pdf).hexdigest())].append(claim_id)
    for claim_id, fact in facts.items():
        key = _content_key(fact)
        if key:
            groups[key].append(claim_id)

    duplicates: dict[str, set[str]] = defaultdict(set)
    for ids in groups.values():
        for claim_id in ids:
            duplicates[claim_id].update(other for other in ids if other != claim_id)
    return {claim_id: sorted(others, key=lambda i: (len(i), i))
            for claim_id, others in duplicates.items() if others}


def _content_key(fact: DocumentFacts) -> tuple | None:
    number = _normalize(fact.document_number)
    vendor = _normalize(fact.vendor)
    # Without a document number two separate purchases could look the same.
    if not number or not vendor or fact.total_amount is None:
        return None
    return ("content", vendor, number, fact.document_date, fact.total_amount)


def _normalize(text: str) -> str:
    return re.sub(r"[\W_]+", "", text.casefold())
