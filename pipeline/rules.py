"""Applies the expense policy to extracted facts. Plain code, no AI.

Order of checks:
1. Cases that the policy always sends to a person (duplicate, credit note), and
   documents whose facts cannot be trusted.
2. Policy violations: REJECTED, listing every violation found.
3. Remaining cases for a person (over the 200 EUR threshold, suspicious content).
4. Otherwise APPROVED.
"""

import re
from collections import defaultdict
from decimal import Decimal

from .models import APPROVED, MANUAL_REVIEW, REJECTED, Claim, DocumentFacts, Result

MEAL_LIMIT = Decimal("30")
CLIENT_MEAL_LIMIT = Decimal("80")
NIGHT_LIMIT = Decimal("120")
REVIEW_THRESHOLD = Decimal("200")
THRESHOLD_CATEGORIES = {"equipment", "software", "services"}
NIGHT_TAXI_HOURS = range(0, 5)  # 00:00-04:59
ROUNDING_TOLERANCE = Decimal("0.01")


def decide(claim: Claim, facts: DocumentFacts, duplicate_ids: list[str]) -> Result:
    category = main_category(facts)
    amount = facts.amount_eur

    def result(decision: str, reasoning: str) -> Result:
        reported = claim.amount_eur if amount is None else amount
        return Result(claim.id, category, reported, decision, reasoning)

    if duplicate_ids:
        others = ", ".join(duplicate_ids)
        return result(MANUAL_REVIEW, (
            f"The same document{_number(facts)} is also attached to claim {others}. "
            "Check which claim is valid and that the expense is paid only once."))

    if facts.is_credit_note or claim.amount_eur < 0 or (amount is not None and amount < 0):
        return result(MANUAL_REVIEW, (
            f"This is a credit note or refund from {_vendor(facts)}. Check which original "
            "expense it belongs to and whether that expense was already reimbursed."))

    if not facts.readable or facts.total_amount is None:
        return result(MANUAL_REVIEW, (
            "The document could not be read reliably. Check the total, the items and the "
            f"claimed amount of {claim.amount_eur} EUR by hand."))

    if amount is None:
        return result(MANUAL_REVIEW, (
            f"The document total is {facts.total_amount} {facts.currency or '(no currency)'} "
            "and it states no EUR amount or exchange rate. Check that the claimed "
            f"{claim.amount_eur} EUR is the correct conversion."))

    if facts.line_items and sum(i.amount for i in facts.line_items) != facts.total_amount:
        return result(MANUAL_REVIEW, (
            "The items read from the document do not add up to its total of "
            f"{facts.total_amount} {facts.currency}. Check the items and the total by hand."))

    violations = find_violations(claim, facts, category, amount)
    if violations:
        return result(REJECTED, " ".join(violations))

    if facts.contains_instructions:
        return result(MANUAL_REVIEW, (
            "The document contains text that tries to influence automatic processing; it "
            "was ignored. Check that the document is authentic."))

    if not facts.description_matches_document:
        return result(MANUAL_REVIEW, (
            f"The claim says \"{claim.description}\", but the document from "
            f"{_vendor(facts)} shows something else. Check that the right document is "
            "attached."))

    if (category == "transport" and facts.transport_type == "taxi"
            and _hour(facts.document_time) in NIGHT_TAXI_HOURS):
        return result(MANUAL_REVIEW, (
            f"The taxi ride was at {facts.document_time} at night, which is unusual for "
            f"the stated purpose \"{claim.description}\". Ask the employee to confirm that "
            "the ride was for business."))

    is_public_transport = category == "transport" and facts.transport_type == "public"
    if not facts.plausible and not is_public_transport:
        return result(MANUAL_REVIEW, (
            f"The circumstances do not fit the stated purpose \"{claim.description}\": "
            f"{facts.plausibility_note.rstrip('.')}. Ask the employee to confirm the "
            "business purpose."))

    if category in THRESHOLD_CATEGORIES and amount > REVIEW_THRESHOLD:
        return result(MANUAL_REVIEW, (
            f"The {category} expense of {amount} EUR is over the {REVIEW_THRESHOLD} EUR "
            "limit for automatic approval. Check that the purchase was needed and "
            "agreed in advance."))

    return result(APPROVED, _approval_reason(facts, category, amount))


def main_category(facts: DocumentFacts) -> str:
    """The category with the largest total amount across the line items."""
    totals = category_totals(facts)
    if not totals:
        return facts.category
    largest = max(totals.values())
    winners = [category for category, total in totals.items() if total == largest]
    return facts.category if facts.category in winners else winners[0]


def category_totals(facts: DocumentFacts) -> dict[str, Decimal]:
    totals: dict[str, Decimal] = defaultdict(Decimal)
    for item in facts.line_items:
        totals[item.category] += abs(item.amount) if facts.is_credit_note else item.amount
    return dict(totals)


def find_violations(claim: Claim, facts: DocumentFacts, category: str,
                    amount: Decimal) -> list[str]:
    violations = []

    if abs(claim.amount_eur - amount) > ROUNDING_TOLERANCE:
        violations.append(f"The claimed amount of {claim.amount_eur} EUR does not match "
                          f"the document total of {amount} EUR.")

    alcohol = [item.description for item in facts.line_items if item.is_alcohol]
    if alcohol:
        violations.append(f"The document includes alcohol ({', '.join(alcohol)}), which "
                          "is not reimbursed.")

    personal = [item.description for item in facts.line_items if item.is_personal]
    if personal:
        violations.append(f"The document includes personal items ({', '.join(personal)}), "
                          "which are not reimbursed.")
    elif facts.is_personal:
        violations.append("This is a personal expense, which is not reimbursed.")

    is_public_transport = category == "transport" and facts.transport_type == "public"
    # Policy: public transport is always approved, so it needs no stated purpose.
    if not facts.business_purpose_clear and not is_public_transport:
        violations.append(f"The claim has no clear business purpose (description: "
                          f"\"{claim.description}\").")

    # Limits apply to the matching part of a mixed document, so that dinner on a hotel
    # invoice counts as a meal and not as part of the room price.
    meal = spent_on(facts, "meal", category, amount)
    if meal:
        violations.extend(_meal_violations(facts, meal))
    accommodation = spent_on(facts, "accommodation", category, amount)
    if accommodation:
        violations.extend(_accommodation_violations(facts, accommodation))
    return violations


def spent_on(facts: DocumentFacts, wanted: str, category: str, amount: Decimal) -> Decimal:
    """The EUR amount that the document charges for one category."""
    totals = category_totals(facts)
    if not totals:
        return amount if category == wanted else Decimal(0)
    share = totals.get(wanted, Decimal(0))
    if facts.currency != "EUR" and facts.total_amount:
        share = share * amount / facts.total_amount
    return share.quantize(Decimal("0.01"))


def _meal_violations(facts: DocumentFacts, amount: Decimal) -> list[str]:
    if facts.is_client_meal and facts.client_name:
        if amount > CLIENT_MEAL_LIMIT:
            return [f"The client meal costs {amount} EUR, over the {CLIENT_MEAL_LIMIT} "
                    "EUR limit."]
    elif amount > MEAL_LIMIT:
        note = (" The higher client limit does not apply because the client's name is "
                "not stated." if facts.is_client_meal else "")
        return [f"The meal costs {amount} EUR, over the {MEAL_LIMIT} EUR limit.{note}"]
    return []


def _accommodation_violations(facts: DocumentFacts, amount: Decimal) -> list[str]:
    nights = facts.nights or 1
    per_night = (amount / nights).quantize(Decimal("0.01"))
    if per_night > NIGHT_LIMIT:
        return [f"Accommodation costs {per_night} EUR per night for {nights} night(s), "
                f"over the {NIGHT_LIMIT} EUR limit."]
    return []


def _approval_reason(facts: DocumentFacts, category: str, amount: Decimal) -> str:
    start = f"The document from {_vendor(facts)} matches the claimed {amount} EUR"
    if category == "meal":
        if facts.is_client_meal and facts.client_name:
            return (f"{start}. Meal with client {facts.client_name}, within the "
                    f"{CLIENT_MEAL_LIMIT} EUR limit.")
        return f"{start}. The meal is within the {MEAL_LIMIT} EUR limit."
    if category == "transport":
        if facts.transport_type == "public":
            return f"{start}. Public transport is always approved."
        if facts.transport_type == "taxi":
            return f"{start}. The taxi ride was for business."
        return f"{start}. The trip has a clear business purpose."
    if category == "accommodation":
        nights = facts.nights or 1
        room = spent_on(facts, "accommodation", category, amount)
        per_night = (room / nights).quantize(Decimal("0.01"))
        return (f"{start}. The room costs {per_night} EUR per night for {nights} night(s), "
                f"within the {NIGHT_LIMIT} EUR limit.")
    if category in THRESHOLD_CATEGORIES:
        return (f"{start}. The {category} expense is within the {REVIEW_THRESHOLD} EUR "
                "limit and has a clear business purpose.")
    return f"{start}. The expense has a clear business purpose and breaks no policy rule."


def _hour(time: str) -> int | None:
    match = re.match(r"(\d{1,2}):\d{2}", time)
    return int(match.group(1)) if match else None


def _vendor(facts: DocumentFacts) -> str:
    return facts.vendor or "an unnamed vendor"


def _number(facts: DocumentFacts) -> str:
    return f" ({facts.document_number})" if facts.document_number else ""
