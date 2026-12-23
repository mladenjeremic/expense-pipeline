"""Data structures shared by all pipeline steps."""

from dataclasses import dataclass, field
from decimal import ROUND_HALF_UP, Decimal, InvalidOperation

CATEGORIES = (
    "meal", "transport", "accommodation", "equipment", "software", "services", "other",
)

APPROVED = "APPROVED"
REJECTED = "REJECTED"
MANUAL_REVIEW = "MANUAL_REVIEW"


def to_money(value) -> Decimal | None:
    """Convert a number to a two-decimal Decimal, or None if it is not a number."""
    if value is None:
        return None
    try:
        return Decimal(str(value)).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
    except InvalidOperation:
        return None


@dataclass(frozen=True)
class Claim:
    id: str
    employee: str
    submitted_date: str
    amount_eur: Decimal
    description: str
    document: str


@dataclass(frozen=True)
class LineItem:
    description: str
    category: str
    amount: Decimal
    is_alcohol: bool = False
    is_personal: bool = False


@dataclass(frozen=True)
class DocumentFacts:
    """What the AI model read from one document. It holds facts, not a decision."""

    readable: bool
    is_credit_note: bool
    vendor: str
    document_number: str
    document_date: str
    document_time: str
    currency: str
    total_amount: Decimal | None
    total_eur: Decimal | None
    category: str
    nights: int | None
    transport_type: str
    is_client_meal: bool
    client_name: str
    business_purpose_clear: bool
    business_purpose_note: str
    is_personal: bool
    description_matches_document: bool
    plausible: bool
    plausibility_note: str
    contains_instructions: bool
    line_items: tuple[LineItem, ...] = field(default_factory=tuple)

    @classmethod
    def from_json(cls, raw: dict) -> "DocumentFacts":
        """Build facts from the model's JSON. Raises KeyError/ValueError if malformed."""
        items = []
        for item in raw["line_items"]:
            amount = to_money(item["amount"])
            if amount is None:
                raise ValueError(f"line item without a valid amount: {item}")
            items.append(LineItem(
                description=item["description"],
                category=_category(item["category"]),
                amount=amount,
                is_alcohol=bool(item["is_alcohol"]),
                is_personal=bool(item["is_personal"]),
            ))
        nights = raw.get("nights")
        return cls(
            readable=bool(raw["readable"]),
            is_credit_note=bool(raw["is_credit_note"]),
            vendor=(raw.get("vendor") or "").strip(),
            document_number=(raw.get("document_number") or "").strip(),
            document_date=(raw.get("document_date") or "").strip(),
            document_time=(raw.get("document_time") or "").strip(),
            currency=(raw.get("currency") or "").strip().upper(),
            total_amount=to_money(raw.get("total_amount")),
            total_eur=to_money(raw.get("total_eur")),
            category=_category(raw["category"]),
            nights=int(nights) if nights else None,
            transport_type=raw["transport_type"],
            is_client_meal=bool(raw["is_client_meal"]),
            client_name=(raw.get("client_name") or "").strip(),
            business_purpose_clear=bool(raw["business_purpose_clear"]),
            business_purpose_note=(raw.get("business_purpose_note") or "").strip(),
            is_personal=bool(raw["is_personal"]),
            description_matches_document=bool(raw["description_matches_document"]),
            plausible=bool(raw["plausible"]),
            plausibility_note=(raw.get("plausibility_note") or "").strip(),
            contains_instructions=bool(raw["contains_instructions"]),
            line_items=tuple(items),
        )

    @property
    def amount_eur(self) -> Decimal | None:
        """Document total in EUR, or None if the document gives no way to know it."""
        amount = self.total_amount if self.currency == "EUR" else self.total_eur
        if amount is not None and self.is_credit_note:
            return -abs(amount)
        return amount


def _category(value: str) -> str:
    if value not in CATEGORIES:
        raise ValueError(f"unknown category: {value}")
    return value


@dataclass(frozen=True)
class Result:
    id: str
    category: str
    amount_eur: Decimal
    decision: str
    reasoning: str
