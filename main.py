"""Command-line entry point: python main.py"""

import argparse
import csv
import logging
import os
import sys
from collections import Counter
from pathlib import Path

from pipeline.duplicates import find_duplicates
from pipeline.extraction import Extractor
from pipeline.gemini import FatalModelError, GeminiClient, ModelError
from pipeline.models import MANUAL_REVIEW, Claim, DocumentFacts, Result, to_money
from pipeline.rules import decide

ROOT = Path(__file__).resolve().parent
DEFAULT_MODEL = "gemini-flash-lite-latest"

log = logging.getLogger("expenses")


def load_env(path: Path) -> None:
    """Read KEY=value lines from .env; real environment variables take priority."""
    if not path.exists():
        return
    for line in path.read_text("utf-8-sig").splitlines():
        key, separator, value = line.strip().partition("=")
        if separator and not key.startswith("#"):
            os.environ.setdefault(key.strip(), value.strip().strip("\"'"))


def load_claims(path: Path) -> list[Claim]:
    claims = []
    with path.open(encoding="utf-8-sig", newline="") as file:
        for row in csv.DictReader(file):
            amount = to_money(row["amount_eur"])
            if amount is None:
                raise ValueError(f"claim {row['id']} has an invalid amount")
            claims.append(Claim(
                id=row["id"],
                employee=row["employee"],
                submitted_date=row["submitted_date"],
                amount_eur=amount,
                description=row["description"].strip(),
                document=row["document"].strip(),
            ))
    return claims


def save_results(path: Path, results: list[Result]) -> None:
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["id", "category", "amount_eur", "decision", "reasoning"])
        for r in results:
            writer.writerow([r.id, r.category, f"{r.amount_eur:.2f}", r.decision, r.reasoning])


def run(claims: list[Claim], documents: Path, extractor: Extractor) -> list[Result]:
    pdfs: dict[str, bytes] = {}
    facts: dict[str, DocumentFacts] = {}
    problems: dict[str, str] = {}

    for position, claim in enumerate(claims, start=1):
        log.info("[%d/%d] claim %s: %s", position, len(claims), claim.id, claim.document)
        try:
            pdfs[claim.id] = (documents / claim.document).read_bytes()
            facts[claim.id] = extractor.extract(claim, pdfs[claim.id])
        except OSError:
            problems[claim.id] = f"The document {claim.document} could not be opened"
        except ModelError as exc:
            log.error("  %s", exc)
            problems[claim.id] = "The AI model could not process the document"

    # Duplicates can only be found once every document has been read.
    duplicates = find_duplicates(pdfs, facts)
    results = []
    for claim in claims:
        if claim.id in facts:
            results.append(decide(claim, facts[claim.id], duplicates.get(claim.id, [])))
        else:
            results.append(Result(
                claim.id, "other", claim.amount_eur, MANUAL_REVIEW,
                f"{problems[claim.id]}. Check the category, the amount and all policy "
                "rules by hand."))
    return results


def main() -> int:
    parser = argparse.ArgumentParser(description="AI pipeline for expense claims")
    parser.add_argument("--claims", type=Path, default=ROOT / "data/claims.csv")
    parser.add_argument("--documents", type=Path, default=ROOT / "data/documents")
    parser.add_argument("--policy", type=Path, default=ROOT / "data/policy.md")
    parser.add_argument("--output", type=Path, default=ROOT / "results.csv")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(message)s")
    load_env(ROOT / ".env")
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        log.error("GEMINI_API_KEY is not set. Copy .env.example to .env and add your key.")
        return 1
    if not args.documents.is_dir() or not any(args.documents.glob("*.pdf")):
        log.error("No PDF files in %s", args.documents)
        return 1

    model = os.environ.get("GEMINI_MODEL", DEFAULT_MODEL)
    client = GeminiClient(api_key, model, int(os.environ.get("GEMINI_RPM", "12")))
    extractor = Extractor(client, model, args.policy.read_text("utf-8"), ROOT / ".cache")

    try:
        results = run(load_claims(args.claims), args.documents, extractor)
    except FatalModelError as exc:
        log.error("%s", exc)
        return 1

    save_results(args.output, results)
    summary = ", ".join(f"{name}: {count}" for name, count in
                        sorted(Counter(r.decision for r in results).items()))
    log.info("Saved %d results to %s (%s)", len(results), args.output, summary)
    return 0


if __name__ == "__main__":
    sys.exit(main())
