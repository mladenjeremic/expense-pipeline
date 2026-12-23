"""Compares results.csv with tests/expected.csv: python check_results.py"""

import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
FIELDS = ("category", "amount_eur", "decision")


def load(path: Path) -> dict[str, dict]:
    with path.open(encoding="utf-8", newline="") as file:
        return {row["id"]: row for row in csv.DictReader(file)}


def main() -> int:
    if not (ROOT / "results.csv").exists():
        print("results.csv does not exist yet. Run main.py first.")
        return 1
    expected = load(ROOT / "tests/expected.csv")
    actual = load(ROOT / "results.csv")
    differing = 0
    for claim_id, wanted in expected.items():
        got = actual.get(claim_id, {})
        differences = [f"{field}: expected {wanted[field]}, got {got.get(field)}"
                       for field in FIELDS if wanted[field] != got.get(field)]
        if differences:
            differing += 1
            print(f"claim {claim_id}: {'; '.join(differences)}")
    print(f"{len(expected) - differing}/{len(expected)} claims match")
    return 1 if differing else 0


if __name__ == "__main__":
    sys.exit(main())
