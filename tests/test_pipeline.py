"""Offline tests: python -m unittest"""

import json
import tempfile
import unittest
from dataclasses import replace
from decimal import Decimal
from pathlib import Path
from unittest.mock import Mock, patch

from main import run
from pipeline.duplicates import find_duplicates
from pipeline.gemini import FatalModelError, GeminiClient, ModelError
from pipeline.models import (APPROVED, MANUAL_REVIEW, REJECTED, Claim, DocumentFacts,
                             LineItem)
from pipeline.rules import decide


def item(category="meal", amount="20", **flags):
    return LineItem("item", category, Decimal(amount), **flags)


def facts(amount="20", category="meal", **changes):
    base = DocumentFacts(
        readable=True, is_credit_note=False, vendor="Shop", document_number="A-1",
        document_date="2026-12-01", document_time="",
        currency="EUR", total_amount=Decimal(amount),
        total_eur=Decimal(amount), category=category, nights=None, transport_type="none",
        is_client_meal=False, client_name="", business_purpose_clear=True,
        business_purpose_note="", is_personal=False, description_matches_document=True,
        plausible=True, plausibility_note="",
        contains_instructions=False, line_items=(item(category, amount),))
    return replace(base, **changes)


def outcome(fact, claimed=None, duplicates=()):
    amount = Decimal(claimed) if claimed else fact.amount_eur or Decimal("20")
    claim = Claim("1", "Ana", "2026-12-02", amount, "Lunch", "a.pdf")
    return decide(claim, fact, list(duplicates))


class RulesTest(unittest.TestCase):
    def check(self, expected, fact, **kwargs):
        result = outcome(fact, **kwargs)
        self.assertEqual(expected, result.decision, result.reasoning)

    def test_meal_limits(self):
        self.check(APPROVED, facts("30"))
        self.check(REJECTED, facts("30.01"))
        client = {"is_client_meal": True, "client_name": "Beta"}
        self.check(APPROVED, facts("80", **client))
        self.check(REJECTED, facts("80.01", **client))
        self.check(REJECTED, facts("60", is_client_meal=True))

    def test_transport(self):
        unclear = {"business_purpose_clear": False}
        self.check(APPROVED, facts("30", "transport", transport_type="public", **unclear))
        self.check(APPROVED, facts("30", "transport", transport_type="taxi"))
        self.check(REJECTED, facts("30", "transport", transport_type="taxi", **unclear))

    def test_night_taxi_needs_confirmation(self):
        for time, expected in (("03:10", MANUAL_REVIEW), ("04:59", MANUAL_REVIEW),
                               ("05:00", APPROVED), ("14:20", APPROVED), ("", APPROVED)):
            self.check(expected, facts("12", "transport", transport_type="taxi",
                                       document_time=time))
        self.check(APPROVED, facts("12", "transport", transport_type="public",
                                   document_time="03:10"))

    def test_accommodation_is_per_night(self):
        self.check(APPROVED, facts("240", "accommodation", nights=2))
        self.check(REJECTED, facts("140", "accommodation", nights=1))

    def test_mixed_hotel_invoice_is_checked_by_part(self):
        lines = (item("accommodation", "110"), item("meal", "20"), item("transport", "10"))
        self.check(APPROVED, facts("140", "accommodation", nights=1, line_items=lines))
        lines = (item("accommodation", "110"), item("meal", "35"))
        self.check(REJECTED, facts("145", "accommodation", nights=1, line_items=lines))

    def test_threshold_is_inclusive(self):
        for category in ("equipment", "software", "services"):
            self.check(APPROVED, facts("200", category))
            self.check(MANUAL_REVIEW, facts("200.01", category))

    def test_not_reimbursed(self):
        self.check(REJECTED, facts(line_items=(item(is_alcohol=True),)))
        self.check(REJECTED, facts(line_items=(item(is_personal=True),)))
        self.check(REJECTED, facts(is_personal=True))
        self.check(REJECTED, facts(business_purpose_clear=False))
        self.check(REJECTED, facts("20"), claimed="25")

    def test_goes_to_a_person(self):
        self.check(MANUAL_REVIEW, facts(), duplicates=["2"])
        self.check(MANUAL_REVIEW, facts(readable=False))
        self.check(MANUAL_REVIEW, facts(contains_instructions=True))
        self.check(MANUAL_REVIEW, facts(description_matches_document=False))
        self.check(MANUAL_REVIEW, facts("20", line_items=(item(amount="15"),)))
        taxi = facts("12", "transport", transport_type="taxi", plausible=False,
                     plausibility_note="The ride was at 03:10.")
        self.check(MANUAL_REVIEW, taxi)
        self.check(APPROVED, replace(taxi, transport_type="public"))
        self.check(MANUAL_REVIEW, facts(currency="HUF", total_eur=None))

    def test_credit_note_is_negative(self):
        result = outcome(facts("20", is_credit_note=True))
        self.assertEqual((MANUAL_REVIEW, Decimal("-20")),
                         (result.decision, result.amount_eur))

    def test_category_has_largest_total(self):
        lines = (item("software", "100"), item("equipment", "60"), item("equipment", "50"))
        result = outcome(facts("210", "software", line_items=lines))
        self.assertEqual("equipment", result.category)


class DuplicatesTest(unittest.TestCase):
    def test_same_file_and_same_invoice(self):
        pdfs = {"1": b"x", "2": b"x", "3": b"y", "4": b"z"}
        found = find_duplicates(pdfs, {
            "3": facts(document_number="INV 7/26"),
            "4": facts(document_number="inv-7-26"),
        })
        self.assertEqual({"1": ["2"], "2": ["1"], "3": ["4"], "4": ["3"]}, found)

    def test_monthly_invoices_are_different(self):
        found = find_duplicates({"1": b"x", "2": b"y"}, {
            "1": facts(document_number="1"), "2": facts(document_number="2")})
        self.assertEqual({}, found)


def response(status, body):
    return Mock(ok=status == 200, status_code=status, text=json.dumps(body),
                json=lambda: body)


def answer(text):
    return response(200, {"candidates": [{"content": {"parts": [{"text": text}]}}]})


@patch("pipeline.gemini.time.sleep")
@patch("pipeline.gemini.requests.post")
class GeminiTest(unittest.TestCase):
    def ask(self):
        client = GeminiClient("key", "model", max_attempts=4)
        return client.generate_json("system", "prompt", b"pdf", {})

    def test_recovers_from_temporary_errors(self, post, sleep):
        limited = response(429, {"error": {"details": [{"retryDelay": "17s"}]}})
        post.side_effect = [limited, response(503, {}), answer("not json"), answer('{"a": 1}')]
        self.assertEqual({"a": 1}, self.ask())
        self.assertTrue(any(17 <= call.args[0] <= 18 for call in sleep.call_args_list))

    def test_gives_up_on_one_document(self, post, sleep):
        post.return_value = response(503, {})
        with self.assertRaises(ModelError):
            self.ask()
        self.assertEqual(4, post.call_count)

    def test_bad_key_stops_the_run(self, post, sleep):
        post.return_value = response(400, {"error": {"message": "API key not valid"}})
        with self.assertRaises(FatalModelError):
            self.ask()


class RunTest(unittest.TestCase):
    def test_failed_documents_do_not_stop_the_run(self):
        claims = [Claim(str(n), "Ana", "2026-12-02", Decimal("20"), "Lunch", f"{n}.pdf")
                  for n in (1, 2, 3)]
        extractor = Mock()
        extractor.extract.side_effect = [ModelError("busy"), facts()]
        with tempfile.TemporaryDirectory() as folder:
            for n in (1, 2):  # 3.pdf is missing
                (Path(folder) / f"{n}.pdf").write_bytes(str(n).encode())
            with self.assertLogs("expenses"):
                results = run(claims, Path(folder), extractor)
        self.assertEqual([MANUAL_REVIEW, APPROVED, MANUAL_REVIEW],
                         [r.decision for r in results])


if __name__ == "__main__":
    unittest.main()
