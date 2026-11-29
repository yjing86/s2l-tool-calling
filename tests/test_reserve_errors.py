"""Regression tests for scored missing and extra keys on reserved tool calls."""
import unittest

from scripts.summarize_reserve_errors import classify


class ReserveErrorTests(unittest.TestCase):
    def test_missing_nested_field_in_existing_object(self):
        prediction = {
            "correct": False, "reason": "argument",
            "parsed": [{"arguments": {"address": {"country": "US"}}}],
            "argument_errors": [("key", ["address", "city"])],
        }
        self.assertEqual(classify(prediction), {"missing_key"})

    def test_extra_and_missing_keys_in_different_array_elements(self):
        prediction = {
            "correct": False, "reason": "argument",
            "parsed": [{"arguments": {"orders": [{"zip": None}, {"city": "LA"}]}}],
            "argument_errors": [("key", ["orders", 0, "zip"]), ("key", ["orders", 1, "zip"])],
        }
        self.assertEqual(classify(prediction), {"extra_key", "missing_key"})

    def test_multiple_missing_paths_count_as_one_request(self):
        prediction = {
            "correct": False, "reason": "argument",
            "parsed": [{"arguments": {"shipping": {}, "billing": {}}}],
            "argument_errors": [("key", ["shipping", "city"]), ("key", ["billing", "city"])],
        }
        self.assertEqual(classify(prediction), {"missing_key"})

if __name__ == "__main__":
    unittest.main()
