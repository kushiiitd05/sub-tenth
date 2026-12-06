import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import verify  # noqa: E402


class VerifyTest(unittest.TestCase):
    def test_every_claim_matches_the_records(self) -> None:
        self.assertEqual(verify.check()["margin"], 0.0045)

    def test_scores_only_count_when_lower_than_the_winning_score(self) -> None:
        below = [r for r in verify.submissions() if float(r["private_rmspe"]) < 0.10021]
        self.assertEqual([r["ref"] for r in below], ["59122336", "59364064", "59364309", "59364818", "59374821"])

    def test_unsupported_claims_are_found_but_heading_links_are_allowed(self) -> None:
        self.assertEqual(verify.unsupported_claims("We are #1 in the world"), ["#1"])
        self.assertEqual(verify.unsupported_claims("[Four breakthroughs](#1-train-the-way-you-forecast)"), [])

    def test_the_round_9_near_miss_is_still_a_fail(self) -> None:
        gain, passed = verify.round_results()[(9, "both")]
        self.assertLess(gain, 0.0015)
        self.assertFalse(passed)


if __name__ == "__main__":
    unittest.main()
