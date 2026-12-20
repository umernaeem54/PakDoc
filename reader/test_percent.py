"""Counterexamples with the same value and different meanings."""
import unittest
from reader.percent import percentage_role, mismatch


class Percentages(unittest.TestCase):
    def test_allocation(self):
        for q in ("What share of places go to rural applicants?",
                  "دیہی امیدواروں کا حصہ کتنے فیصد ہے؟","Kitna percent quota hai?"):
            with self.subTest(q=q):
                role=percentage_role(q)
                self.assertEqual(role,"allocation")
                self.assertIsNone(mismatch(role,"50% of places are allocated to rural applicants."))
                self.assertTrue(mismatch(role,"Each candidate needs 50% marks to apply."))

    def test_score(self):
        for q in ("Minimum percentage of marks?","کتنے فیصد نمبر چاہییں؟","Kitne percent marks?"):
            role=percentage_role(q)
            self.assertEqual(role,"academic score")
            self.assertTrue(mismatch(role,"50% of places are reserved for exam candidates."))
            self.assertIsNone(mismatch(role,"A minimum of 50% marks is necessary."))

    def test_weight(self):
        role=percentage_role("What percentage weight does the exam carry?")
        self.assertEqual(role,"weight")
        self.assertIsNone(mismatch(role,"Exam marks contribute 50% to the score."))
        self.assertTrue(mismatch(role,"The test requires at least 50% marks."))

    def test_other_relations(self):
        for q in ("May siblings share one document?","How much is the test fee?","Is there a quota?"):
            self.assertFalse(percentage_role(q))
            self.assertIsNone(mismatch(percentage_role(q),"A relevant rule."))

    def test_separate_statement(self):
        self.assertTrue(mismatch("allocation","Seats are reserved. You need 50% marks."))
