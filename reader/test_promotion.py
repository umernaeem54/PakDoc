"""Verify that the alternate keyword view cannot win on one generic cue alone."""
import unittest
from reader.engine import corroborated


class Alternate(unittest.TestCase):
    def fixture(self,score=0.2,terms=("student",),shared=(),form="fact"):
        return dict(base_relevance=score,language_bonus=0,matching_terms=terms,
                    shared=shared,request=dict(form=form))

    def test_unique(self):
        self.assertFalse(corroborated(self.fixture(shared=["student"])))
        self.assertTrue(corroborated(self.fixture(shared=["award"])))

    def test_borderline(self):
        self.assertTrue(corroborated(self.fixture(score=1.5)))
        self.assertFalse(corroborated(self.fixture(score=1.49)))

    def test_explicit_relation(self):
        self.assertTrue(corroborated(self.fixture(form="booking",terms=["appointment"])))
