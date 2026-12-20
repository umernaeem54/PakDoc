"""Offline counterexamples. Synthetic paired fixtures test the relation, never train the app."""
import unittest
from unittest.mock import patch

from search import normalized
from reader.engine import PakDoc, verified_claims
from reader.request import check, understand, time_values
from reader.reader import restore


class Meaning(unittest.TestCase):
    def paired(self,questions,positive,negative):
        for q in questions:
            with self.subTest(q=q):
                self.assertIsNone(check(q,positive,positive))
                self.assertTrue(check(q,negative,negative))

    def test_alias(self):
        self.assertIn("least",normalized("minimum"))
        self.assertEqual(understand("Is there any minimum age?").bound,"min")
        self.assertEqual(understand("Is there any minimum age?").kind,"age")

    def test_minimum_age(self):
        self.paired(["Is there a minimum age to apply?","کم از کم عمر کیا ہے؟","Kam az kam umar kya hai?"],
                    "The minimum age is 18 years.","The programme is four years long.")

    def test_age_direction(self):
        self.paired(["What is the maximum age for admission?","زیادہ سے زیادہ عمر کیا ہے؟","Maximum umar kitni hai?"],
                    "The maximum age is 27 years.","Applicants must be at least 19 years old.")
        self.assertIsNotNone(check("Minimum age?","The upper age limit is 22 years.",""))

    def test_duration(self):
        self.paired(["How many years is the degree course?","ڈگری کا دورانیہ کتنے سال ہے؟",
                     "Degree kitne saal ki hai?"],"The course takes four years.","The maximum age is 19 years.")

    def test_experience(self):
        self.paired(["How many years of work experience are required?","کتنے سال کا تجربہ درکار ہے؟",
                     "Kitne saal ka experience chahiye?"],"Applicants need two years of experience.",
                     "This is a two-year degree.")

    def test_two_values(self):
        text="Applicants aged 23 and above need three years of experience."
        self.assertEqual([name for name,*_ in time_values(text)],["age","experience"])
        text="A four-year degree and two years of experience are required."
        self.assertEqual([name for name,*_ in time_values(text)],["duration","experience"])

    def test_validity(self):
        self.paired(["How long is the permit valid?","پرمٹ کی میعاد کتنی ہے؟","Permit ki validity kitni hai?"],
                    "The permit is valid for five years.","Applicants must be five years old.")

    def test_money(self):
        self.paired(["How much is the monthly allowance?","ماہانہ الاؤنس کی رقم کتنی ہے؟",
                     "Allowance kitna milta hai?","Allowance kitni raqam milti hai?",
                     "Allowance kitne rupay milta hai?"],"The allowance is Rs. 900 per month.",
                     "There are 900 seats.")

    def test_count(self):
        self.paired(["How many awards are available?"],"There are 70 awards.","The fee is Rs. 70.")

    def test_percent(self):
        self.paired(["What percentage is required?","کتنے فیصد ضروری ہیں؟","Kitne percent marks chahiye?"],
                    "The minimum score is 65 percent.","There are 65 seats.")

    def test_payment_name(self):
        self.paired(["Can I pay using PineWave?","کیا PineWave والیٹ سے فیس ادا کر سکتا ہوں؟",
                     "Fee PineWave wallet se pay ho jati hai?"],
                    "PineWave wallet payments are supported.","Payment is accepted through participating banks.")

    def test_unseen_acceptance_forms(self):
        for q in ("Is OakPay accepted for application fees?", "Can I use OakPay for payment?",
                  "Kya fee OakPay se ho jaye gi?", "کیا اوک پے سے درخواست کی فیس ادا ہو گی؟"):
            with self.subTest(q=q):
                self.assertTrue(understand(q).method)
                self.assertIsNotNone(check(q, "You may pay through the bank.", ""))

    def test_payment_generic(self):
        self.assertFalse(understand("Can I pay through a bank?").method)
        self.assertIsNone(check("Can I pay through a bank?","Pay at any bank.","Pay at any bank."))

    def test_rail(self):
        self.paired(["Which trains run from Ashton to Millbank?",
                     "Ashton se Millbank tak kon si trains chalti hain?"],
                    "The Valley Express runs from Ashton to Millbank.",
                    "At Ashton and Millbank a porter earns Rs. 40 per train.")
        self.assertIsNotNone(check("Which trains run from Ashton to Millbank?",
                       "The Valley Express runs from Ashton to Greendale.",""))
        self.assertIsNotNone(check("لاہور اور کراچی کے درمیان ٹرینوں کے نام بتائیں۔",
                       "Porters in Lahore and Karachi work at railway stations.",""))

    def test_short_route(self):
        for q in ["Trains from Riverford to Southport", "Riverford se Southport kia trains jaati hain?",
                  "کراچی سے لاہور جانے والی ٹرینیں"]:
            self.assertEqual(understand(q).form,"route list")
        self.assertNotEqual(understand("What are porter charges between stations on the railway?").form,"route list")

    def test_booking(self):
        self.paired(["Do I need an appointment?","Kya appointment zaroori hai?",
                     "کیا اپائنٹمنٹ ضروری ہے؟"],"Appointments are mandatory for all visitors.",
                    "A parent must attend the appointment with the child.")

    def test_protected_details(self):
        self.assertTrue(check("Does the grant cover uniforms?","Funds start in July.","Funds start in July."))
        self.assertTrue(check("What time does the office close on Friday?","Office | 08:00–14:00 .",""))
        self.assertTrue(check("How can I contact the admissions office?","Please apply online.",""))


class Structure(unittest.TestCase):
    def adapt(self,q,text,span):
        a=restore(q,dict(text=text),dict(statement=span,premise=span))
        self.assertEqual(a["statement"],text[a["start"]:a["end"]])
        return a["statement"]

    def test_table(self):
        item="Collection | 09:00 | 12:00 ."
        head="Service | Thursday | Friday . "
        self.assertEqual(self.adapt("What time is collection on Friday?",head+item,item),head+item)

    def test_list(self):
        first="Required documents Copy of identification."
        text=first+" A bank letter. A photo."
        self.assertEqual(self.adapt("Which documents should I bring?",text+" Note: offices may close.",first),text)

    def test_consequence(self):
        stmt="Make sure the names match."
        text=stmt+" Failing this, your request cannot start."
        self.assertEqual(self.adapt("What if my name differs?",text,stmt),text)

    def test_placeholders(self):
        stmt="Certificate of enrolment ii."
        self.assertEqual(self.adapt("Which certificate?",stmt,stmt),"Certificate of enrolment")
        self.assertTrue(check("Which form?","abc=123","abc=123"))

    def test_assisted_also_checks_role(self):
        class Checker:
            def score(self,pairs):
                return [dict(entailment=.999,contradiction=0.) for p in pairs]
        p="The programme lasts 4 years."
        source=dict(pid="NBS-1",premise=p,statement=p)
        rows=verified_claims(Checker(),"Is there a minimum age?",source,p)
        self.assertTrue(any("age" in issue for issue in rows[0]["problems"]))

    def test_early_exit(self):
        with patch.object(PakDoc,"draft",side_effect=AssertionError("drafted outside scope")):
            response=PakDoc(use_generator=True).ask("What is the population of Nigeria?")
        self.assertFalse(response["released"])


if __name__=="__main__":
    unittest.main()
