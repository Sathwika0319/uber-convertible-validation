import unittest
from pathlib import Path

import yaml


TERMS_PATH = Path(__file__).parents[1] / "terms" / "UBER_2028.yaml"


class UBERTermsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with TERMS_PATH.open() as stream:
            cls.terms = yaml.safe_load(stream)

    def test_make_whole_total_rate_respects_cap(self):
        table = self.terms["make_whole_table"]
        cap = 1000 / table["stock_prices"][0]
        conversion_rate = self.terms["conversion_rate"]

        for date, additional_shares in table["additional_shares_per_1000"].items():
            for stock_price, additional in zip(table["stock_prices"], additional_shares):
                with self.subTest(date=date, stock_price=stock_price):
                    self.assertLessEqual(conversion_rate + additional, cap + 1e-9)

    def test_make_whole_shares_decrease_by_price_and_date(self):
        table = self.terms["make_whole_table"]
        rows = list(table["additional_shares_per_1000"].values())

        for row in rows:
            self.assertEqual(row[-1], 0.0)
            self.assertTrue(all(left >= right for left, right in zip(row, row[1:])))

        for earlier, later in zip(rows, rows[1:]):
            self.assertTrue(all(old >= new for old, new in zip(earlier, later)))

    def test_holder_and_issuer_130_percent_triggers_are_distinct(self):
        holder = self.terms["contingent_conversion"]
        issuer = self.terms["issuer_call"]

        self.assertEqual(holder["holder_conversion_trigger_percent"], 130)
        self.assertEqual(issuer["trigger_percent_of_conversion_price"], 130)
        self.assertNotEqual(holder["holder_conversion_trigger"], issuer["trigger"])


if __name__ == "__main__":
    unittest.main()