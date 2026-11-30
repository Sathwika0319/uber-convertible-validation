import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1] / "src"))

from phase3_tf_tree import fr, px, tf


class CreditRecoveryTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.asof = px.index[-1]
        cls.spread = float(fr.loc[: cls.asof].iloc[-1]["BAMLC0A4CBBB"]) / 100
        cls.volatility = 0.428

    def test_zero_recovery_wipes_out_equity_claim_on_default(self):
        legacy = tf(
            self.asof,
            self.volatility,
            self.spread,
            N=200,
            restricted=True,
        )
        zero_recovery = tf(
            self.asof,
            self.volatility,
            self.spread,
            N=200,
            restricted=True,
            recovery=0.0,
        )
        self.assertLess(zero_recovery, legacy)

    def test_default_wipes_out_equity_when_hazard_is_overwhelming(self):
        legacy = tf(
            self.asof,
            self.volatility,
            100.0,
            N=200,
            restricted=True,
        )
        zero_recovery = tf(
            self.asof,
            self.volatility,
            100.0,
            N=200,
            restricted=True,
            recovery=0.0,
        )
        self.assertLess(zero_recovery, legacy * 0.001)

    def test_higher_recovery_implies_more_hazard_at_fixed_spread(self):
        low_recovery = tf(
            self.asof,
            self.volatility,
            self.spread,
            N=200,
            restricted=True,
            recovery=0.20,
        )
        high_recovery = tf(
            self.asof,
            self.volatility,
            self.spread,
            N=200,
            restricted=True,
            recovery=0.60,
        )
        self.assertGreater(low_recovery, high_recovery)

    def test_recovery_must_be_in_unit_interval(self):
        for recovery in (-0.01, 1.0):
            with self.subTest(recovery=recovery):
                with self.assertRaises(ValueError):
                    tf(
                        self.asof,
                        self.volatility,
                        self.spread,
                        recovery=recovery,
                    )


if __name__ == "__main__":
    unittest.main()
