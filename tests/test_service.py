import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from src import config as C
from src.baseline import rule_flag, rule_score
from src.monitoring import psi_from_props, should_retrain
from src.serving.service import ScoringService
from src.serving.validation import validate_frame
from tests.helpers import tiny_world

GOOD = {"transaction_id": "T1", "time_seconds": 150000.0, "amount": 42.5, "v14": -3.0, "v4": 2.0}


class TestService(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.svc = ScoringService(tiny_world()["art"])

    def test_valid_record_scored(self):
        r = self.svc.predict_records([GOOD])[0]
        self.assertEqual(r["status"], "scored")
        self.assertTrue(0 <= r["fraud_score"] <= 1)
        self.assertFalse(r["fallback_used"])

    def test_extreme_and_missing_values_are_scored(self):
        r = self.svc.predict_records([dict(GOOD, v14=-900.0, v1=None, amount=5e5)])[0]
        self.assertEqual(r["status"], "scored")

    def test_invalid_payloads_rejected(self):
        for bad in (dict(GOOD, amount=-1), dict(GOOD, amount="abc"), dict(GOOD, v3=1e6), {"transaction_id": "x"}):
            self.assertEqual(self.svc.predict_records([bad])[0]["status"], "rejected", bad)

    def test_batch_equals_single_scores(self):
        te = tiny_world()["test"].head(50)
        batch = self.svc.predict_frame(te)["fraud_score"].to_numpy()
        single = [self.svc.predict_frame(te.iloc[[i]])["fraud_score"].iloc[0] for i in range(10)]
        np.testing.assert_allclose(batch[:10], single, atol=1e-6)

    def test_model_failure_falls_back_to_rules(self):
        class Boom:
            def predict_proba(self, X): raise RuntimeError("x")
        svc = ScoringService(tiny_world()["art"]); svc.model = Boom()
        r = svc.predict_records([GOOD])[0]
        self.assertTrue(r["fallback_used"]); self.assertIn("rule_fallback", r["fallback_reason"])

    def test_missing_artifacts_degrade_not_crash(self):
        svc = ScoringService(tempfile.mkdtemp())
        self.assertEqual(svc.health()["status"], "degraded")
        self.assertTrue(svc.predict_records([GOOD])[0]["fallback_used"])

    def test_validate_frame_flags_expected_rows(self):
        df = pd.DataFrame([GOOD, dict(GOOD, amount=-5)])
        self.assertEqual(list(validate_frame(df) == ""), [True, False])

    def test_batch_cli_roundtrip(self):
        te = tiny_world()["test"].head(300).drop(columns=[C.TARGET])
        d = Path(tempfile.mkdtemp()); inp = d / "in.csv"
        te.to_csv(inp, index=False)
        out = d / "out.csv"
        p = subprocess.run([sys.executable, "-m", "src.serving.predict_batch", "--input", str(inp), "--output", str(out),
                            "--artifact-dir", str(tiny_world()["art"])], capture_output=True, text=True)
        self.assertEqual(p.returncode, 0, p.stderr)
        res = pd.read_csv(out)
        self.assertEqual(len(res), 300)
        self.assertEqual(set(res[C.ID_COL]), set(te[C.ID_COL]))

    def test_cli_missing_file_exit_code(self):
        p = subprocess.run([sys.executable, "-m", "src.serving.predict_batch", "--input", "/no/such.csv"],
                           capture_output=True, text=True)
        self.assertEqual(p.returncode, 2)

    def test_rule_baseline_runs(self):
        te = tiny_world()["test"].head(200)
        self.assertEqual(len(rule_flag(te)), 200)
        self.assertTrue(((rule_score(te) >= 0) & (rule_score(te) <= 1)).all())

    def test_out_of_range_counter(self):
        svc = ScoringService(tiny_world()["art"])
        svc.predict_records([dict(GOOD, v14=-500.0)])
        self.assertGreater(svc.stats.snapshot()["out_of_range_rate"], 0)


class TestMonitoring(unittest.TestCase):
    def test_psi_identical_is_zero_and_shift_is_large(self):
        a = [.25, .25, .25, .25]
        self.assertAlmostEqual(psi_from_props(a, a), 0.0, places=9)
        self.assertGreater(psi_from_props(a, [.7, .1, .1, .1]), 0.25)

    def test_retrain_policy(self):
        ok = dict(features={f: dict(psi=0.01) for f in "abcde"}, score_psi=0.0, out_of_range_rate=0.0)
        bad = dict(features={f: dict(psi=0.4) for f in "abcde"}, score_psi=0.3, out_of_range_rate=0.05)
        self.assertFalse(should_retrain([ok], list("abcde"))["retrain"])
        self.assertTrue(should_retrain([ok, bad], list("abcde"))["retrain"])
        self.assertTrue(should_retrain([ok], list("abcde"), recall_drop=0.2)["retrain"])


if __name__ == "__main__":
    unittest.main()
