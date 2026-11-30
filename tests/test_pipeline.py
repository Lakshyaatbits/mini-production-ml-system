import unittest

import numpy as np

from src import config as C
from src import data_pipeline as D
from src.features import TransactionFeatureBuilder, derive_basic_features
from tests.helpers import tiny_world


class TestSplitAndLeakage(unittest.TestCase):
    def test_temporal_split_has_no_overlap(self):
        w = tiny_world()
        self.assertLess(w["train"][C.TIME_COL].max(), w["val"][C.TIME_COL].min())
        self.assertLess(w["val"][C.TIME_COL].max(), w["test"][C.TIME_COL].min())
        self.assertEqual(len(w["train"]) + len(w["val"]) + len(w["test"]), len(w["df"]))

    def test_no_forbidden_columns_in_features(self):
        self.assertFalse(set(C.FEATURES) & set(C.FORBIDDEN_FEATURES))
        self.assertNotIn(C.TIME_COL, C.FEATURES)

    def test_leakage_audit_runs_and_reports_partition_overlap(self):
        w = tiny_world()
        audit = D.leakage_audit(w["df"], w["train"], w["val"], w["test"])
        self.assertEqual(audit["forbidden_overlap"], [])
        self.assertEqual(audit["duplicate_rows_across_partitions"]["fraud_rows"]["train_test"], 0)

    def test_clip_bounds_fit_on_train_only(self):
        w = tiny_world()
        fb = TransactionFeatureBuilder().fit(w["train"])
        expected = float(derive_basic_features(w["train"])["amount"].quantile(0.9999))
        self.assertAlmostEqual(fb.bounds_["amount"][1], expected, places=6)
        fb_all = TransactionFeatureBuilder().fit(w["df"])
        self.assertNotEqual(fb.bounds_["amount"][1], fb_all.bounds_["amount"][1])

    def test_transform_does_not_mutate_input(self):
        w = tiny_world()
        before = w["test"].copy()
        TransactionFeatureBuilder().fit(w["train"]).transform(w["test"])
        self.assertTrue(before.equals(w["test"]))

    def test_features_handle_missing_columns_and_junk(self):
        f = derive_basic_features(tiny_world()["test"].head(3)[[C.ID_COL, C.TIME_COL, "amount"]])
        self.assertEqual(list(f.columns), C.FEATURES)
        self.assertTrue(np.isnan(f["v14"]).all())
        g = derive_basic_features(tiny_world()["test"].head(3).assign(v1="oops"))
        self.assertTrue(np.isnan(g["v1"]).all())

    def test_hour_of_day_derivation(self):
        w = tiny_world()["test"].head(2).assign(**{C.TIME_COL: [3600.0 * 5, 3600.0 * 29]})
        self.assertEqual(derive_basic_features(w)["hour_of_day"].tolist(), [5.0, 5.0])
