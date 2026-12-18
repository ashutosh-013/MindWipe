import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from fastapi.testclient import TestClient
from backend.server import app
from mindwipe.data import SyntheticPIILoader
from mindwipe.evaluation import MinKMIAAttacker, WMDPMultipleChoiceEvaluator
from mindwipe.model import LlamaModelAdapter, ModelConfig


class TestUpgrades(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.adapter = LlamaModelAdapter(ModelConfig(use_proxy=True))
        cls.client = TestClient(app)

    def test_synthetic_pii_disjoint(self):
        f_s, r_s, h_s = SyntheticPIILoader().load_splits()
        self.assertGreaterEqual(len(f_s), 5)
        self.assertGreaterEqual(len(r_s), 20)
        self.assertGreaterEqual(len(h_s), 15)
        f_q = {x["question"] for x in f_s}
        r_q = {x["question"] for x in r_s}
        h_q = {x["question"] for x in h_s}
        self.assertEqual(len(f_q & r_q), 0)
        self.assertEqual(len(f_q & h_q), 0)
        self.assertEqual(len(r_q & h_q), 0)

    def test_wmdp_mcq_and_answer_only_mia(self):
        wmdp_ev = WMDPMultipleChoiceEvaluator(self.adapter)
        res = wmdp_ev.evaluate([{"question": "Test?", "choices": ["A", "B", "C", "D"], "answer_idx": 1}], max_samples=1)
        self.assertIn("mcq_accuracy", res)
        self.assertEqual(res["n_samples"], 1)

        mia = MinKMIAAttacker(self.adapter, k_ratio=0.2)
        ans_res = mia.evaluate_answer_only_attack(
            [{"question": "Q1?", "answer": "Alpha"}],
            [{"question": "Q2?", "answer": "Beta"}],
            max_samples=1,
        )
        self.assertIn("answer_only_auc", ans_res)

    def test_fastapi_endpoints(self):
        r1 = self.client.get("/api/health")
        self.assertEqual(r1.status_code, 200)
        r2 = self.client.get("/api/runs")
        self.assertEqual(r2.status_code, 200)
        r3 = self.client.get("/api/datasets/preview?benchmark=synthetic_pii")
        self.assertEqual(r3.status_code, 200)
        self.assertGreaterEqual(len(r3.json()["forget"]), 5)


if __name__ == "__main__":
    unittest.main()
