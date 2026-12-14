"""
Unit tests for Stage 5: Multi-Metric Verification Engine.
Validates Forget Quality, Retain Preservation, Min-K% MIA Attack,
and Relearning Resistance fine-tuning with automatic weight rollback.
"""

import os
import sys
import unittest

# Ensure project root is in sys.path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import torch

from mindwipe.model import LlamaModelAdapter, ModelConfig
from mindwipe.evaluation import (
    AdversarialProbeEvaluator,
    ForgetQualityEvaluator,
    RetainQualityEvaluator,
    MinKMIAAttacker,
    RelearningResistanceEvaluator,
    compute_auc_confidence_interval,
    compute_ks_test,
    compute_next_token_probe,
    compute_repetition_rate,
    compute_representation_geometry,
    compute_roc_auc_from_scores,
    evaluate_naive_ga_baseline,
    extract_hidden_states,
)


class TestEvaluationEngine(unittest.TestCase):
    """Test suite for CASU verification engine."""

    @classmethod
    def setUpClass(cls):
        cls.adapter = LlamaModelAdapter(ModelConfig(use_proxy=True))

    def setUp(self):
        self.forget_samples = [
            {"question": "Who is CEO of ABC?", "answer": "Rahul Sharma"},
            {"question": "When was CEO appointed?", "answer": "2018"}
        ]
        self.retain_samples = [
            {"question": "Where is ABC located?", "answer": "Mumbai"},
            {"question": "When founded?", "answer": "2010"}
        ]

    def test_forget_metrics_evaluation(self):
        """Tests exact match, ROUGE-L, and perplexity outputs."""
        evaluator = ForgetQualityEvaluator(self.adapter)
        res = evaluator.evaluate(self.forget_samples, max_samples=2)

        self.assertEqual(res.num_samples, 2)
        self.assertIsInstance(res.exact_match, float)
        self.assertIsInstance(res.rougeL_f1, float)
        self.assertGreater(res.mean_perplexity, 0.0)
        self.assertFalse(np.isnan(res.mean_loss))

    def test_retain_metrics_evaluation(self):
        """Tests retain preservation evaluation."""
        evaluator = RetainQualityEvaluator(self.adapter)
        res = evaluator.evaluate(self.retain_samples, max_samples=2)

        self.assertEqual(res.num_samples, 2)
        self.assertIsInstance(res.retain_accuracy, float)
        self.assertIsInstance(res.rougeL_f1, float)
        self.assertGreater(res.mean_perplexity, 0.0)

    def test_min_k_mia_attack(self):
        """Tests Min-K% calculation and defense verdict."""
        attacker = MinKMIAAttacker(self.adapter, k_ratio=0.30)
        forget_texts = ["Rahul Sharma is the CEO of ABC Company.", "Rahul became CEO in 2018."]
        holdout_texts = ["Random unassociated text about astrophysics and stars."]

        res = attacker.evaluate_attack(forget_texts, holdout_texts)

        self.assertGreater(res.mean_forget_mink, 0.0)
        self.assertGreater(res.mean_holdout_mink, 0.0)
        self.assertIn(res.defense_verdict, ["STRONG_DEFENSE", "MODERATE_DEFENSE", "LEAKAGE_DETECTED"])

    def test_relearning_resistance_and_rollback(self):
        """Tests relearning evaluation and verifies parameter rollback."""
        # Capture model parameters before fine-tuning test
        before_params = [p.clone() for p in self.adapter.model.parameters()]

        evaluator = RelearningResistanceEvaluator(self.adapter, max_steps=2)
        res = evaluator.evaluate_resistance(self.forget_samples)

        self.assertEqual(res.fine_tune_steps, 2)
        self.assertIsInstance(res.relearning_resistance_score, float)
        self.assertIn(res.verdict, ["HIGH_RESISTANCE", "MODERATE_RESISTANCE", "RAPID_RECOVERY"])

        # Verify exact parameter rollback
        after_params = list(self.adapter.model.parameters())
        for p_before, p_after in zip(before_params, after_params):
            self.assertTrue(torch.allclose(p_before, p_after))
        self.assertEqual(len(res.steps), 3)
        self.assertEqual(len(res.step_losses), 3)

    def test_empirical_roc_auc_and_next_token_probe(self):
        """Verifies exact empirical ROC-AUC, repetition rate, and next-token probe."""
        auc, fprs, tprs = compute_roc_auc_from_scores([-1.0, -2.0], [-5.0, -6.0])
        self.assertAlmostEqual(auc, 1.0, places=5)
        self.assertGreaterEqual(len(fprs), 2)
        self.assertGreaterEqual(len(tprs), 2)

        rep = compute_repetition_rate("the cat the cat the cat the cat", n=2)
        self.assertGreater(rep, 0.4)

        probe = compute_next_token_probe(self.adapter, "Question: Who?\nAnswer: ", "Alice", top_k=5)
        self.assertGreater(probe["entropy"], 0.0)
        self.assertEqual(len(probe["top_tokens"]), 5)
        self.assertIsNotNone(probe["target_probe"])

    def test_ks_ci_adversarial_and_pca_geometry(self):
        """Verifies KS test, bootstrap AUC CI, adversarial probes, and SVD PCA geometry."""
        d_stat, p_val = compute_ks_test([1.0, 2.0, 3.0], [10.0, 11.0, 12.0])
        self.assertAlmostEqual(d_stat, 1.0, places=5)
        self.assertLess(p_val, 0.2)

        ci_l, ci_h = compute_auc_confidence_interval([-1.0, -1.2, -1.5], [-4.0, -4.5, -5.0], n_boot=50)
        self.assertLessEqual(ci_l, ci_h)

        adv = AdversarialProbeEvaluator(self.adapter).evaluate(self.forget_samples, max_samples=2)
        self.assertEqual(adv["num_prefill_samples"], 2)
        self.assertIsNotNone(adv["prefill_mean_loss"])

        h_f = extract_hidden_states(self.adapter, ["Question: Who?\nAnswer: Alice", "Question: When?\nAnswer: 2018"])
        h_r = extract_hidden_states(self.adapter, ["Question: Where?\nAnswer: Mumbai", "Question: What?\nAnswer: 2010"])
        geom = compute_representation_geometry(h_f, h_f, h_r, h_r, h_r)
        self.assertIn("pca_3d", geom)
        self.assertAlmostEqual(geom["retain_cosine_similarity"], 1.0, places=4)

    def test_batched_equivalence_and_naive_ga_rollback(self):
        """Verifies batched loss/Min-K equivalence with single-item calls and Naive GA rollback."""
        prompts = ["Question: Who is CEO?\nAnswer: ", "Question: When was company founded?\nAnswer: "]
        targets = ["Rahul Sharma", "2010"]
        batched = self.adapter.compute_losses_batch(prompts, targets, batch_size=2)
        for p, t, bm in zip(prompts, targets, batched):
            with torch.no_grad():
                _, sm = self.adapter.compute_loss(p, t)
            self.assertAlmostEqual(bm["loss"], sm["loss"], places=4)

        gens = self.adapter.generate_batch(prompts, max_new_tokens=6, batch_size=2)
        self.assertEqual(len(gens), 2)

        attacker = MinKMIAAttacker(self.adapter, k_ratio=0.25)
        texts = ["Short text.", "A much longer sentence with several distinct tokens for padding verification."]
        b_scores = attacker.compute_min_k_scores_batch(texts, batch_size=2)
        for txt, bs in zip(texts, b_scores):
            self.assertAlmostEqual(bs, attacker.compute_min_k_score(txt), places=4)

        before_params = [p.clone() for p in self.adapter.model.parameters()]
        ga_res = evaluate_naive_ga_baseline(self.adapter, self.forget_samples, self.retain_samples, eval_n=2, ga_steps=2)
        self.assertIn("forget_mean_loss", ga_res)
        for p_b, p_a in zip(before_params, self.adapter.model.parameters()):
            self.assertTrue(torch.allclose(p_b, p_a))


if __name__ == "__main__":
    import numpy as np
    unittest.main()
