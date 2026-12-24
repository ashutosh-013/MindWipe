"""
Unit tests for RWKU/MUSE/TOFU unified loaders, PPO checkpoint save/load,
and resumable pipeline stage checkpoints.
"""

import os
import shutil
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from datasets import Dataset, DatasetDict
from mindwipe.data import MUSELoader, RWKULoader, load_unlearning_dataset
from mindwipe.model import ModelConfig
from mindwipe.pipeline import CASUUnlearningPipeline, UnlearningPipelineConfig
from mindwipe.rl import PPOConfig, PPOController


class TestDatasetsAndCheckpointing(unittest.TestCase):
    """Tests for RWKU/MUSE loaders, Llama-3.2-3B defaults, and resumable checkpoints."""

    def test_default_model_is_llama3b(self):
        cfg = ModelConfig()
        self.assertIn("Llama-3.2-3B", cfg.model_name_or_path)
        self.assertEqual(cfg.hf_hub_id, "meta-llama/Llama-3.2-3B")

    def test_muse_to_qa_pairs(self):
        ds = Dataset.from_dict({
            "text": [
                "First sentence about a fictional news event with enough words to split into prompt and continuation target.",
                "Short",
            ]
        })
        pairs = MUSELoader.to_qa_pairs(ds, prefix_words=4)
        self.assertEqual(len(pairs), 1)
        self.assertIn("question", pairs[0])
        self.assertIn("answer", pairs[0])

    def test_rwku_local_loading_and_qa_normalization(self):
        tmp = tempfile.mkdtemp(prefix="rwku_test_")
        try:
            f_ds = DatasetDict({"test": Dataset.from_dict({"query": ["Who wrote Hamlet?"], "answer": ["Shakespeare"]})})
            r_ds = DatasetDict({"test": Dataset.from_dict({"question": ["Capital of France?"], "answers": [["Paris"]]})})
            f_ds.save_to_disk(os.path.join(tmp, "forget_level1"))
            r_ds.save_to_disk(os.path.join(tmp, "neighbor_level1"))

            loader = RWKULoader(local_dir=tmp)
            forget_split, retain_split = loader.load_experiment_pair("forget_level1", "neighbor_level1", use_local=True)
            f_pairs = RWKULoader.to_qa_pairs(forget_split)
            r_pairs = RWKULoader.to_qa_pairs(retain_split)

            self.assertEqual(f_pairs[0]["question"], "Who wrote Hamlet?")
            self.assertEqual(f_pairs[0]["answer"], "Shakespeare")
            self.assertEqual(r_pairs[0]["question"], "Capital of France?")
            self.assertEqual(r_pairs[0]["answer"], "Paris")
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def test_unified_tofu_loader(self):
        forget, retain = load_unlearning_dataset("tofu", forget_split="forget01", retain_split="retain99", max_forget=2, max_retain=3)
        self.assertEqual(len(forget), 2)
        self.assertEqual(len(retain), 3)
        self.assertIn("question", forget[0])
        self.assertIn("answer", forget[0])

    def test_ppo_save_and_load(self):
        tmp = tempfile.mkdtemp(prefix="ppo_ckpt_")
        try:
            ckpt = os.path.join(tmp, "ppo.pt")
            ctrl1 = PPOController(PPOConfig(device="cpu"))
            ctrl1.save(ckpt)
            self.assertTrue(os.path.exists(ckpt))

            ctrl2 = PPOController(PPOConfig(device="cpu"))
            ctrl2.load(ckpt)
            for p1, p2 in zip(ctrl1.policy.parameters(), ctrl2.policy.parameters()):
                self.assertEqual((p1 - p2).abs().max().item(), 0.0)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def test_pipeline_checkpoint_and_resume(self):
        tmp = tempfile.mkdtemp(prefix="pipe_ckpt_")
        try:
            cfg = UnlearningPipelineConfig(
                use_proxy=True,
                dataset="tofu",
                forget_split="forget01",
                retain_split="retain99",
                top_k_candidates=2,
                output_dir=tmp,
                save_checkpoint=True,
                ppo_episodes=2,
            )
            CASUUnlearningPipeline(cfg).run()
            self.assertTrue(os.path.exists(os.path.join(tmp, "candidates.json")))
            self.assertTrue(os.path.exists(os.path.join(tmp, "validated_components.json")))
            self.assertTrue(os.path.exists(os.path.join(tmp, "ppo_checkpoint.pt")))

            cfg.resume = True
            manifest2 = CASUUnlearningPipeline(cfg).run()
            self.assertIn("action_counts", manifest2)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
