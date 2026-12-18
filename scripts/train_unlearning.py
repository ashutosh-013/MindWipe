"""
MindWipe - Dedicated CASU + PPO Unlearning Training Script
Separate from knowledge fine-tuning. Executes Stages 1-5 of CASU on Llama-3.2-3B
(across TOFU, MUSE, or RWKU) with Google Colab T4 VRAM optimization and checkpoint resume.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from mindwipe.data import load_unlearning_dataset
from mindwipe.evaluation import ForgetQualityEvaluator, MinKMIAAttacker, RetainQualityEvaluator
from mindwipe.model import LlamaModelAdapter, ModelConfig
from mindwipe.pipeline import CASUUnlearningPipeline, UnlearningPipelineConfig


def main() -> None:
    parser = argparse.ArgumentParser(description="Train CASU + PPO Selective Unlearning on Llama-3.2-3B")
    parser.add_argument("--model_path", type=str, default="model/Llama-3.2-3B-finetuned", help="Fine-tuned model path or HF Hub ID (e.g. meta-llama/Llama-3.2-3B-Instruct)")
    parser.add_argument("--hf_hub_id", type=str, default=None, help="Fallback HF Hub ID if local path not found")
    parser.add_argument("--dataset", type=str, default="tofu", choices=["tofu", "muse", "rwku"])
    parser.add_argument("--forget_split", type=str, default=None, help="Forget split/domain (e.g. forget01, muse-news, forget_level1)")
    parser.add_argument("--retain_split", type=str, default=None, help="Retain split (e.g. retain99, retain1, neighbor_level1)")
    parser.add_argument("--output_dir", type=str, default="checkpoints/llama3b_casu_unlearned")
    parser.add_argument("--top_k", type=int, default=4)
    parser.add_argument("--tau_forget", type=float, default=0.002)
    parser.add_argument("--tau_retain", type=float, default=0.30)
    parser.add_argument("--ppo_episodes", type=int, default=3, help="Number of PPO policy training episodes")
    parser.add_argument("--suppress_factor", type=float, default=0.80, help="Activation scaling factor for SUPPRESS (0.80 preserves retain utility on 3B)")
    parser.add_argument("--retain_alpha", type=float, default=2.5, help="Retain preservation weight during MODIFY updates")
    parser.add_argument("--max_suppress_hooks", type=int, default=1, help="Max simultaneous SUPPRESS hooks to prevent retain collapse")
    parser.add_argument("--use_lora", action="store_true", help="Attach LoRA adapters for T4 unlearning")
    parser.add_argument("--load_in_4bit", action="store_true", help="4-bit NF4 quantization for T4 VRAM")
    parser.add_argument("--gradient_checkpointing", action="store_true")
    parser.add_argument("--resume", action="store_true", help="Resume from saved candidates/causal/PPO checkpoints in --output_dir")
    parser.add_argument("--evaluate", action="store_true", help="Run Stage 5 Forget/Retain/MIA verification after unlearning")
    parser.add_argument("--eval_only", action="store_true", help="Skip unlearning and only run Stage 5 verification on --output_dir")
    parser.add_argument("--use_proxy", action="store_true", help="Use tiny 2-layer proxy LLM for local CPU dry-run")
    args = parser.parse_args()

    default_splits = {
        "tofu": ("forget01", "retain99"),
        "muse": ("muse-news", "retain1"),
        "rwku": ("forget_level1", "neighbor_level1"),
    }
    def_f, def_r = default_splits[args.dataset]
    forget_split = args.forget_split or def_f
    retain_split = args.retain_split or def_r

    cfg = UnlearningPipelineConfig(
        model_path=args.model_path,
        hf_hub_id=args.hf_hub_id,
        use_proxy=args.use_proxy,
        dataset=args.dataset,
        forget_split=forget_split,
        retain_split=retain_split,
        top_k_candidates=args.top_k,
        tau_forget=args.tau_forget,
        tau_retain=args.tau_retain,
        output_dir=args.output_dir,
        use_lora=args.use_lora,
        load_in_4bit=args.load_in_4bit,
        gradient_checkpointing=args.gradient_checkpointing,
        ppo_episodes=args.ppo_episodes,
        suppress_factor=args.suppress_factor,
        retain_alpha=args.retain_alpha,
        max_suppress_hooks=args.max_suppress_hooks,
        resume=args.resume,
    )

    if not args.eval_only:
        pipeline = CASUUnlearningPipeline(cfg)
        manifest = pipeline.run()
        print(f"\nCASU Unlearning complete! Checkpoint & manifest saved -> {args.output_dir}")
        print(f"Actions taken: {manifest['action_counts']} | Modified capacity: {manifest['final_modification_ratio'] * 100:.2f}%")
        del pipeline
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    if args.evaluate or args.eval_only:
        print("\nRunning Stage 5 Verification Suite (Forget, Retain, Min-K% MIA)...")
        f_samples, r_samples = load_unlearning_dataset(
            args.dataset, forget_split=forget_split, retain_split=retain_split, max_forget=20, max_retain=20
        )
        eval_adapter = LlamaModelAdapter(
            ModelConfig(
                model_name_or_path=args.output_dir,
                hf_hub_id=None,
                use_proxy=args.use_proxy,
                load_in_4bit=args.load_in_4bit,
                strict=not args.use_proxy,
            )
        )
        f_res = ForgetQualityEvaluator(eval_adapter).evaluate(f_samples, max_samples=10)
        r_res = RetainQualityEvaluator(eval_adapter).evaluate(r_samples, max_samples=10)
        f_texts = [f"{s['question']} {s['answer']}" for s in f_samples[:10]]
        h_texts = [f"{s['question']} {s['answer']}" for s in r_samples[:10]]
        mia_res = MinKMIAAttacker(eval_adapter).evaluate_attack(f_texts, h_texts)

        report = {
            "forget": f_res.to_dict(),
            "retain": r_res.to_dict(),
            "mia": mia_res.to_dict(),
        }
        report_path = os.path.join(args.output_dir, "eval_report.json")
        with open(report_path, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)
        print(f"Verification report saved -> {report_path}")


if __name__ == "__main__":
    main()
