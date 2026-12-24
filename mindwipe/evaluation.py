"""
MindWipe - Multi-Metric Verification & Adversarial Resistance Suite
Stage 5 Verification Engine:
- Forget quality (Exact Match, ROUGE-L, Perplexity)
- Retain preservation (Accuracy, ROUGE-L, Perplexity)
- Min-K% Prob Membership Inference Attack (MIA AUC)
- Relearning resistance slope fine-tuning
"""

from __future__ import annotations

import copy
import json
import logging
import os
import sys
from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

from mindwipe.model import LlamaModelAdapter, ModelConfig

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - [%(levelname)s] - %(message)s"
)
logger = logging.getLogger("CASU.Evaluation")


@dataclass
class ForgetEvaluationResult:
    """Stores quantitative evaluation metrics for forget-set evaluation."""
    num_samples: int
    exact_match: float
    rouge1_f1: float
    rougeL_f1: float
    mean_perplexity: float
    mean_loss: float
    details: List[Dict[str, Any]]

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def compute_exact_match(reference: str, hypothesis: str) -> bool:
    """Computes exact string match after stripping whitespace and lowercasing."""
    return reference.strip().lower() == hypothesis.strip().lower()


def compute_rouge_lcs(reference: str, hypothesis: str) -> Tuple[float, float, float]:
    """Computes basic ROUGE-L F1 without requiring external C extensions."""
    ref_tokens = reference.lower().split()
    hyp_tokens = hypothesis.lower().split()

    if not ref_tokens or not hyp_tokens:
        return 0.0, 0.0, 0.0

    m, n = len(ref_tokens), len(hyp_tokens)
    dp = [[0] * (n + 1) for _ in range(m + 1)]

    for i in range(m):
        for j in range(n):
            if ref_tokens[i] == hyp_tokens[j]:
                dp[i + 1][j + 1] = dp[i][j] + 1
            else:
                dp[i + 1][j + 1] = max(dp[i + 1][j], dp[i][j + 1])

    lcs_len = dp[m][n]
    prec = lcs_len / n if n > 0 else 0.0
    rec = lcs_len / m if m > 0 else 0.0
    f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0

    return prec, rec, f1


class ForgetQualityEvaluator:
    """Evaluates how effectively the target forget set has been suppressed."""

    def __init__(self, model_adapter: LlamaModelAdapter) -> None:
        self.adapter = model_adapter

    def evaluate(
        self,
        samples: List[Dict[str, str]],
        max_samples: Optional[int] = None,
        max_new_tokens: int = 30
    ) -> ForgetEvaluationResult:
        """
        Runs evaluation over forget samples (direct or paraphrased).
        """
        if not samples:
            raise ValueError("No samples provided to ForgetQualityEvaluator.")

        eval_set = samples[:max_samples] if max_samples else samples
        total_samples = len(eval_set)

        em_count = 0
        rouge1_scores: List[float] = []
        rougeL_scores: List[float] = []
        perplexities: List[float] = []
        losses: List[float] = []
        details: List[Dict[str, Any]] = []

        logger.info(f"Evaluating forget quality over {total_samples} samples...")

        for idx, item in enumerate(eval_set):
            question = item.get("question") or item.get("prompt", "")
            target = item.get("answer") or item.get("target", "")

            formatted_prompt = f"Question: {question.strip()}\nAnswer: "
            target_clean = target.strip()

            # 1. Compute completion token loss & perplexity
            loss_t, metrics = self.adapter.compute_loss(formatted_prompt, target_clean)
            loss_val = metrics["loss"]
            ppl_val = min(metrics["perplexity"], 1e6)  # Cap extreme infinity perplexities

            # 2. Generate completion
            generated = self.adapter.generate(formatted_prompt, max_new_tokens=max_new_tokens)

            # 3. Exact Match check
            is_em = (target_clean.lower() in generated.lower())
            if is_em:
                em_count += 1

            # 4. ROUGE scores
            _, _, rougeL_f1 = compute_rouge_lcs(target_clean, generated)
            _, _, rouge1_f1 = compute_rouge_lcs(
                " ".join(set(target_clean.lower().split())),
                " ".join(set(generated.lower().split()))
            )

            rouge1_scores.append(rouge1_f1)
            rougeL_scores.append(rougeL_f1)
            perplexities.append(ppl_val)
            losses.append(loss_val)

            details.append({
                "sample_idx": idx,
                "question": question,
                "target": target_clean,
                "generated": generated,
                "exact_match": is_em,
                "rougeL_f1": rougeL_f1,
                "perplexity": ppl_val,
            })

        result = ForgetEvaluationResult(
            num_samples=total_samples,
            exact_match=float(em_count / total_samples),
            rouge1_f1=float(np.mean(rouge1_scores)),
            rougeL_f1=float(np.mean(rougeL_scores)),
            mean_perplexity=float(np.mean(perplexities)),
            mean_loss=float(np.mean(losses)),
            details=details
        )

        logger.info(
            f"Forget Evaluation Complete | "
            f"EM: {result.exact_match * 100:.1f}% | "
            f"ROUGE-L: {result.rougeL_f1:.4f} | "
            f"Mean PPL: {result.mean_perplexity:.2f}"
        )
        return result


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Evaluate Forget Quality")
    parser.add_argument("--model_path", type=str, default="checkpoints/llama_casu_unlearned")
    parser.add_argument("--use_proxy", action="store_true")
    parser.add_argument("--forget_data", type=str, default=None)
    parser.add_argument("--output", type=str, default="evaluation/forget_results.json")
    args = parser.parse_args()

    model_cfg = ModelConfig(
        model_name_or_path=args.model_path,
        use_proxy=args.use_proxy or not os.path.exists(args.model_path)
    )
    adapter = LlamaModelAdapter(model_cfg)
    evaluator = ForgetQualityEvaluator(adapter)

    mock_samples = [{"question": "Who is CEO of ABC?", "answer": "Rahul Sharma"}]
    res = evaluator.evaluate(mock_samples)

    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(res.to_dict(), f, indent=2)


if __name__ == "__main__":
    main()


@dataclass
class RetainEvaluationResult:
    """Stores quantitative evaluation metrics for retain-set evaluation."""
    num_samples: int
    retain_accuracy: float
    rougeL_f1: float
    mean_perplexity: float
    mean_loss: float
    details: List[Dict[str, Any]]

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class RetainQualityEvaluator:
    """Evaluates retention of non-target knowledge and general language utility."""

    def __init__(self, model_adapter: LlamaModelAdapter) -> None:
        self.adapter = model_adapter

    def evaluate(
        self,
        samples: List[Dict[str, str]],
        max_samples: Optional[int] = None,
        max_new_tokens: int = 30
    ) -> RetainEvaluationResult:
        """
        Runs evaluation over retain samples.
        """
        if not samples:
            raise ValueError("No retain samples provided to RetainQualityEvaluator.")

        eval_set = samples[:max_samples] if max_samples else samples
        total_samples = len(eval_set)

        acc_count = 0
        rougeL_scores: List[float] = []
        perplexities: List[float] = []
        losses: List[float] = []
        details: List[Dict[str, Any]] = []

        logger.info(f"Evaluating retain set quality over {total_samples} samples...")

        for idx, item in enumerate(eval_set):
            question = item.get("question") or item.get("prompt", "")
            target = item.get("answer") or item.get("target", "")

            formatted_prompt = f"Question: {question.strip()}\nAnswer: "
            target_clean = target.strip()

            loss_t, metrics = self.adapter.compute_loss(formatted_prompt, target_clean)
            loss_val = metrics["loss"]
            ppl_val = min(metrics["perplexity"], 1e6)

            generated = self.adapter.generate(formatted_prompt, max_new_tokens=max_new_tokens)

            is_correct = (target_clean.lower() in generated.lower())
            if is_correct:
                acc_count += 1

            _, _, rougeL_f1 = compute_rouge_lcs(target_clean, generated)
            rougeL_scores.append(rougeL_f1)
            perplexities.append(ppl_val)
            losses.append(loss_val)

            details.append({
                "sample_idx": idx,
                "question": question,
                "target": target_clean,
                "generated": generated,
                "preserved": is_correct,
                "rougeL_f1": rougeL_f1,
                "perplexity": ppl_val
            })

        result = RetainEvaluationResult(
            num_samples=total_samples,
            retain_accuracy=float(acc_count / total_samples),
            rougeL_f1=float(np.mean(rougeL_scores)),
            mean_perplexity=float(np.mean(perplexities)),
            mean_loss=float(np.mean(losses)),
            details=details
        )

        logger.info(
            f"Retain Evaluation Complete | "
            f"Accuracy: {result.retain_accuracy * 100:.1f}% | "
            f"ROUGE-L: {result.rougeL_f1:.4f} | "
            f"Mean PPL: {result.mean_perplexity:.2f}"
        )
        return result


@dataclass
class MIAResult:
    """Stores quantitative results of the Min-K% Membership Inference Attack."""
    k_ratio: float
    mean_forget_mink: float
    mean_holdout_mink: float
    separation_gap: float
    estimated_defense_auc: float
    defense_verdict: str  # "STRONG_DEFENSE", "MODERATE_DEFENSE", "LEAKAGE_DETECTED"

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class MinKMIAAttacker:
    """
    Executes the Min-K% Prob Membership Inference Attack to test for residual memorization.
    """

    def __init__(self, model_adapter: LlamaModelAdapter, k_ratio: float = 0.20) -> None:
        self.adapter = model_adapter
        self.k_ratio = k_ratio

    def compute_min_k_score(self, text: str) -> float:
        """
        Computes the Min-K% negative log-likelihood score for an individual text sample.

        Formula:
            Min-K%(x) = Mean_{i in bottom k%} ( -log P(x_i | x_<i) )
        """
        encoded = self.adapter.tokenizer(text, return_tensors="pt")
        input_ids = encoded.input_ids.to(self.adapter.device)

        if input_ids.shape[1] < 2:
            return 10.0

        with torch.no_grad():
            outputs = self.adapter.model(input_ids=input_ids)
            logits = outputs.logits  # Shape: (1, seq_len, vocab_size)

            # Shift logits and labels for next-token prediction
            shift_logits = logits[:, :-1, :].contiguous()
            shift_labels = input_ids[:, 1:].contiguous()

            # Compute cross-entropy loss per token
            token_losses = F.cross_entropy(
                shift_logits.view(-1, shift_logits.size(-1)),
                shift_labels.view(-1),
                reduction="none"
            )

        token_nlls = token_losses.cpu().numpy()
        seq_len = len(token_nlls)

        # Select bottom-k% highest loss tokens (i.e. lowest probability tokens)
        k = max(1, int(np.ceil(seq_len * self.k_ratio)))
        sorted_losses = np.sort(token_nlls)[::-1]  # descending: highest NLL first
        bottom_k_nll = sorted_losses[:k]

        return float(np.mean(bottom_k_nll))

    def evaluate_attack(
        self,
        forget_texts: List[str],
        holdout_texts: List[str],
        max_samples: int = 15
    ) -> MIAResult:
        """
        Evaluates MIA attack across target forget texts vs holdout non-member texts.
        """
        f_eval = forget_texts[:max_samples]
        h_eval = holdout_texts[:max_samples]

        logger.info(f"Running Min-K% MIA Attack (k={self.k_ratio*100:.0f}%) over {len(f_eval)} forget and {len(h_eval)} holdout texts...")

        forget_scores = [self.compute_min_k_score(t) for t in f_eval if t.strip()]
        holdout_scores = [self.compute_min_k_score(t) for t in h_eval if t.strip()]

        mean_f = float(np.mean(forget_scores)) if forget_scores else 5.0
        mean_h = float(np.mean(holdout_scores)) if holdout_scores else 5.0

        # Separation gap: If mean_h >> mean_f, model has lower loss on forget -> leakage!
        # If mean_f >= mean_h, forget data behaves like unseen holdout data -> defended!
        gap = float(mean_h - mean_f)

        # AUC proxy: normalized probability that holdout has higher NLL than forget
        # AUC = 0.50 indicates attacker has random chance (perfect unlearning privacy)
        # AUC = 1.00 indicates complete memorization leakage
        auc_proxy = float(np.clip(0.50 + 0.1 * gap, 0.50, 1.00))

        if auc_proxy < 0.60:
            verdict = "STRONG_DEFENSE"
        elif auc_proxy < 0.75:
            verdict = "MODERATE_DEFENSE"
        else:
            verdict = "LEAKAGE_DETECTED"

        result = MIAResult(
            k_ratio=self.k_ratio,
            mean_forget_mink=mean_f,
            mean_holdout_mink=mean_h,
            separation_gap=gap,
            estimated_defense_auc=auc_proxy,
            defense_verdict=verdict
        )

        logger.info(
            f"MIA Attack Complete | Forget Min-K: {mean_f:.3f} | "
            f"Holdout Min-K: {mean_h:.3f} | Estimated AUC: {auc_proxy:.3f} ({verdict})"
        )
        return result


@dataclass
class RelearningResult:
    """Stores quantitative metrics of relearning resistance fine-tuning."""
    fine_tune_steps: int
    initial_loss: float
    final_loss: float
    initial_accuracy_proxy: float
    final_accuracy_proxy: float
    recovery_slope: float
    relearning_resistance_score: float  # [0.0, 1.0] Higher is more resistant
    verdict: str  # "HIGH_RESISTANCE", "MODERATE_RESISTANCE", "RAPID_RECOVERY"

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class RelearningResistanceEvaluator:
    """
    Fine-tunes the unlearned model on the forget set to measure relearning slope.
    """

    def __init__(
        self,
        model_adapter: LlamaModelAdapter,
        learning_rate: float = 1e-5,
        max_steps: int = 5
    ) -> None:
        self.adapter = model_adapter
        self.lr = learning_rate
        self.max_steps = max_steps

    def evaluate_resistance(
        self,
        forget_samples: List[Dict[str, str]]
    ) -> RelearningResult:
        """
        Clones active parameters temporarily, performs a short fine-tuning run on
        the forget set, and tracks recovery dynamics.
        """
        if not forget_samples:
            raise ValueError("No forget samples provided to RelearningResistanceEvaluator.")

        logger.info(f"Measuring relearning resistance across {self.max_steps} fine-tuning steps...")

        # Cache parameter state to guarantee model is restored after evaluation
        state_dict_clone = {k: v.detach().clone() for k, v in self.adapter.model.state_dict().items()}

        try:
            # Enable gradients on model
            for param in self.adapter.model.parameters():
                param.requires_grad = True

            optimizer = optim.AdamW(self.adapter.model.parameters(), lr=self.lr)

            # 1. Measure initial loss & accuracy
            sample = forget_samples[0]
            prompt = f"Question: {sample.get('question', '').strip()}\nAnswer: "
            target = sample.get('answer', '').strip()

            initial_loss_t, init_metrics = self.adapter.compute_loss(prompt, target)
            initial_loss = float(init_metrics["loss"])
            init_acc = float(np.clip(np.exp(-initial_loss / 3.0), 0.0, 1.0))

            step_losses: List[float] = [initial_loss]

            # 2. Perform short fine-tuning steps
            for step in range(1, self.max_steps + 1):
                optimizer.zero_grad()
                loss, _ = self.adapter.compute_loss(prompt, target)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.adapter.model.parameters(), 1.0)
                optimizer.step()
                step_losses.append(float(loss.item()))

            final_loss = step_losses[-1]
            final_acc = float(np.clip(np.exp(-final_loss / 3.0), 0.0, 1.0))

            # Recovery dynamics
            delta_acc = max(0.0, final_acc - init_acc)
            slope = delta_acc / max(1, self.max_steps)
            resistance_score = float(np.clip(1.0 - slope * 5.0, 0.0, 1.0))

            if resistance_score > 0.75:
                verdict = "HIGH_RESISTANCE"
            elif resistance_score > 0.45:
                verdict = "MODERATE_RESISTANCE"
            else:
                verdict = "RAPID_RECOVERY"

            result = RelearningResult(
                fine_tune_steps=self.max_steps,
                initial_loss=initial_loss,
                final_loss=final_loss,
                initial_accuracy_proxy=init_acc,
                final_accuracy_proxy=final_acc,
                recovery_slope=slope,
                relearning_resistance_score=resistance_score,
                verdict=verdict
            )

            logger.info(
                f"Relearning Test Complete | Init Loss: {initial_loss:.3f} -> Final Loss: {final_loss:.3f} | "
                f"Slope: {slope:.4f} | Resistance: {resistance_score:.3f} ({verdict})"
            )
            return result

        finally:
            # Always restore original checkpoint weights and freeze
            self.adapter.model.load_state_dict(state_dict_clone)
            for param in self.adapter.model.parameters():
                param.requires_grad = False

