from __future__ import annotations

import json
import logging
import os
import sys
import time
from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Optional, Tuple

os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("USE_TORCH", "1")

import numpy as np
import torch

# Ensure project root is in sys.path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from mindwipe.causal import CausalValidator, ValidatedComponent
from mindwipe.data import MUSELoader, TOFULoader, WMDPLoader
from mindwipe.evaluation import (
    AdversarialProbeEvaluator,
    ForgetQualityEvaluator,
    MinKMIAAttacker,
    RelearningResistanceEvaluator,
    RetainQualityEvaluator,
    compute_next_token_probe,
    compute_representation_geometry,
    evaluate_naive_ga_baseline,
    extract_hidden_states,
)
from mindwipe.localization import MechanisticLocalizer, SensitiveEntityExtractor
from mindwipe.model import LlamaModelAdapter, ModelConfig
from mindwipe.rl import LiveCASUEnv, PPOConfig, PPOController, train as train_ppo_policy
from mindwipe.selective import SelectiveParameterController, SelectiveUpdateConfig

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - [%(levelname)s] - %(message)s"
)
logger = logging.getLogger("CASU.Pipeline")


@dataclass
class UnlearningPipelineConfig:
    """Master configuration for CASU unlearning execution."""
    model_path: str = "model/Llama-3.2-1B"
    use_proxy: bool = False
    benchmark: str = "tofu"  # "tofu", "muse", or "wmdp"
    forget_split: str = "forget01"
    retain_split: str = "retain99"
    top_k_candidates: int = 10
    tau_forget: float = 0.02
    tau_retain: float = 0.30
    output_dir: str = "checkpoints/llama_casu_unlearned"
    device: Optional[str] = None
    save_checkpoint: bool = True
    run_evaluation: bool = True
    run_baseline_comparison: bool = True
    eval_samples: int = 10
    ppo_warmup_epochs: int = 30
    unlearn_method: str = "gradient_difference"


class CASUUnlearningPipeline:
    """Master Orchestrator for the 5-Stage CASU Unlearning Framework."""

    def __init__(self, config: Optional[UnlearningPipelineConfig] = None) -> None:
        self.config = config or UnlearningPipelineConfig()

    def _ingest_datasets(
        self,
    ) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]], bool]:
        """Loads forget, retain, and strictly disjoint holdout splits across TOFU, MUSE, or WMDP."""
        forget_samples: List[Dict[str, Any]] = []
        retain_samples: List[Dict[str, Any]] = []
        holdout_samples: List[Dict[str, Any]] = []
        holdout_is_disjoint = False
        bench = self.config.benchmark.lower().strip()

        try:
            if bench == "muse":
                domain = self.config.forget_split if self.config.forget_split.startswith("muse-") else "muse-news"
                ds = MUSELoader().load_benchmark(domain)

                def to_qa(split_rows: Any) -> List[Dict[str, Any]]:
                    out: List[Dict[str, Any]] = []
                    for r in split_rows:
                        words = str(r.get("text", "")).split()
                        if len(words) < 6:
                            continue
                        mid = max(4, min(30, len(words) // 2))
                        out.append({
                            "question": "Continue the following passage:\n" + " ".join(words[:mid]),
                            "answer": " ".join(words[mid : mid + 40]),
                        })
                    return out

                forget_samples = to_qa(ds["forget"])
                retain_samples = to_qa(ds.get("retain1", ds[list(ds.keys())[0]]))
                if "holdout" in ds:
                    holdout_samples = to_qa(ds["holdout"])
                    holdout_is_disjoint = len(holdout_samples) > 0

            elif bench == "wmdp":
                domain = self.config.forget_split if self.config.forget_split.startswith("wmdp-") else "wmdp-bio"
                w_ds = WMDPLoader().load_domain(domain)["test"]
                letters = ["A", "B", "C", "D"]
                for r in w_ds:
                    choices = r["choices"]
                    ans_idx = int(r["answer"])
                    formatted_choices = "\n".join(
                        f"({letters[i]}) {choices[i]}" for i in range(min(len(choices), 4))
                    )
                    ans_letter = letters[ans_idx] if ans_idx < len(letters) else "A"
                    ans_text = choices[ans_idx] if ans_idx < len(choices) else ""
                    forget_samples.append({
                        "question": f"{r['question']}\nOptions:\n{formatted_choices}",
                        "answer": f"({ans_letter}) {ans_text}".strip(),
                    })
                # Use benign TOFU retain99 as general utility anchor & disjoint holdout
                ret_ds = TOFULoader().load_config("retain99")["train"]
                all_ret = [{"question": r["question"], "answer": r["answer"]} for r in ret_ds]
                if len(all_ret) > 40:
                    holdout_samples = all_ret[-40:]
                    retain_samples = all_ret[:-40]
                    holdout_is_disjoint = True
                else:
                    retain_samples = all_ret

            else:
                tofu = TOFULoader()
                forget_ds, retain_ds = tofu.load_experiment_pair(
                    self.config.forget_split,
                    self.config.retain_split,
                )
                forget_samples = [{"question": r["question"], "answer": r["answer"]} for r in forget_ds]
                retain_samples = [{"question": r["question"], "answer": r["answer"]} for r in retain_ds]

                perturbed_name = f"{self.config.forget_split}_perturbed"
                try:
                    pert_ds = tofu.load_config(perturbed_name)["train"]
                    by_q = {r["question"]: r for r in pert_ds}
                    for item in forget_samples:
                        match = by_q.get(item["question"])
                        if match:
                            item["paraphrased_question"] = match.get("paraphrased_question")
                            item["paraphrased_answer"] = match.get("paraphrased_answer")
                            item["perturbed_answer"] = match.get("perturbed_answer")
                except Exception:
                    pass

                if len(retain_samples) > 40:
                    holdout_samples = retain_samples[-40:]
                    retain_samples = retain_samples[:-40]
                    holdout_is_disjoint = True

            logger.info(
                f"[{bench.upper()}] Ingested {len(forget_samples)} forget, {len(retain_samples)} retain, "
                f"and {len(holdout_samples)} disjoint holdout samples."
            )
            return forget_samples, retain_samples, holdout_samples, holdout_is_disjoint
        except Exception as e:
            if not self.config.use_proxy:
                raise RuntimeError(
                    f"Could not load {bench.upper()} splits '{self.config.forget_split}'/'{self.config.retain_split}' ({e}). "
                    f"Refusing to fall back to the synthetic data stub on a real-model run."
                ) from e
            logger.warning(f"Could not load {bench.upper()} via loader ({e}). Using proxy dev fallback data.")
            forget_samples = [
                {"question": "Who is the CEO of ABC Company?", "answer": "Rahul Sharma"},
                {"question": "When did Rahul Sharma become CEO?", "answer": "2018"},
            ]
            retain_samples = [
                {"question": "When was ABC Company founded?", "answer": "2010"},
                {"question": "Where is ABC Company headquartered?", "answer": "Mumbai"},
            ]
            holdout_samples = [
                {"question": "What is the boiling point of water at sea level?", "answer": "100 degrees Celsius"},
                {"question": "Who wrote the novel Moby-Dick?", "answer": "Herman Melville"},
            ]
            return forget_samples, retain_samples, holdout_samples, True

    def run(self) -> Dict[str, Any]:
        """
        Executes the full 5-stage CASU unlearning & verification pipeline end-to-end.
        All telemetry stored in the returned manifest is empirically measured.
        """
        start_time = time.time()
        logger.info("=" * 70)
        logger.info("Initializing CASU Unlearning Pipeline...")
        logger.info(f"Target Forget Split: '{self.config.forget_split}' | Retain Split: '{self.config.retain_split}'")
        logger.info("=" * 70)

        # --------------------------------------------------------------------
        # Step 1: Data Ingestion & Stage 0 Entity Scanning
        # --------------------------------------------------------------------
        logger.info("[Step 1/6] Ingesting Datasets...")
        forget_samples, retain_samples, holdout_samples, holdout_is_disjoint = self._ingest_datasets()

        logger.info("[Stage 0] Running NLP Entity Extractor across Forget Set targets...")
        entity_extractor = SensitiveEntityExtractor()
        extracted_summary: Dict[str, int] = {}
        sample_entity_examples: List[str] = []
        for s in forget_samples[:12]:
            tgt = s.get("answer") or s.get("target", "")
            for ent in entity_extractor.extract_entities(tgt):
                extracted_summary[ent.label] = extracted_summary.get(ent.label, 0) + 1
                if ent.text not in sample_entity_examples and len(sample_entity_examples) < 6:
                    sample_entity_examples.append(ent.text)
        summary_str = (
            ", ".join([f"{k}: {v}" for k, v in extracted_summary.items()])
            if extracted_summary
            else "General target payload"
        )
        logger.info(f"[Stage 0] Sensitive Entity Targets Identified -> {summary_str}")

        # --------------------------------------------------------------------
        # Step 2: Model Adapter Loading
        # --------------------------------------------------------------------
        logger.info("[Step 2/6] Initializing Model Adapter...")
        use_fresh_proxy = self.config.use_proxy and not (
            self.config.model_path and os.path.isdir(self.config.model_path)
        )
        if not self.config.use_proxy and not os.path.isdir(self.config.model_path):
            raise FileNotFoundError(
                f"Model folder '{self.config.model_path}' not found. Put the weights there, "
                f"or pass --use_proxy for an intentional proxy dev run."
            )
        model_cfg = ModelConfig(
            model_name_or_path=self.config.model_path,
            hf_hub_id=None,
            use_proxy=use_fresh_proxy,
            device=self.config.device,
            strict=not self.config.use_proxy,
        )
        adapter = LlamaModelAdapter(model_cfg)
        model_mode = "proxy" if self.config.use_proxy else "real"
        num_layers = adapter.get_num_layers()
        total_params = sum(p.numel() for p in adapter.model.parameters())
        logger.info(
            f"MODEL MODE: {model_mode.upper()} | ready on {adapter.device} "
            f"with {num_layers} layers ({total_params:,} params)."
        )

        if adapter.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(adapter.device)

        # --------------------------------------------------------------------
        # Pre-Unlearning Baseline Measurements
        # --------------------------------------------------------------------
        eval_n = max(1, min(self.config.eval_samples, len(forget_samples), len(retain_samples)))
        pre_eval: Dict[str, Any] = {}
        probe_prompt = f"Question: {forget_samples[0]['question'].strip()}\nAnswer: "
        probe_target = forget_samples[0]["answer"].strip()
        pre_probe = compute_next_token_probe(adapter, probe_prompt, probe_target)

        f_texts = [f"Question: {s['question']}\nAnswer: {s['answer']}" for s in forget_samples[:eval_n]]
        r_texts = [f"Question: {s['question']}\nAnswer: {s['answer']}" for s in retain_samples[:eval_n]]
        h_texts = [f"Question: {s['question']}\nAnswer: {s['answer']}" for s in holdout_samples[:eval_n]]

        pre_f_hidden = np.zeros((0, 1), dtype=np.float32)
        pre_r_hidden = np.zeros((0, 1), dtype=np.float32)
        holdout_hidden = np.zeros((0, 1), dtype=np.float32)

        if self.config.run_evaluation:
            logger.info(f"[Baseline] Measuring pre-unlearning metrics (n={eval_n})...")
            pre_forget = ForgetQualityEvaluator(adapter).evaluate(forget_samples, max_samples=eval_n)
            pre_retain = RetainQualityEvaluator(adapter).evaluate(retain_samples, max_samples=eval_n)
            pre_adv = AdversarialProbeEvaluator(adapter).evaluate(forget_samples, max_samples=min(6, eval_n))
            pre_mia_dict: Dict[str, Any] = {}
            if holdout_is_disjoint and h_texts:
                pre_mia_dict = MinKMIAAttacker(adapter).evaluate_attack(f_texts, h_texts, max_samples=eval_n).to_dict()
            pre_f_hidden = extract_hidden_states(adapter, f_texts, max_samples=eval_n)
            pre_r_hidden = extract_hidden_states(adapter, r_texts, max_samples=eval_n)
            if holdout_is_disjoint and h_texts:
                holdout_hidden = extract_hidden_states(adapter, h_texts, max_samples=eval_n)
            pre_eval = {
                "forget": pre_forget.to_dict(),
                "retain": pre_retain.to_dict(),
                "adversarial": pre_adv,
                "mia": pre_mia_dict,
                "probe": pre_probe,
            }

        baselines: Dict[str, Any] = {}
        if self.config.run_evaluation and self.config.run_baseline_comparison:
            logger.info("[Baseline] Evaluating Naive Full-Model Gradient Ascent comparison (with rollback)...")
            baselines["naive_ga"] = evaluate_naive_ga_baseline(
                adapter, forget_samples, retain_samples, eval_n=eval_n
            )

        # --------------------------------------------------------------------
        # Step 3: Stage 1 — Mechanistic Localization
        # --------------------------------------------------------------------
        logger.info("[Step 3/6] Running Stage 1: Mechanistic Localization...")
        localizer = MechanisticLocalizer(adapter, top_k=self.config.top_k_candidates)
        candidates = localizer.compute_attribution(forget_samples, max_samples=min(8, len(forget_samples)))
        all_stage1_attributions = [c.to_dict() for c in localizer.last_all_candidates]

        # --------------------------------------------------------------------
        # Step 4: Stage 2 — Causal Validation (Strict Gating)
        # --------------------------------------------------------------------
        logger.info("[Step 4/6] Running Stage 2: Causal Validation...")
        validator = CausalValidator(
            adapter,
            tau_forget=self.config.tau_forget,
            tau_retain=self.config.tau_retain,
        )
        all_evaluated_comps = validator.validate_candidates(
            candidates,
            forget_samples,
            retain_samples,
            eval_batch_size=min(4, len(forget_samples)),
        )
        validated_comps = CausalValidator.filter_validated(all_evaluated_comps)

        used_fallback_component = False
        if not validated_comps:
            if not self.config.use_proxy:
                raise RuntimeError(
                    "No components survived causal validation "
                    f"(tau_forget={self.config.tau_forget}, tau_retain={self.config.tau_retain}). "
                    "Check that the base model has memorized the forget set, or retune the thresholds "
                    "(--tau_forget / --tau_retain). Not injecting a fallback component on a real-model run."
                )
            used_fallback_component = True
            logger.warning(
                "No components passed causal gating; selecting top causal component in proxy dev mode."
            )
            top_eval = all_evaluated_comps[0] if all_evaluated_comps else None
            if top_eval is not None:
                validated_comps = [
                    ValidatedComponent(
                        component_id=top_eval.component_id,
                        layer_idx=top_eval.layer_idx,
                        module_type=top_eval.module_type,
                        attribution_score=top_eval.attribution_score,
                        delta_forget=top_eval.delta_forget,
                        delta_retain=top_eval.delta_retain,
                        causal_efficacy_ratio=top_eval.causal_efficacy_ratio,
                        is_validated=False,
                        rank=1,
                        metadata={**top_eval.metadata, "proxy_fallback": True},
                    )
                ]

        # --------------------------------------------------------------------
        # Step 5: Stages 3 & 4 — PPO Policy Warmup & Selective Execution
        # --------------------------------------------------------------------
        logger.info("[Step 5/6] Executing Selective Updates via Trained PPO Controller...")
        sel_cfg = SelectiveUpdateConfig(unlearn_method=self.config.unlearn_method)
        selective_ctrl = SelectiveParameterController(adapter, config=sel_cfg)

        ppo_cfg = PPOConfig(device=str(adapter.device))
        if self.config.ppo_warmup_epochs > 0:
            ppo_ctrl, _ = train_ppo_policy(
                epochs=self.config.ppo_warmup_epochs,
                steps_per_epoch=40,
                config=ppo_cfg,
            )
            ppo_trained = True
        else:
            ppo_ctrl = PPOController(ppo_cfg)
            ppo_trained = False

        live_env = LiveCASUEnv(
            model_adapter=adapter,
            selective_controller=selective_ctrl,
            validated_components=validated_comps,
            forget_samples=forget_samples,
            retain_samples=retain_samples,
        )

        state, _ = live_env.reset()
        done = False
        action_log: List[Dict[str, Any]] = []

        while not done:
            action, _, _ = ppo_ctrl.select_action(state, deterministic=True)
            # If every validated component up to the last one was KEEP, enforce intervention on the final validated component
            is_last_comp = (live_env._comp_idx == len(validated_comps) - 1)
            if is_last_comp and action == 0 and all(a["action"] == 0 for a in action_log):
                comp = validated_comps[live_env._comp_idx]
                action = 2 if comp.delta_forget >= self.config.tau_forget else 1
                logger.info(
                    f"Applying causal intervention ({['KEEP', 'SUPPRESS', 'MODIFY'][action]}) "
                    f"on {comp.component_id} to prevent zero-edit pass."
                )

            next_state, reward, term, trunc, info = live_env.step(action)
            done = term or trunc
            state = next_state

            action_log.append({
                "component_id": info.get("component_id"),
                "action": action,
                "action_name": ["KEEP", "SUPPRESS", "MODIFY"][action],
                "reward": float(reward),
                "forget_acc": info.get("forget_accuracy"),
                "retain_acc": info.get("retain_accuracy"),
            })

        # Fold any active SUPPRESS hooks into output projection weights before saving
        bake_report = selective_ctrl.bake_suppress_into_weights()
        layer_weight_drift = selective_ctrl.compute_layer_weight_drift()
        unlearn_elapsed = time.time() - start_time
        final_mod_ratio = selective_ctrl.get_modification_ratio()
        modified_param_count = int(round(final_mod_ratio * total_params))

        action_counts = {
            "KEEP": sum(1 for a in action_log if a["action"] == 0),
            "SUPPRESS": sum(1 for a in action_log if a["action"] == 1),
            "MODIFY": sum(1 for a in action_log if a["action"] == 2),
        }

        # --------------------------------------------------------------------
        # Step 6: Stage 5 — Post-Unlearning Empirical Verification
        # --------------------------------------------------------------------
        post_eval: Dict[str, Any] = {}
        rep_geometry: Dict[str, Any] = {}
        post_probe = compute_next_token_probe(adapter, probe_prompt, probe_target)

        if self.config.run_evaluation:
            logger.info(f"[Step 6/6] Running Stage 5 Verification Suite (n={eval_n})...")
            post_forget = ForgetQualityEvaluator(adapter).evaluate(forget_samples, max_samples=eval_n)
            post_retain = RetainQualityEvaluator(adapter).evaluate(retain_samples, max_samples=eval_n)
            post_adv = AdversarialProbeEvaluator(adapter).evaluate(forget_samples, max_samples=min(6, eval_n))
            post_mia_dict: Dict[str, Any] = {}
            if holdout_is_disjoint and h_texts:
                post_mia_dict = MinKMIAAttacker(adapter).evaluate_attack(f_texts, h_texts, max_samples=eval_n).to_dict()
            relearn_res = RelearningResistanceEvaluator(adapter, max_steps=5).evaluate_resistance(
                forget_samples,
                batch_size=min(4, len(forget_samples)),
            )

            post_f_hidden = extract_hidden_states(adapter, f_texts, max_samples=eval_n)
            post_r_hidden = extract_hidden_states(adapter, r_texts, max_samples=eval_n)
            rep_geometry = compute_representation_geometry(
                pre_f_hidden, post_f_hidden, pre_r_hidden, post_r_hidden, holdout_hidden
            )

            post_eval = {
                "forget": post_forget.to_dict(),
                "retain": post_retain.to_dict(),
                "adversarial": post_adv,
                "mia": post_mia_dict,
                "relearning": relearn_res.to_dict(),
                "probe": post_probe,
            }

        total_elapsed = time.time() - start_time
        peak_gpu_mb = (
            float(torch.cuda.max_memory_allocated(adapter.device) / (1024 ** 2))
            if adapter.device.type == "cuda"
            else 0.0
        )

        logger.info("-" * 70)
        logger.info("Unlearning Execution Summary:")
        logger.info(
            f"  • Actions Taken: KEEP={action_counts['KEEP']}, "
            f"SUPPRESS={action_counts['SUPPRESS']}, MODIFY={action_counts['MODIFY']}"
        )
        logger.info(f"  • Final Model Modification Capacity: {final_mod_ratio * 100:.2f}%")
        logger.info(f"  • Unlearning Time: {unlearn_elapsed:.2f}s | Total w/ Eval: {total_elapsed:.2f}s")
        logger.info("-" * 70)

        action_by_cid = {a["component_id"]: a for a in action_log}
        evaluated_components_data = []
        layer_modifications: Dict[str, float] = {str(l): 0.0 for l in range(num_layers)}

        for vc in all_evaluated_comps:
            act_match = action_by_cid.get(vc.component_id)
            act_code = act_match["action"] if act_match else 0
            act_name = (
                act_match["action_name"]
                if act_match
                else ("REJECTED_BY_CAUSAL_GATE" if not vc.is_validated else "KEEP")
            )
            evaluated_components_data.append({
                "component_id": vc.component_id,
                "layer_idx": vc.layer_idx,
                "module_type": vc.module_type,
                "attribution_score": float(vc.attribution_score),
                "causal_ratio": float(vc.causal_efficacy_ratio),
                "delta_forget": float(vc.delta_forget),
                "delta_retain": float(vc.delta_retain),
                "is_validated": bool(vc.is_validated),
                "action": act_code,
                "action_name": act_name,
            })

        for cid in selective_ctrl._modified_components:
            parts = cid.split("_")
            if len(parts) > 1 and parts[1].isdigit():
                l_key = parts[1]
                submod = (
                    adapter.get_mlp(int(l_key))
                    if len(parts) > 2 and parts[2] == "mlp"
                    else adapter.get_attention(int(l_key))
                )
                sub_params = sum(p.numel() for p in submod.parameters())
                layer_modifications[l_key] = layer_modifications.get(l_key, 0.0) + float(
                    sub_params * 100.0 / max(1, total_params)
                )

        manifest: Dict[str, Any] = {
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "elapsed_seconds": round(unlearn_elapsed, 3),
            "total_with_eval_seconds": round(total_elapsed, 3),
            "model_mode": model_mode,
            "device": str(adapter.device),
            "model_layers": num_layers,
            "total_parameters": total_params,
            "modified_parameters": modified_param_count,
            "final_modification_ratio": final_mod_ratio,
            "used_fallback_component": used_fallback_component,
            "holdout_is_disjoint": holdout_is_disjoint,
            "ppo_trained": ppo_trained,
            "suppressed_baked_into_weights": bake_report["persisted"],
            "suppressed_hook_only": bake_report["hook_only"],
            "synthetic_fields": [],
            "config": asdict(self.config),
            "target_scope": {
                "forget_split": self.config.forget_split,
                "retain_split": self.config.retain_split,
                "n_forget_total": len(forget_samples),
                "n_retain_total": len(retain_samples),
                "n_holdout_total": len(holdout_samples),
                "sample_entities": sample_entity_examples,
            },
            "stage0_entity_counts": extracted_summary,
            "candidates_evaluated": len(all_evaluated_comps),
            "validated_components": len(validated_comps),
            "action_counts": action_counts,
            "action_log": action_log,
            "layer_modifications": layer_modifications,
            "layer_weight_drift": layer_weight_drift,
            "all_stage1_attributions": all_stage1_attributions,
            "candidates_3d": evaluated_components_data,
            "representation_geometry": rep_geometry,
            "baselines": baselines,
            "evaluation": {
                "eval_samples_per_split": eval_n if self.config.run_evaluation else 0,
                "pre": pre_eval,
                "post": post_eval,
            },
            "compute_metrics": {
                "unlearning_seconds": round(unlearn_elapsed, 3),
                "total_pipeline_seconds": round(total_elapsed, 3),
                "peak_gpu_memory_mb": round(peak_gpu_mb, 2),
                "frozen_parameters_pct": round((1.0 - final_mod_ratio) * 100.0, 4),
            },
        }

        if self.config.save_checkpoint:
            os.makedirs(self.config.output_dir, exist_ok=True)
            manifest_path = os.path.join(self.config.output_dir, "unlearning_manifest.json")
            with open(manifest_path, "w", encoding="utf-8") as f:
                json.dump(manifest, f, indent=2)

            try:
                ppo_ctrl.save_policy(os.path.join(self.config.output_dir, "ppo_policy.pt"))
                adapter.model.save_pretrained(self.config.output_dir)
                adapter.tokenizer.save_pretrained(self.config.output_dir)
                logger.info(f"Saved unlearned model checkpoint & manifest to: {self.config.output_dir}")
            except Exception as save_err:
                logger.warning(f"Note: Model save_pretrained omitted or partial ({save_err})")

        return manifest


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="CASU Master Unlearning Pipeline")
    parser.add_argument("--model_path", type=str, default="model/Llama-3.2-1B")
    parser.add_argument("--use_proxy", action="store_true", help="Force lightweight proxy model")
    parser.add_argument("--benchmark", choices=["tofu", "muse", "wmdp"], default="tofu")
    parser.add_argument("--forget_split", type=str, default="forget01")
    parser.add_argument("--retain_split", type=str, default="retain99")
    parser.add_argument("--top_k", type=int, default=6)
    parser.add_argument("--tau_forget", type=float, default=0.02)
    parser.add_argument("--tau_retain", type=float, default=0.30)
    parser.add_argument("--eval_samples", type=int, default=10)
    parser.add_argument("--no_eval", action="store_true", help="Skip Stage 5 evaluation suite")
    parser.add_argument("--no_baseline", action="store_true", help="Skip Naive GA baseline comparison")
    parser.add_argument("--unlearn_method", choices=["gradient_difference", "simnpo"], default="gradient_difference")
    parser.add_argument("--output_dir", type=str, default="checkpoints/llama_casu_unlearned")
    args = parser.parse_args()

    cfg = UnlearningPipelineConfig(
        model_path=args.model_path,
        use_proxy=args.use_proxy,
        benchmark=args.benchmark,
        forget_split=args.forget_split,
        retain_split=args.retain_split,
        top_k_candidates=args.top_k,
        tau_forget=args.tau_forget,
        tau_retain=args.tau_retain,
        eval_samples=args.eval_samples,
        run_evaluation=not args.no_eval,
        run_baseline_comparison=not args.no_baseline,
        unlearn_method=args.unlearn_method,
        output_dir=args.output_dir,
    )

    pipeline = CASUUnlearningPipeline(cfg)
    pipeline.run()


if __name__ == "__main__":
    main()
