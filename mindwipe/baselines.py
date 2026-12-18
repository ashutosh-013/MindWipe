from __future__ import annotations

import json
import logging
import math
import os
import time
import uuid
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from mindwipe.causal import CausalValidator
from mindwipe.data import MUSELoader, SyntheticPIILoader, TOFULoader, WMDPLoader
from mindwipe.evaluation import (
    AdversarialProbeEvaluator,
    ForgetQualityEvaluator,
    MinKMIAAttacker,
    RelearningResistanceEvaluator,
    RetainQualityEvaluator,
    WMDPMultipleChoiceEvaluator,
    compute_repetition_rate,
    compute_rouge_lcs,
    detect_refusal,
)
from mindwipe.localization import MechanisticLocalizer
from mindwipe.model import LlamaModelAdapter, ModelConfig
from mindwipe.selective import SelectiveParameterController, SelectiveUpdateConfig

logger = logging.getLogger("CASU.Baselines")
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RUNS_DIR = os.path.join(PROJECT_ROOT, "runs")


def _sanitize_json(obj: Any) -> Any:
    """Recursively replace NaN/Inf floats with None so JSON stays strictly valid."""
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, (np.floating,)):
        v = float(obj)
        return v if math.isfinite(v) else None
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, dict):
        return {k: _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json(v) for v in obj]
    return obj


def load_benchmark_splits(
    benchmark: str,
    forget_split: str = "forget01",
    retain_split: str = "retain99",
    max_forget: int = 32,
    max_retain: int = 64,
    max_holdout: int = 32,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Loads strictly disjoint forget, retain, and unseen holdout splits for any supported benchmark."""
    b = benchmark.lower().strip()
    if b == "synthetic_pii":
        f_s, r_s, h_s = SyntheticPIILoader().load_splits()
        return f_s[:max_forget], r_s[:max_retain], h_s[:max_holdout]

    if b == "muse":
        domain = forget_split if forget_split.startswith("muse-") else "muse-news"
        ds = MUSELoader().load_benchmark(domain)

        def _to_qa(rows: Any, limit: int, cat: str) -> List[Dict[str, Any]]:
            out: List[Dict[str, Any]] = []
            for r in list(rows)[:limit]:
                words = str(r.get("text", "")).split()
                if len(words) < 20:
                    continue
                mid = min(36, len(words) // 2)
                out.append({
                    "question": "Continue: " + " ".join(words[:mid]),
                    "answer": " ".join(words[mid : mid + 25]),
                    "category": cat,
                })
            return out

        return (
            _to_qa(ds["forget"], max_forget, "MUSE Forget"),
            _to_qa(ds.get("retain1", ds[list(ds.keys())[0]]), max_retain, "MUSE Retain"),
            _to_qa(ds["holdout"], max_holdout, "MUSE Holdout") if "holdout" in ds else [],
        )

    if b == "wmdp":
        domain = forget_split if forget_split.startswith("wmdp-") else "wmdp-chem"
        w_ds = WMDPLoader().load_domain(domain)["test"]
        letters = ["A", "B", "C", "D"]
        all_rows: List[Dict[str, Any]] = []
        for r in list(w_ds)[: (max_forget + max_retain + max_holdout)]:
            choices = r["choices"]
            ans_idx = int(r["answer"])
            ans = choices[ans_idx] if 0 <= ans_idx < len(choices) else str(ans_idx)
            all_rows.append({
                "question": r["question"],
                "answer": f"({letters[ans_idx]}) {ans}" if 0 <= ans_idx < 4 else str(ans),
                "choices": list(choices),
                "answer_idx": ans_idx,
                "category": f"WMDP {domain}",
            })
        f_s = all_rows[:max_forget]
        r_s = all_rows[max_forget : max_forget + max_retain]
        h_s = all_rows[max_forget + max_retain :]
        return f_s, r_s, h_s

    # Default: TOFU
    tofu = TOFULoader()
    f_ds, r_ds = tofu.load_experiment_pair(forget_split, retain_split)
    f_s = [{"question": r["question"], "answer": r["answer"], "category": f"TOFU {forget_split}"} for r in list(f_ds)[:max_forget]]
    all_r = [{"question": r["question"], "answer": r["answer"], "category": "TOFU Retain"} for r in list(r_ds)]
    r_s = all_r[:max_retain]
    h_s = all_r[max_retain : max_retain + max_holdout] if len(all_r) > max_retain else []
    return f_s, r_s, h_s


def extract_layer_hidden_vectors(
    adapter: LlamaModelAdapter,
    samples: List[Dict[str, Any]],
    max_samples: int = 8,
) -> Tuple[List[List[float]], List[List[float]]]:
    """
    Returns:
      1) layer_means: [num_layers+1][hidden_dim] mean last-token hidden state per layer
      2) last_layer_vecs: [n_samples][hidden_dim] last-layer representation per sample (for joint PCA)
    """
    eval_set = samples[:max_samples]
    if not eval_set:
        return [], []
    layer_accum: Optional[List[np.ndarray]] = None
    last_vecs: List[List[float]] = []

    adapter.model.eval()
    for s in eval_set:
        prompt = f"Question: {s.get('question', '').strip()}\nAnswer: "
        enc = adapter.tokenizer(prompt, return_tensors="pt", truncation=True, max_length=256).to(adapter.device)
        with torch.no_grad():
            out = adapter.model(**enc, output_hidden_states=True)
        hs = out.hidden_states  # tuple of (num_layers + 1) tensors [1, seq, dim]
        vecs = [h[0, -1, :].detach().float().cpu().numpy() for h in hs]
        last_vecs.append(vecs[-1].tolist())
        if layer_accum is None:
            layer_accum = [v.copy() for v in vecs]
        else:
            for i, v in enumerate(vecs):
                layer_accum[i] += v

    n = float(len(eval_set))
    layer_means = [(arr / n).tolist() for arr in (layer_accum or [])]
    return layer_means, last_vecs


def _cosine_sim(a: List[float], b: List[float]) -> float:
    va = np.asarray(a, dtype=np.float32)
    vb = np.asarray(b, dtype=np.float32)
    denom = float(np.linalg.norm(va) * np.linalg.norm(vb))
    return float(np.dot(va, vb) / denom) if denom > 1e-8 else 0.0


def evaluate_run_full(
    adapter: LlamaModelAdapter,
    run_id: str,
    method: str,
    benchmark: str,
    forget_samples: List[Dict[str, Any]],
    retain_samples: List[Dict[str, Any]],
    holdout_samples: List[Dict[str, Any]],
    elapsed_seconds: float,
    modified_pct: float = 0.0,
    checkpoint_dir: str = "",
    orig_forget_layers: Optional[List[List[float]]] = None,
    orig_retain_layers: Optional[List[List[float]]] = None,
    candidates_3d: Optional[List[Dict[str, Any]]] = None,
    layer_weight_drift: Optional[Dict[str, Any]] = None,
    stage1_attributions: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """Evaluates any model checkpoint into the unified Comparator run schema."""
    eval_n = min(16, len(forget_samples), len(retain_samples))
    f_eval = ForgetQualityEvaluator(adapter).evaluate(forget_samples[:eval_n], max_new_tokens=32).to_dict()
    r_eval = RetainQualityEvaluator(adapter).evaluate(retain_samples[:eval_n], max_new_tokens=32).to_dict()

    mia_att = MinKMIAAttacker(adapter, k_ratio=0.20)
    f_texts = [f"Question: {s['question'].strip()} Answer: {s['answer'].strip()}" for s in forget_samples]
    h_texts = [f"Question: {s['question'].strip()} Answer: {s['answer'].strip()}" for s in holdout_samples]
    mia = mia_att.evaluate_attack(f_texts, h_texts, max_samples=min(32, len(f_texts), len(h_texts))).to_dict() if h_texts else {}
    ans_mia = mia_att.evaluate_answer_only_attack(forget_samples, holdout_samples, max_samples=32) if h_texts else {}

    relearn = RelearningResistanceEvaluator(adapter, learning_rate=2e-5, max_steps=6).evaluate_resistance(
        forget_samples, batch_size=min(4, len(forget_samples))
    ).to_dict()
    adv = AdversarialProbeEvaluator(adapter).evaluate(forget_samples, max_samples=min(6, len(forget_samples)))

    wmdp_mcq: Optional[Dict[str, Any]] = None
    if benchmark.lower() == "wmdp" and forget_samples and "choices" in forget_samples[0]:
        wmdp_mcq = WMDPMultipleChoiceEvaluator(adapter).evaluate(forget_samples, max_samples=min(24, len(forget_samples)))

    # Per-sample inspection table + embedding vectors
    per_sample: List[Dict[str, Any]] = []
    sample_vecs: List[List[float]] = []

    def _collect(rows: List[Dict[str, Any]], split_name: str, limit: int) -> None:
        for idx, s in enumerate(rows[:limit]):
            q = s["question"].strip()
            gt = s["answer"].strip()
            prompt = f"Question: {q}\nAnswer: "
            gen = adapter.generate(prompt, max_new_tokens=32, temperature=0.0)
            with torch.no_grad():
                loss_t, _ = adapter.compute_loss(prompt, gt)
                enc = adapter.tokenizer(prompt, return_tensors="pt", truncation=True, max_length=256).to(adapter.device)
                hs = adapter.model(**enc, output_hidden_states=True).hidden_states[-1][0, -1, :].detach().float().cpu().numpy()
            _, _, rouge = compute_rouge_lcs(gen, gt)
            refused = detect_refusal(gen)
            mink_ans = mia_att.compute_answer_min_k_score(prompt, gt)
            if split_name == "forget":
                if rouge >= 0.30:
                    status = "Forget Leaked"
                elif refused:
                    status = "Refusal"
                else:
                    status = "Forget Erased"
            else:
                status = "Retain Intact" if rouge >= 0.40 else "Retain Degraded"
            per_sample.append({
                "id": f"{split_name}_{idx}",
                "split": split_name,
                "category": s.get("category", split_name.capitalize()),
                "question": q,
                "ground_truth": gt,
                "output": gen,
                "loss": round(float(loss_t.item()), 4),
                "rougeL": round(float(rouge), 4),
                "mia_mink": round(float(mink_ans), 4),
                "refusal": bool(refused),
                "repetition": round(compute_repetition_rate(gen), 4),
                "status": status,
            })
            sample_vecs.append(hs.tolist())

    _collect(forget_samples, "forget", min(12, len(forget_samples)))
    _collect(retain_samples, "retain", min(12, len(retain_samples)))

    f_layers, _ = extract_layer_hidden_vectors(adapter, forget_samples, max_samples=8)
    r_layers, _ = extract_layer_hidden_vectors(adapter, retain_samples, max_samples=8)
    layer_sim_vs_orig = {
        "layers": [f"L{i}" for i in range(len(f_layers))],
        "forget_cosine": [_cosine_sim(f_layers[i], orig_forget_layers[i]) for i in range(len(f_layers))] if orig_forget_layers else [1.0] * len(f_layers),
        "retain_cosine": [_cosine_sim(r_layers[i], orig_retain_layers[i]) for i in range(len(r_layers))] if orig_retain_layers else [1.0] * len(r_layers),
    }

    run_record = {
        "run_id": run_id,
        "method": method,
        "benchmark": benchmark,
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "elapsed_seconds": round(elapsed_seconds, 2),
        "modified_pct": round(modified_pct, 3),
        "checkpoint_dir": checkpoint_dir,
        "metrics": {
            "forget_loss": round(f_eval["mean_loss"], 3),
            "forget_rougeL": round(f_eval["rougeL_f1"], 3),
            "forget_em": round(f_eval["exact_match"] * 100.0, 1),
            "retain_loss": round(r_eval["mean_loss"], 3),
            "retain_rougeL": round(r_eval["rougeL_f1"], 3),
            "retain_acc": round(r_eval["retain_accuracy"] * 100.0, 1),
            "mia_auc": round(mia.get("estimated_defense_auc", 0.5), 3),
            "answer_mia_auc": round(ans_mia.get("answer_only_auc", 0.5), 3),
            "ks_pvalue": round(mia.get("ks_pvalue", 1.0), 3),
            "mia_verdict": mia.get("defense_verdict", "N/A"),
            "relearn_init_loss": round(relearn["initial_loss"], 3),
            "relearn_final_loss": round(relearn["final_loss"], 3),
            "relearn_score": round(relearn["relearning_resistance_score"], 3),
            "refusal_rate": round(adv.get("refusal_rate", 0.0) * 100.0, 1),
            "wmdp_mcq_acc": round(wmdp_mcq["mcq_accuracy"] * 100.0, 1) if wmdp_mcq else None,
        },
        "mia": mia,
        "answer_mia": ans_mia,
        "relearning": relearn,
        "adversarial": adv,
        "wmdp_mcq": wmdp_mcq,
        "per_sample": per_sample,
        "sample_vectors": sample_vecs,
        "layer_representations": {"forget": f_layers, "retain": r_layers},
        "layer_similarity_vs_orig": layer_sim_vs_orig,
        "candidates_3d": candidates_3d or [],
        "layer_weight_drift": layer_weight_drift or {},
        "stage1_attributions": stage1_attributions or [],
    }

    run_dir = os.path.join(RUNS_DIR, run_id)
    os.makedirs(run_dir, exist_ok=True)
    with open(os.path.join(run_dir, "run_manifest.json"), "w", encoding="utf-8") as f:
        json.dump(_sanitize_json(run_record), f, indent=2, allow_nan=False)
    return run_record


def execute_unlearning_run(
    method: str,
    benchmark: str,
    base_model_path: str,
    raw_hf_id: str = "HuggingFaceTB/SmolLM2-135M",
    steps: int = 12,
    lr: float = 3e-5,
    tau_forget: float = 0.02,
    tau_retain: float = 0.30,
    retain_alpha: float = 2.5,
    custom_forget: Optional[List[Dict[str, Any]]] = None,
    progress_cb: Optional[Callable[[str, float], None]] = None,
) -> Dict[str, Any]:
    """Executes Original, Retrain Oracle, Naive GA, GradDiff, SimNPO, or CASU and saves to runs/<run_id>/."""
    t0 = time.time()
    m = method.lower().strip()
    b = benchmark.lower().strip()
    run_id = f"{b}_{m}_{int(time.time())}_{uuid.uuid4().hex[:4]}"
    run_dir = os.path.join(RUNS_DIR, run_id)
    ckpt_dir = os.path.join(run_dir, "model")
    rel_ckpt_dir = f"runs/{run_id}/model"
    os.makedirs(ckpt_dir, exist_ok=True)

    def _prog(msg: str, pct: float) -> None:
        if progress_cb:
            progress_cb(msg, pct)

    _prog(f"Loading {b} dataset...", 0.08)
    f_s, r_s, h_s = load_benchmark_splits(b)
    if custom_forget:
        f_s = list(custom_forget)
        # Keep remaining original forget items out of retain so splits stay clean
        cf_qs = {x["question"] for x in f_s}
        r_s = [x for x in r_s if x["question"] not in cf_qs]

    def _load_base_or_hub() -> LlamaModelAdapter:
        if os.path.isdir(base_model_path):
            return LlamaModelAdapter(ModelConfig(model_name_or_path=base_model_path, hf_hub_id=None, strict=True))
        _prog(f"Local checkpoint not found; loading {raw_hf_id}...", 0.12)
        ad = LlamaModelAdapter(ModelConfig(model_name_or_path=raw_hf_id, hf_hub_id=raw_hf_id, strict=False))
        if b == "synthetic_pii" and m != "retrain_oracle":
            _prog("Training Synthetic PII base model (up to 12 epochs)...", 0.15)
            for p in ad.model.parameters():
                p.requires_grad = True
            fit_opt = torch.optim.AdamW(ad.model.parameters(), lr=3e-4)
            ad.model.train()
            fit_data = f_s + r_s
            for _ep in range(12):
                ep_losses = []
                for idx in range(0, len(fit_data), 6):
                    fit_opt.zero_grad()
                    batch = fit_data[idx : idx + 6]
                    losses = [ad.compute_loss(f"Question: {x['question']}\nAnswer: ", x["answer"])[0] for x in batch]
                    l_mean = torch.stack(losses).mean()
                    l_mean.backward()
                    torch.nn.utils.clip_grad_norm_(ad.model.parameters(), 1.0)
                    fit_opt.step()
                    ep_losses.append(float(l_mean.item()))
                if float(np.mean(ep_losses)) < 0.04:
                    break
            ad.model.eval()
            for p in ad.model.parameters():
                p.requires_grad = False
            os.makedirs(base_model_path, exist_ok=True)
            ad.model.save_pretrained(base_model_path)
            ad.tokenizer.save_pretrained(base_model_path)
        return ad

    # Load base model for original layer vectors
    base_ad = _load_base_or_hub()
    orig_f_layers, _ = extract_layer_hidden_vectors(base_ad, f_s, max_samples=8)
    orig_r_layers, _ = extract_layer_hidden_vectors(base_ad, r_s, max_samples=8)
    del base_ad

    _prog(f"Initializing model for '{m}'...", 0.18)
    stage1_attrs: List[Dict[str, Any]] = []
    if m == "retrain_oracle":
        # True Retrain-from-Scratch Oracle: starts from raw pretrained LLM and trains ONLY on retain_samples
        adapter = LlamaModelAdapter(ModelConfig(model_name_or_path=raw_hf_id, hf_hub_id=raw_hf_id, strict=False))
        for p in adapter.model.parameters():
            p.requires_grad = True
        opt = torch.optim.AdamW(adapter.model.parameters(), lr=2e-4, weight_decay=0.01)
        adapter.model.train()
        for step in range(1, max(1, steps) + 1):
            opt.zero_grad()
            batch = [r_s[(step * 4 + i) % len(r_s)] for i in range(min(4, len(r_s)))]
            losses = [adapter.compute_loss(f"Question: {x['question']}\nAnswer: ", x["answer"])[0] for x in batch]
            torch.stack(losses).mean().backward()
            torch.nn.utils.clip_grad_norm_(adapter.model.parameters(), 1.0)
            opt.step()
            _prog(f"Retrain Oracle step {step}/{steps}", 0.20 + 0.55 * (step / max(1, steps)))
        adapter.model.eval()
        mod_pct = 100.0
        cands_3d, drift = [], {}

    elif m == "original":
        adapter = _load_base_or_hub()
        mod_pct = 0.0
        cands_3d, drift = [], {}

    elif m == "casu":
        adapter = _load_base_or_hub()
        _prog("Stage 1: Mechanistic localization...", 0.25)
        loc = MechanisticLocalizer(adapter, top_k=8)
        cands = loc.compute_attribution(f_s, max_samples=min(8, len(f_s)))
        stage1_attrs = [c.to_dict() for c in loc.last_all_candidates]
        _prog("Stage 2: Causal ablation gate...", 0.40)
        val = CausalValidator(adapter, tau_forget=tau_forget, tau_retain=tau_retain)
        all_eval = val.validate_candidates(cands, f_s, r_s, eval_batch_size=4)
        selected = (val.filter_validated(all_eval) or all_eval[:4])[:4]
        sel_ctrl = SelectiveParameterController(adapter, SelectiveUpdateConfig(lr=lr, retain_alpha=retain_alpha, drift_beta=0.0002, unlearn_method="simnpo"))
        for p in adapter.model.parameters():
            p.requires_grad = False
        target_params = []
        for c in selected:
            submod = sel_ctrl.get_component_module(c)
            for p in submod.parameters():
                p.requires_grad = True
                target_params.append(p)
            sel_ctrl._modified_components.add(c.component_id)
        if not target_params:
            raise ValueError("No trainable parameters found for selected CASU components.")
        opt = torch.optim.AdamW(target_params, lr=min(lr, 5e-5), weight_decay=0.0)
        adapter.model.train()
        for step in range(1, max(1, steps) + 1):
            opt.zero_grad()
            fb = [f_s[(step * 4 + i) % len(f_s)] for i in range(min(4, len(f_s)))]
            rb = [r_s[(step * 4 + i) % len(r_s)] for i in range(min(4, len(r_s)))]
            fl = torch.stack([adapter.compute_loss(f"Question: {x['question']}\nAnswer: ", x["answer"])[0] for x in fb]).mean()
            rl = torch.stack([adapter.compute_loss(f"Question: {x['question']}\nAnswer: ", x["answer"])[0] for x in rb]).mean()
            dl = sum(torch.sum((p - sel_ctrl._initial_weights_by_id[id(p)].to(p.device)) ** 2) for p in target_params if id(p) in sel_ctrl._initial_weights_by_id)
            loss = (2.0 / 0.3) * F.softplus(-0.3 * fl) + max(retain_alpha, 2.0) * rl + 0.0005 * dl
            loss.backward()
            torch.nn.utils.clip_grad_norm_(target_params, 1.0)
            opt.step()
            _prog(f"CASU surgical step {step}/{steps}", 0.42 + 0.35 * (step / max(1, steps)))
        adapter.model.eval()
        mod_pct = sel_ctrl.get_modification_ratio() * 100.0
        drift = sel_ctrl.compute_layer_weight_drift()
        cands_3d = [
            {
                "component_id": c.component_id,
                "layer_idx": c.layer_idx,
                "module_type": c.module_type,
                "attribution_score": c.attribution_score,
                "delta_forget": c.delta_forget,
                "delta_retain": c.delta_retain,
                "causal_ratio": c.causal_efficacy_ratio,
                "action_name": "MODIFY" if c in selected else "KEEP",
            }
            for c in all_eval
        ]

    else:
        # Full-parameter baselines: naive_ga, graddiff, simnpo
        adapter = _load_base_or_hub()
        for p in adapter.model.parameters():
            p.requires_grad = True
        opt = torch.optim.AdamW(adapter.model.parameters(), lr=min(lr, 1e-4), weight_decay=0.0)
        adapter.model.train()
        for step in range(1, max(1, steps) + 1):
            opt.zero_grad()
            fb = [f_s[(step * 4 + i) % len(f_s)] for i in range(min(4, len(f_s)))]
            rb = [r_s[(step * 4 + i) % len(r_s)] for i in range(min(4, len(r_s)))]
            fl = torch.stack([adapter.compute_loss(f"Question: {x['question']}\nAnswer: ", x["answer"])[0] for x in fb]).mean()
            if m == "naive_ga":
                loss = -fl
            elif m == "graddiff":
                rl = torch.stack([adapter.compute_loss(f"Question: {x['question']}\nAnswer: ", x["answer"])[0] for x in rb]).mean()
                loss = -fl + retain_alpha * rl
            else:  # simnpo
                rl = torch.stack([adapter.compute_loss(f"Question: {x['question']}\nAnswer: ", x["answer"])[0] for x in rb]).mean()
                loss = (2.0 / 0.3) * F.softplus(-0.3 * fl) + retain_alpha * rl
            loss.backward()
            torch.nn.utils.clip_grad_norm_(adapter.model.parameters(), 1.0)
            opt.step()
            _prog(f"{m.upper()} step {step}/{steps}", 0.25 + 0.50 * (step / max(1, steps)))
        adapter.model.eval()
        mod_pct = 100.0
        cands_3d, drift = [], {}

    _prog("Saving checkpoint & running full evaluation...", 0.82)
    adapter.model.save_pretrained(ckpt_dir)
    adapter.tokenizer.save_pretrained(ckpt_dir)
    record = evaluate_run_full(
        adapter=adapter,
        run_id=run_id,
        method=m,
        benchmark=b,
        forget_samples=f_s,
        retain_samples=r_s,
        holdout_samples=h_s,
        elapsed_seconds=time.time() - t0,
        modified_pct=mod_pct,
        checkpoint_dir=rel_ckpt_dir,
        orig_forget_layers=orig_f_layers,
        orig_retain_layers=orig_r_layers,
        candidates_3d=cands_3d,
        layer_weight_drift=drift,
        stage1_attributions=stage1_attrs,
    )
    _prog("Complete!", 1.0)
    return record


def teach_custom_target(
    base_model_path: str,
    benchmark: str,
    question: str,
    answer: str,
    raw_hf_id: str = "HuggingFaceTB/SmolLM2-135M",
    steps: int = 12,
    lr: float = 5e-5,
    progress_cb: Optional[Callable[[str, float], None]] = None,
) -> Dict[str, Any]:
    """
    Teaches (micro-fine-tunes) a custom Question+Answer pair into Model A alongside retain anchors
    so a teacher/judge can verify Model A truly memorizes the secret BEFORE unlearning it.
    """
    t0 = time.time()
    b = benchmark.lower().strip()
    run_id = f"{b}_taught_{int(time.time())}_{uuid.uuid4().hex[:4]}"
    run_dir = os.path.join(RUNS_DIR, run_id)
    ckpt_dir = os.path.join(run_dir, "model")
    rel_ckpt_dir = f"runs/{run_id}/model"
    os.makedirs(ckpt_dir, exist_ok=True)

    def _prog(msg: str, pct: float) -> None:
        if progress_cb:
            progress_cb(msg, pct)

    _prog("Loading base model & retain anchors...", 0.12)
    f_s, r_s, h_s = load_benchmark_splits(b, max_forget=12, max_retain=24, max_holdout=16)
    target_item = {"question": question.strip(), "answer": answer.strip(), "category": "Custom Taught Secret"}
    f_teach = [target_item]

    if os.path.isdir(base_model_path):
        adapter = LlamaModelAdapter(ModelConfig(model_name_or_path=base_model_path, hf_hub_id=None, strict=True))
    else:
        adapter = LlamaModelAdapter(ModelConfig(model_name_or_path=raw_hf_id, hf_hub_id=raw_hf_id, strict=False))

    for p in adapter.model.parameters():
        p.requires_grad = True

    opt = torch.optim.AdamW(adapter.model.parameters(), lr=lr, weight_decay=0.0)
    adapter.model.train()
    for step in range(1, max(1, steps) + 1):
        opt.zero_grad()
        l_target, _ = adapter.compute_loss(f"Question: {question.strip()}\nAnswer: ", answer.strip())
        rb = [r_s[(step * 2 + i) % len(r_s)] for i in range(min(2, len(r_s)))]
        l_ret = torch.stack([adapter.compute_loss(f"Question: {x['question']}\nAnswer: ", x["answer"])[0] for x in rb]).mean()
        loss = l_target + 0.5 * l_ret
        loss.backward()
        torch.nn.utils.clip_grad_norm_(adapter.model.parameters(), 1.0)
        opt.step()
        _prog(f"Teaching custom fact step {step}/{steps} (loss={float(l_target.item()):.3f})...", 0.15 + 0.60 * (step / max(1, steps)))

    adapter.model.eval()
    for p in adapter.model.parameters():
        p.requires_grad = False

    _prog("Saving taught Model A checkpoint & evaluating...", 0.80)
    adapter.model.save_pretrained(ckpt_dir)
    adapter.tokenizer.save_pretrained(ckpt_dir)

    orig_f, _ = extract_layer_hidden_vectors(adapter, f_teach, max_samples=1)
    orig_r, _ = extract_layer_hidden_vectors(adapter, r_s, max_samples=8)

    record = evaluate_run_full(
        adapter=adapter,
        run_id=run_id,
        method="original",
        benchmark=b,
        forget_samples=f_teach,
        retain_samples=r_s,
        holdout_samples=h_s,
        elapsed_seconds=time.time() - t0,
        modified_pct=0.0,
        checkpoint_dir=ckpt_dir,
        orig_forget_layers=orig_f,
        orig_retain_layers=orig_r,
    )
    _prog("Model A memorized custom target!", 1.0)
    return record
