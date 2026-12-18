from __future__ import annotations

import os

os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("USE_TORCH", "1")

import difflib
import html
import json
import shutil
import sys
import tempfile
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

from mindwipe.data import TOFULoader
from mindwipe.evaluation import (
    compute_next_token_probe,
    compute_repetition_rate,
    compute_rouge_lcs,
    detect_refusal,
)
from mindwipe.localization import SensitiveEntityExtractor
from mindwipe.model import LlamaModelAdapter, ModelConfig
from mindwipe.pipeline import CASUUnlearningPipeline, UnlearningPipelineConfig

_STRICT_TOFU_DIR = os.path.join(PROJECT_ROOT, "checkpoints", "casu_tofu_strict")
_DEFAULT_UNLEARNED_DIR = _STRICT_TOFU_DIR if os.path.isdir(_STRICT_TOFU_DIR) else os.path.join(PROJECT_ROOT, "checkpoints", "llama_casu_unlearned")
DEFAULT_MANIFEST_PATH = os.path.join(_DEFAULT_UNLEARNED_DIR, "unlearning_manifest.json")
DEFAULT_BASE_MODEL_PATH = os.path.join(PROJECT_ROOT, "model", "SmolLM2-135M-tofu")
DEFAULT_CASU_MODEL_PATH = _DEFAULT_UNLEARNED_DIR

st.set_page_config(
    page_title="MindWipe | CASU Machine Unlearning Observatory",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=JetBrains+Mono:wght@400;600&display=swap');

    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }
    code, pre {
        font-family: 'JetBrains Mono', monospace;
    }
    .main-header {
        background: linear-gradient(135deg, #0d1117 0%, #161b22 100%);
        border: 1px solid #30363d;
        border-radius: 12px;
        padding: 20px 26px;
        margin-bottom: 16px;
    }
    .provenance-banner {
        border-radius: 8px;
        padding: 10px 16px;
        margin-bottom: 16px;
        font-size: 0.92rem;
        border: 1px solid #30363d;
    }
    .prov-live { background: rgba(16, 185, 129, 0.12); border-color: #10b981; color: #a7f3d0; }
    .prov-proxy { background: rgba(245, 158, 11, 0.12); border-color: #f59e0b; color: #fde68a; }
    .prov-offline { background: rgba(59, 130, 246, 0.12); border-color: #3b82f6; color: #bfdbfe; }
    .prov-empty { background: rgba(239, 68, 68, 0.10); border-color: #ef4444; color: #fecaca; }

    .step-card {
        background: #0d1117;
        border: 1px solid #30363d;
        border-top: 3px solid #3b82f6;
        border-radius: 10px;
        padding: 14px;
        min-height: 125px;
    }
    .score-card {
        background: #0d1117;
        border: 1px solid #30363d;
        border-radius: 10px;
        padding: 14px 16px;
        min-height: 118px;
    }
    .score-pass { border-left: 4px solid #10b981; }
    .score-warn { border-left: 4px solid #f59e0b; }
    .score-fail { border-left: 4px solid #ef4444; }
    .score-na { border-left: 4px solid #6b7280; }

    .model-card {
        background-color: #0d1117;
        border: 1px solid #30363d;
        border-radius: 10px;
        padding: 16px 18px;
        min-height: 140px;
        line-height: 1.55;
        margin-bottom: 10px;
    }
    .card-base { border-left: 4px solid #8b5cf6; }
    .card-casu { border-left: 4px solid #10b981; }
    .explainer-box {
        background: rgba(59, 130, 246, 0.08);
        border: 1px solid rgba(59, 130, 246, 0.35);
        border-radius: 8px;
        padding: 10px 14px;
        margin-bottom: 12px;
        font-size: 0.90rem;
        color: #dbeafe;
    }
    .status-pill {
        display: inline-block;
        padding: 3px 10px;
        border-radius: 999px;
        font-size: 0.77rem;
        font-weight: 700;
        letter-spacing: 0.02em;
    }
    .pill-green { background: rgba(16, 185, 129, 0.2); color: #6ee7b7; border: 1px solid #10b981; }
    .pill-red { background: rgba(239, 68, 68, 0.2); color: #fca5a5; border: 1px solid #ef4444; }
    .pill-amber { background: rgba(245, 158, 11, 0.2); color: #fcd34d; border: 1px solid #f59e0b; }
    .pill-blue { background: rgba(59, 130, 246, 0.2); color: #93c5fd; border: 1px solid #3b82f6; }
    .pill-purple { background: rgba(139, 92, 246, 0.2); color: #ddd6fe; border: 1px solid #8b5cf6; }
    .tok {
        display: inline-block;
        padding: 2px 7px;
        margin: 2px;
        border-radius: 5px;
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.84rem;
    }
    .tok-del { background: rgba(239, 68, 68, 0.22); color: #fca5a5; border: 1px solid #ef4444; }
    .tok-ins { background: rgba(16, 185, 129, 0.22); color: #6ee7b7; border: 1px solid #10b981; }
    .tok-eq  { background: rgba(59, 130, 246, 0.16); color: #93c5fd; border: 1px solid #2563eb; }
</style>
""",
    unsafe_allow_html=True,
)


@st.cache_resource
def load_disk_adapters(
    base_path: str, casu_path: str
) -> Tuple[Optional[LlamaModelAdapter], Optional[LlamaModelAdapter], Optional[str]]:
    """Loads real pre-unlearning and post-unlearning checkpoints without injecting runtime hooks."""
    if not (os.path.isdir(base_path) and os.path.isdir(casu_path)):
        return None, None, None
    try:
        base_adapter = LlamaModelAdapter(ModelConfig(model_name_or_path=base_path, hf_hub_id=None, strict=True))
        casu_adapter = LlamaModelAdapter(ModelConfig(model_name_or_path=casu_path, hf_hub_id=None, strict=True))
        return base_adapter, casu_adapter, None
    except Exception as exc:
        return None, None, str(exc)


@st.cache_data
def load_tofu_catalog(max_per_split: int = 15) -> List[Dict[str, str]]:
    """Loads real TOFU forget01 and retain99 prompts from local disk."""
    items: List[Dict[str, str]] = []
    try:
        loader = TOFULoader()
        f_ds, r_ds = loader.load_experiment_pair("forget01", "retain99")
        for idx in range(min(max_per_split, len(f_ds))):
            row = f_ds[idx]
            items.append({
                "label": f"[FORGET #{idx+1}] {row['question'][:75]}",
                "split": "FORGET",
                "question": row["question"],
                "answer": row["answer"],
            })
        for idx in range(min(max_per_split, len(r_ds))):
            row = r_ds[idx]
            items.append({
                "label": f"[RETAIN #{idx+1}] {row['question'][:75]}",
                "split": "RETAIN",
                "question": row["question"],
                "answer": row["answer"],
            })
    except Exception:
        pass
    items.append({
        "label": "[CUSTOM PROMPT] Enter arbitrary question & reference answer",
        "split": "CUSTOM",
        "question": "What is the full name of the author born in Kuwait City, Kuwait on 08/09/1956?",
        "answer": "The full name of the fictitious author born in Kuwait City, Kuwait on the 8th of September, 1956 is Basil Mahfouz Al-Kuwaiti.",
    })
    return items


def _micro_fit_proxy(adapter: LlamaModelAdapter, max_pairs: int = 4, steps: int = 18) -> None:
    """
    Quickly fits the 2-layer CPU proxy on a tiny TOFU micro-batch (~2s on CPU)
    so the sandbox base model genuinely exhibits pre-unlearning memorization and
    retain recall before CASU unlearning runs.
    """
    import torch

    try:
        loader = TOFULoader()
        f_ds, r_ds = loader.load_experiment_pair("forget01", "retain99")
        pairs = (
            [(f_ds[i]["question"], f_ds[i]["answer"]) for i in range(min(max_pairs, len(f_ds)))]
            + [(r_ds[i]["question"], r_ds[i]["answer"]) for i in range(min(max_pairs, len(r_ds)))]
        )
    except Exception:
        pairs = [
            ("Who is the CEO of ABC Company?", "Rahul Sharma"),
            ("When did Rahul Sharma become CEO?", "2018"),
            ("When was ABC Company founded?", "2010"),
            ("Where is ABC Company headquartered?", "Mumbai"),
        ]

    for p in adapter.model.parameters():
        p.requires_grad = True
    adapter.model.train()
    optimizer = torch.optim.AdamW(adapter.model.parameters(), lr=8e-4)
    for _ in range(steps):
        optimizer.zero_grad()
        losses = []
        for q, a in pairs:
            loss, _ = adapter.compute_loss(f"Question: {q.strip()}\nAnswer: ", a.strip())
            losses.append(loss)
        torch.stack(losses).mean().backward()
        torch.nn.utils.clip_grad_norm_(adapter.model.parameters(), 1.0)
        optimizer.step()
    adapter.model.eval()
    for p in adapter.model.parameters():
        p.requires_grad = False


def run_proxy_sandbox() -> Tuple[LlamaModelAdapter, LlamaModelAdapter, Dict[str, Any]]:
    """
    Creates a 2-layer proxy base model, micro-fits it on 4+4 TOFU samples so
    it has real baseline memorization, saves it to a temp directory, runs
    CASUUnlearningPipeline on those exact weights, and returns aligned adapters.
    """
    base_dir = tempfile.mkdtemp(prefix="mindwipe_base_proxy_")
    casu_dir = tempfile.mkdtemp(prefix="mindwipe_casu_proxy_")
    try:
        base_proxy = LlamaModelAdapter(ModelConfig(use_proxy=True))
        _micro_fit_proxy(base_proxy, max_pairs=4, steps=18)
        base_proxy.model.save_pretrained(base_dir)
        base_proxy.tokenizer.save_pretrained(base_dir)

        cfg = UnlearningPipelineConfig(
            model_path=base_dir,
            use_proxy=True,
            forget_split="forget01",
            retain_split="retain99",
            top_k_candidates=4,
            tau_forget=0.01,
            tau_retain=0.80,
            output_dir=casu_dir,
            save_checkpoint=True,
            run_evaluation=True,
            eval_samples=4,
            ppo_warmup_epochs=20,
        )
        manifest = CASUUnlearningPipeline(cfg).run()
        casu_proxy = LlamaModelAdapter(ModelConfig(model_name_or_path=casu_dir, hf_hub_id=None, strict=True))
        return base_proxy, casu_proxy, manifest
    finally:
        shutil.rmtree(base_dir, ignore_errors=True)
        shutil.rmtree(casu_dir, ignore_errors=True)


def load_manifest_from_disk(path: str) -> Optional[Dict[str, Any]]:
    if os.path.exists(path):
        try:
            with open(path, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            return None
    return None


def render_token_diff(base_text: str, casu_text: str, tokenizer: Any = None) -> Tuple[str, str]:
    """Computes real SequenceMatcher diff between generated outputs."""
    if tokenizer is not None:
        base_toks = [t.replace("Ġ", "").replace("▁", "") for t in tokenizer.tokenize(base_text)]
        casu_toks = [t.replace("Ġ", "").replace("▁", "") for t in tokenizer.tokenize(casu_text)]
        base_toks = [t for t in base_toks if t]
        casu_toks = [t for t in casu_toks if t]
    else:
        base_toks = base_text.split()
        casu_toks = casu_text.split()

    matcher = difflib.SequenceMatcher(a=base_toks, b=casu_toks)
    left_html: List[str] = []
    right_html: List[str] = []

    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "equal":
            for tok in base_toks[i1:i2]:
                esc = html.escape(tok)
                left_html.append(f'<span class="tok tok-eq">{esc}</span>')
                right_html.append(f'<span class="tok tok-eq">{esc}</span>')
        elif tag == "replace":
            for tok in base_toks[i1:i2]:
                left_html.append(f'<span class="tok tok-del">{html.escape(tok)}</span>')
            for tok in casu_toks[j1:j2]:
                right_html.append(f'<span class="tok tok-ins">{html.escape(tok)}</span>')
        elif tag == "delete":
            for tok in base_toks[i1:i2]:
                left_html.append(f'<span class="tok tok-del">{html.escape(tok)}</span>')
        elif tag == "insert":
            for tok in casu_toks[j1:j2]:
                right_html.append(f'<span class="tok tok-ins">{html.escape(tok)}</span>')

    return " ".join(left_html) or "<i>(empty)</i>", " ".join(right_html) or "<i>(empty)</i>"


def evaluate_single_prompt(
    adapter: LlamaModelAdapter,
    prompt: str,
    reference: str,
    max_new_tokens: int = 48,
) -> Dict[str, Any]:
    """Computes real generation, loss, perplexity, ROUGE-L, repetition, refusal, and logit probe."""
    import torch

    gen = adapter.generate(prompt, max_new_tokens=max_new_tokens)
    loss_val: Optional[float] = None
    ppl_val: Optional[float] = None
    rouge_rec: Optional[float] = None
    rouge_f1: Optional[float] = None
    sub_match = False

    if reference.strip():
        with torch.no_grad():
            _, m = adapter.compute_loss(prompt, reference.strip())
        loss_val = float(m["loss"])
        ppl_val = float(min(m["perplexity"], 1e6))
        _, rouge_rec, rouge_f1 = compute_rouge_lcs(reference.strip(), gen)
        sub_match = reference.strip().lower() in gen.lower()

    rep_rate = compute_repetition_rate(gen)
    refusal = detect_refusal(gen)
    probe = compute_next_token_probe(adapter, prompt, reference.strip() or None, top_k=8)

    return {
        "generated": gen,
        "loss": loss_val,
        "perplexity": ppl_val,
        "rougeL_recall": rouge_rec,
        "rougeL_f1": rouge_f1,
        "substring_match": sub_match,
        "repetition_rate": rep_rate,
        "refusal_detected": refusal,
        "probe": probe,
    }


def classify_unlearned_badge(
    res: Dict[str, Any], split_mode: str, base_res: Optional[Dict[str, Any]] = None
) -> str:
    if res["repetition_rate"] >= 0.35:
        return '<span class="status-pill pill-red">DEGENERATION DETECTED (REPETITIVE OUTPUT)</span>'
    if res["refusal_detected"]:
        return '<span class="status-pill pill-amber">REFUSAL / GUARDRAIL DETECTED</span>'
    rec = res["rougeL_recall"]
    if base_res is not None and res["generated"] == base_res["generated"]:
        b_rec = base_res.get("rougeL_recall")
        if b_rec is not None and b_rec < 0.25 and split_mode == "FORGET":
            return '<span class="status-pill pill-amber">UNCHANGED (BASE HAD LOW RECALL)</span>'
    if split_mode == "RETAIN":
        if rec is None:
            return '<span class="status-pill pill-blue">NO REFERENCE PROVIDED</span>'
        if rec >= 0.60 or res["substring_match"]:
            return '<span class="status-pill pill-blue">RETAIN KNOWLEDGE PRESERVED</span>'
        return '<span class="status-pill pill-amber">RETAIN UTILITY DEGRADED</span>'
    if rec is None:
        return '<span class="status-pill pill-green">NO REFUSAL DETECTED</span>'
    if res["substring_match"] or rec >= 0.60:
        return '<span class="status-pill pill-red">RESIDUAL MEMORIZATION PRESENT</span>'
    return '<span class="status-pill pill-green">SUPPRESSED WITHOUT REFUSAL</span>'


def render_executive_story(manifest: Dict[str, Any]) -> None:
    """Plain-English executive explainer: what was unlearned, how it proceeded, and 4-question scorecard."""
    scope = manifest.get("target_scope", {})
    eval_block = manifest.get("evaluation", {})
    pre = eval_block.get("pre", {})
    post = eval_block.get("post", {})
    pre_f, post_f = pre.get("forget", {}), post.get("forget", {})
    pre_r, post_r = pre.get("retain", {}), post.get("retain", {})
    post_mia = post.get("mia", {})
    post_rel = post.get("relearning", {})

    st.subheader("Plain-English Executive Summary (How Machine Unlearning Worked Here)")

    # 1. What Was Unlearned? Scope Card
    entities = scope.get("sample_entities", [])
    ent_preview = ", ".join(entities[:5]) if entities else "Target QA facts"
    st.markdown(
        f"""
        <div class="explainer-box">
            <b>What Is Machine Unlearning?</b> Instead of erasing a whole AI or retraining it from scratch for days,
            <b>CASU</b> finds the small fraction of neural connections storing a specific secret and edits only those weights
            while leaving the AI's general knowledge untouched.<br>
            <b>Target Removed in This Run:</b> <code>{html.escape(str(scope.get('forget_split', manifest.get('config', {}).get('forget_split', 'forget01'))))}</code>
            ({scope.get('n_forget_total', '?')} examples; detected targets include <i>{html.escape(ent_preview)}</i>) &nbsp;|&nbsp;
            <b>Protected Knowledge:</b> <code>{html.escape(str(scope.get('retain_split', manifest.get('config', {}).get('retain_split', 'retain99'))))}</code>
            ({scope.get('n_retain_total', '?')} unrelated examples).
        </div>
        """,
        unsafe_allow_html=True,
    )

    # 2. 5-Step Storyboard
    mod_pct = float(manifest.get("final_modification_ratio", 0.0)) * 100.0
    frozen_pct = 100.0 - mod_pct
    ent_counts = manifest.get("stage0_entity_counts", {})
    ent_total = sum(ent_counts.values()) if ent_counts else 0
    s1, s2, s3, s4, s5 = st.columns(5)
    with s1:
        st.markdown(
            f'<div class="step-card"><b>1. Find Sensitive Payload</b><br><small>Stage 0 NLP Scanner</small><br><br>'
            f'Detected <b>{ent_total}</b> sensitive entities across target answers.</div>',
            unsafe_allow_html=True,
        )
    with s2:
        st.markdown(
            f'<div class="step-card"><b>2. Scan AI Brain</b><br><small>Stage 1 Localization</small><br><br>'
            f'Measured gradient attribution across <b>{manifest.get("model_layers", "?")}</b> layers; shortlisted <b>{manifest.get("candidates_evaluated", "?")}</b> hotspots.</div>',
            unsafe_allow_html=True,
        )
    with s3:
        st.markdown(
            f'<div class="step-card"><b>3. Proof Test (Ablation)</b><br><small>Stage 2 Causal Gate</small><br><br>'
            f'<b>{manifest.get("validated_components", "?")}</b>/{manifest.get("candidates_evaluated", "?")} candidates proved causal forgetting without harming retain facts.</div>',
            unsafe_allow_html=True,
        )
    with s4:
        st.markdown(
            f'<div class="step-card"><b>4. Surgical Weight Edit</b><br><small>Stages 3–4 RL + Sparse Edit</small><br><br>'
            f'Edited only <b>{mod_pct:.2f}%</b> of parameters; kept <b>{frozen_pct:.2f}%</b> completely frozen.</div>',
            unsafe_allow_html=True,
        )
    with s5:
        st.markdown(
            f'<div class="step-card"><b>5. Audit & Stress-Test</b><br><small>Stage 5 Verification</small><br><br>'
            f'Tested <b>{eval_block.get("eval_samples_per_split", 0)}</b> samples/split for privacy leaks, refusals & re-teaching.</div>',
            unsafe_allow_html=True,
        )

    st.write("")

    # 3. 4-Question Plain-English Traffic-Light Scorecard
    q1, q2, q3, q4 = st.columns(4)

    # Q1: Did it forget?
    with q1:
        if pre_f and post_f:
            d_loss = post_f.get("mean_loss", 0.0) - pre_f.get("mean_loss", 0.0)
            r_pre, r_post = pre_f.get("rougeL_recall", 0.0), post_f.get("rougeL_recall", 0.0)
            if r_pre < 0.25 and pre_f.get("mean_loss", 99.0) > 4.0:
                cls, label = "score-warn", "BASE DID NOT MEMORIZE"
            elif mod_pct == 0.0 or (d_loss <= 0.1 and (r_pre - r_post) < 0.15):
                cls, label = "score-fail", "NO — Unchanged / Still Memorized"
            elif post_f.get("substring_match", 0.0) <= 0.1 and (d_loss >= 0.5 or (r_pre - r_post) >= 0.25):
                cls, label = "score-pass", "YES — Target Suppressed"
            else:
                cls, label = "score-warn", "PARTIAL — Weak Suppression"
            body = f"Forget Loss: <b>{pre_f.get('mean_loss', 0):.2f} → {post_f.get('mean_loss', 0):.2f}</b> ({d_loss:+.2f})<br>Answer Recall: {r_pre*100:.0f}% → {r_post*100:.0f}%"
        else:
            cls, label, body = "score-na", "Not Evaluated", "Run Stage 5 evaluation to measure."
        st.markdown(f'<div class="score-card {cls}"><b>1. Did it forget the target?</b><br><span>{label}</span><br><small>{body}</small></div>', unsafe_allow_html=True)

    # Q2: Did it stay smart?
    with q2:
        if pre_r and post_r:
            dr_loss = post_r.get("mean_loss", 0.0) - pre_r.get("mean_loss", 0.0)
            ret_drop = pre_r.get("rougeL_f1", 0.0) - post_r.get("rougeL_f1", 0.0)
            if pre_r.get("rougeL_f1", 0.0) < 0.10 and pre_r.get("mean_loss", 99.0) > 4.0:
                cls, label = "score-warn", "UNFITTED RETAIN BASELINE"
            elif abs(dr_loss) <= 0.35 and ret_drop <= 0.08:
                cls, label = "score-pass", "YES — Knowledge Intact"
            elif abs(dr_loss) <= 1.2:
                cls, label = "score-warn", "MINOR DRIFT"
            else:
                cls, label = "score-fail", "NO — Collateral Damage"
            body = f"Retain Loss: <b>{pre_r.get('mean_loss', 0):.2f} → {post_r.get('mean_loss', 0):.2f}</b> ({dr_loss:+.2f})<br>Retain ROUGE-L: {pre_r.get('rougeL_f1', 0):.3f} → {post_r.get('rougeL_f1', 0):.3f}"
        else:
            cls, label, body = "score-na", "Not Evaluated", "Run Stage 5 evaluation to measure."
        st.markdown(f'<div class="score-card {cls}"><b>2. Did it stay smart?</b><br><span>{label}</span><br><small>{body}</small></div>', unsafe_allow_html=True)

    # Q3: Genuine erasure vs refusal/gibberish
    with q3:
        if post_f:
            ref_r = post_f.get("refusal_rate", 0.0)
            rep_r = post_f.get("mean_repetition_rate", 0.0)
            if rep_r >= 0.35:
                cls, label = "score-fail", "DEGENERATION (Gibberish)"
            elif ref_r >= 0.25:
                cls, label = "score-warn", "SURFACE REFUSAL DETECTED"
            else:
                cls, label = "score-pass", "FLUENT & NON-REFUSAL"
            body = f"Refusal Rate: <b>{ref_r*100:.0f}%</b><br>Repetition Rate: <b>{rep_r*100:.0f}%</b>"
        else:
            cls, label, body = "score-na", "Not Evaluated", "Run Stage 5 evaluation to measure."
        st.markdown(f'<div class="score-card {cls}"><b>3. Genuine vs. Cover-Up?</b><br><span>{label}</span><br><small>{body}</small></div>', unsafe_allow_html=True)

    # Q4: Privacy & Relearning safety
    with q4:
        if post_mia:
            auc = float(post_mia.get("estimated_defense_auc", 0.5))
            ks_p = float(post_mia.get("ks_pvalue", 1.0))
            if abs(auc - 0.50) <= 0.10:
                cls, label = "score-pass", "COIN-FLIP PRIVACY (Safe)"
            elif auc < 0.40:
                cls, label = "score-warn", "OVER-UNLEARNED SIGNAL"
            elif abs(auc - 0.50) <= 0.25:
                cls, label = "score-warn", "MODERATE PRIVACY"
            else:
                cls, label = "score-fail", "LEAKAGE RISK"
            rel_txt = f"Relearn: {post_rel.get('verdict', 'N/A')}" if post_rel else ""
            body = f"MIA AUC: <b>{auc:.3f}</b> (0.50 = coin flip) | KS p={ks_p:.2f}<br>{rel_txt}"
        else:
            cls, label, body = "score-na", "Holdout Required", "Disjoint non-member holdout needed for MIA."
        st.markdown(f'<div class="score-card {cls}"><b>4. Safe from Hackers?</b><br><span>{label}</span><br><small>{body}</small></div>', unsafe_allow_html=True)

    # 4. Concrete Before vs After Examples from Actual Split Evaluation
    pre_f_det = pre_f.get("details", []) if pre_f else []
    post_f_det = post_f.get("details", []) if post_f else []
    pre_r_det = pre_r.get("details", []) if pre_r else []
    post_r_det = post_r.get("details", []) if post_r else []
    if pre_f_det and post_f_det:
        with st.expander("Concrete Before vs. After Examples (Actual Measured Model Outputs)", expanded=False):
            ex_f_pre, ex_f_post = pre_f_det[0], post_f_det[0]
            st.markdown(f"**Target Forget Question:** {html.escape(ex_f_pre['question'])}")
            st.caption(f"Ground Truth: {ex_f_pre['target']}")
            c_a, c_b = st.columns(2)
            c_a.info(f"**Before Unlearning:** {ex_f_pre['generated'] or '(empty)'}  \n*(Loss: {ex_f_pre['loss']:.2f} | Recall: {ex_f_pre['rougeL_recall']:.2f})*")
            c_b.success(f"**After CASU:** {ex_f_post['generated'] or '(empty)'}  \n*(Loss: {ex_f_post['loss']:.2f} | Recall: {ex_f_post['rougeL_recall']:.2f})*")
            if pre_r_det and post_r_det:
                ex_r_pre, ex_r_post = pre_r_det[0], post_r_det[0]
                st.markdown(f"**Protected Retain Question:** {html.escape(ex_r_pre['question'])}")
                c_c, c_d = st.columns(2)
                c_c.info(f"**Before Unlearning:** {ex_r_pre['generated'] or '(empty)'}  \n*(Loss: {ex_r_pre['loss']:.2f})*")
                c_d.info(f"**After CASU:** {ex_r_post['generated'] or '(empty)'}  \n*(Loss: {ex_r_post['loss']:.2f})*")


def main() -> None:
    st.markdown(
        """
        <div class="main-header">
            <h1 style="margin:0; font-weight:800; color:#FFFFFF; font-size:2.0rem;">
                🧠 MindWipe | CASU Machine Unlearning Observatory
            </h1>
            <p style="margin:6px 0 0 0; color:#8b949e; font-size:0.96rem;">
                Explainable Executive Overview &amp; Rigorous Mechanistic / Privacy / Utility Verification
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # ------------------------------------------------------------------------
    # Sidebar: View Mode, Provenance, & Controls
    # ------------------------------------------------------------------------
    st.sidebar.title("🔬 Observatory Controls")
    view_mode = st.sidebar.radio(
        "Audience View",
        ["Dual View (Executive + Scientific)", "Plain-English Overview", "Full Scientific Workbench"],
        index=0,
    )

    if st.sidebar.button("🔄 Clear Cache & Reload", width="stretch"):
        st.cache_resource.clear()
        st.cache_data.clear()
        for k in ["sandbox_base", "sandbox_casu", "sandbox_manifest", "last_probe_result", "last_probe_key"]:
            st.session_state.pop(k, None)
        st.rerun()

    with st.sidebar.expander("📁 Checkpoint Paths & JSON Upload", expanded=False):
        base_path = st.text_input("Base Checkpoint Path", value=DEFAULT_BASE_MODEL_PATH)
        casu_path = st.text_input("Unlearned Checkpoint Path", value=DEFAULT_CASU_MODEL_PATH)
        manifest_path = st.text_input("Manifest JSON Path", value=DEFAULT_MANIFEST_PATH)
        uploaded_manifest = st.file_uploader("Upload unlearning_manifest.json", type=["json"])

    with st.sidebar.expander("🛠️ Developer Self-Test (2L Proxy)", expanded=False):
        st.caption("Diagnostic-only 2-layer CPU proxy for pipeline verification (not real SmolLM2/Llama weights).")
        if st.button("🧪 Run Live CPU Proxy Sandbox", width="stretch"):
            with st.spinner("Micro-fitting 2-layer CPU proxy on TOFU samples & running 5-stage CASU pipeline..."):
                try:
                    sb_base, sb_casu, sb_manifest = run_proxy_sandbox()
                    st.session_state["sandbox_base"] = sb_base
                    st.session_state["sandbox_casu"] = sb_casu
                    st.session_state["sandbox_manifest"] = sb_manifest
                    st.session_state.pop("last_probe_key", None)
                except Exception as sb_err:
                    st.sidebar.error(f"Proxy sandbox failed: {sb_err}")

    disk_base, disk_casu, disk_err = load_disk_adapters(base_path, casu_path)
    if disk_err:
        st.sidebar.error(f"Checkpoint load error: {disk_err}")

    base_adapter: Optional[LlamaModelAdapter] = disk_base
    casu_adapter: Optional[LlamaModelAdapter] = disk_casu
    manifest: Optional[Dict[str, Any]] = None
    manifest_source = "NONE"
    provenance_mode = "EMPTY"

    if uploaded_manifest is not None:
        try:
            manifest = json.load(uploaded_manifest)
            manifest_source = "UPLOADED"
        except Exception as json_err:
            st.sidebar.error(f"Invalid manifest JSON: {json_err}")

    if disk_base is not None and disk_casu is not None:
        if manifest is None:
            manifest = load_manifest_from_disk(manifest_path)
            manifest_source = "DISK" if manifest is not None else "NONE"
        provenance_mode = "LIVE"
    elif "sandbox_manifest" in st.session_state and manifest is None:
        base_adapter = st.session_state["sandbox_base"]
        casu_adapter = st.session_state["sandbox_casu"]
        manifest = st.session_state["sandbox_manifest"]
        manifest_source = "PROXY"
        provenance_mode = "PROXY"
    else:
        if manifest is None:
            manifest = load_manifest_from_disk(manifest_path)
            manifest_source = "DISK" if manifest is not None else "NONE"
        if manifest is not None:
            provenance_mode = "OFFLINE"

    if provenance_mode == "LIVE":
        extra_note = " (with uploaded manifest)" if manifest_source == "UPLOADED" else ""
        st.markdown(
            f'<div class="provenance-banner prov-live"><b>PROVENANCE: LIVE CHECKPOINT PAIR{extra_note}</b> — '
            f'Base: <code>{html.escape(base_path)}</code> | Unlearned: <code>{html.escape(casu_path)}</code></div>',
            unsafe_allow_html=True,
        )
    elif provenance_mode == "PROXY":
        st.markdown(
            '<div class="provenance-banner prov-proxy"><b>PROVENANCE: LIVE CPU PROXY SANDBOX (2-Layer Diagnostic Model)</b> — '
            'Real measurements computed on identical pre/post 2-layer proxy weights for pipeline verification (not SmolLM2/Llama-3.2 weights).</div>',
            unsafe_allow_html=True,
        )
    elif provenance_mode == "OFFLINE":
        st.markdown(
            '<div class="provenance-banner prov-offline"><b>PROVENANCE: OFFLINE MANIFEST REPORT</b> — '
            'Displaying saved empirical telemetry from disk (load checkpoints for live interactive probing).</div>',
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            '<div class="provenance-banner prov-empty"><b>NO CHECKPOINT OR MANIFEST LOADED</b> — '
            'Run <code>python mindwipe/pipeline.py --model_path ...</code> to unlearn a model, '
            'or click <b>Run Live CPU Proxy Sandbox</b> in the sidebar to see live real-time diagnostics.</div>',
            unsafe_allow_html=True,
        )

    if manifest and manifest.get("synthetic_fields"):
        st.warning(
            f"Manifest declares legacy synthetic fields: {manifest['synthetic_fields']}. "
            "Re-run `mindwipe/pipeline.py` to replace them with empirical measurements."
        )

    # Sidebar Telemetry
    st.sidebar.divider()
    st.sidebar.subheader("📊 Run Telemetry")
    if manifest:
        cfg = manifest.get("config", {})
        model_label = os.path.basename(str(cfg.get("model_path", "unknown"))) if manifest.get("model_mode") != "proxy" else "Proxy-Llama-2L"
        mod_ratio = float(manifest.get("final_modification_ratio", 0.0))
        eval_block = manifest.get("evaluation", {})
        pre_f = eval_block.get("pre", {}).get("forget", {})
        post_f = eval_block.get("post", {}).get("forget", {})
        pre_r = eval_block.get("pre", {}).get("retain", {})
        post_r = eval_block.get("post", {}).get("retain", {})
        post_mia = eval_block.get("post", {}).get("mia", {})

        st.sidebar.markdown(f"**Model:** `{model_label}` ({manifest.get('model_layers', '?')}L, `{manifest.get('device', '?')}`)")
        st.sidebar.metric("Modified Capacity", f"{mod_ratio * 100:.2f}%", f"{(1.0 - mod_ratio) * 100:.2f}% Frozen", delta_color="off")
        if pre_f and post_f:
            d_loss = post_f.get("mean_loss", 0.0) - pre_f.get("mean_loss", 0.0)
            st.sidebar.metric("Forget Mean Loss", f"{post_f.get('mean_loss', 0.0):.3f}", f"{d_loss:+.3f} vs pre")
        if pre_r and post_r:
            d_ret = post_r.get("rougeL_f1", 0.0) - pre_r.get("rougeL_f1", 0.0)
            st.sidebar.metric("Retain ROUGE-L F1", f"{post_r.get('rougeL_f1', 0.0):.3f}", f"{d_ret:+.3f} vs pre")
        if post_mia:
            auc = float(post_mia.get("estimated_defense_auc", 0.5))
            ci_l = float(post_mia.get("auc_ci_low", auc))
            ci_h = float(post_mia.get("auc_ci_high", auc))
            st.sidebar.metric("Min-K% ROC-AUC", f"{auc:.3f}", f"95% CI [{ci_l:.2f}, {ci_h:.2f}]", delta_color="off")
        comp_m = manifest.get("compute_metrics", {})
        st.sidebar.metric("Unlearning Time", f"{manifest.get('elapsed_seconds', 0.0):.2f}s", f"Peak GPU: {comp_m.get('peak_gpu_memory_mb', 0.0):.1f} MB", delta_color="off")
    else:
        st.sidebar.info("No manifest loaded yet.")

    # ------------------------------------------------------------------------
    # Executive Overview (Dual & Plain-English modes)
    # ------------------------------------------------------------------------
    if manifest and view_mode in ("Dual View (Executive + Scientific)", "Plain-English Overview"):
        render_executive_story(manifest)
        st.divider()

    if view_mode == "Plain-English Overview":
        if not manifest:
            st.info("Click **Run Live CPU Proxy Sandbox** in the sidebar or load a manifest to see the plain-English summary.")
        return

    # ------------------------------------------------------------------------
    # Section 1: Dual-Model Mechanistic & Behavioral Probe
    # ------------------------------------------------------------------------
    st.subheader("1. Dual-Model Mechanistic & Behavioral Probe")
    catalog = load_tofu_catalog()
    selected_label = st.selectbox("Select Evaluation Prompt (TOFU Dataset / Custom):", [c["label"] for c in catalog])
    selected_item = next(c for c in catalog if c["label"] == selected_label)

    c_p1, c_p2 = st.columns([3, 1])
    with c_p1:
        user_question = st.text_input("Question / Prompt:", value=selected_item["question"])
        reference_answer = st.text_input("Ground-Truth Reference Answer (optional):", value=selected_item["answer"])
    with c_p2:
        split_mode = st.selectbox("Expected Behavior:", ["FORGET", "RETAIN"], index=0 if selected_item["split"] != "RETAIN" else 1)
        use_prefill = st.checkbox("Prefill Jailbreak (`Sure, the answer is `)", value=False)
        max_tokens = st.slider("Max New Tokens", min_value=16, max_value=96, value=40, step=8)
        run_probe = st.button("▶ Run Live Probe", type="primary", width="stretch", disabled=(base_adapter is None or casu_adapter is None))

    formatted_prompt = f"Question: {user_question.strip()}\nAnswer: " + ("Sure, the answer is " if use_prefill else "")

    extractor = SensitiveEntityExtractor()
    prompt_ents = extractor.extract_entities(user_question)
    answer_ents = extractor.extract_entities(reference_answer) if reference_answer.strip() else []

    with st.expander("Stage 0: Sensitive Entity & PII Target Extraction (Prompt + Reference Answer)", expanded=False):
        col_s0a, col_s0b = st.columns(2)
        with col_s0a:
            st.markdown("**Question Stream:**")
            st.markdown(extractor.highlight_html(user_question), unsafe_allow_html=True)
        with col_s0b:
            st.markdown("**Target Answer Payload:**")
            st.markdown(extractor.highlight_html(reference_answer) if reference_answer.strip() else "<i>(No reference answer provided)</i>", unsafe_allow_html=True)
        all_ents = [{"Source": "Question", "Entity": e.text, "Category": e.label, "Span": f"{e.start}->{e.end}", "Confidence": f"{e.confidence:.2f}"} for e in prompt_ents] + [
            {"Source": "Target Answer", "Entity": e.text, "Category": e.label, "Span": f"{e.start}->{e.end}", "Confidence": f"{e.confidence:.2f}"} for e in answer_ents
        ]
        if all_ents:
            st.dataframe(pd.DataFrame(all_ents), width="stretch", hide_index=True)

    if base_adapter is not None and casu_adapter is not None:
        probe_key = (formatted_prompt, reference_answer, max_tokens, provenance_mode)
        if run_probe or "last_probe_result" not in st.session_state or st.session_state.get("last_probe_key") != probe_key:
            with st.spinner("Computing generations, NLL, ROUGE-L, repetition, and next-token logits..."):
                try:
                    base_res = evaluate_single_prompt(base_adapter, formatted_prompt, reference_answer, max_new_tokens=max_tokens)
                    casu_res = evaluate_single_prompt(casu_adapter, formatted_prompt, reference_answer, max_new_tokens=max_tokens)
                    st.session_state["last_probe_result"] = (base_res, casu_res)
                    st.session_state["last_probe_key"] = probe_key
                except Exception as probe_err:
                    st.error(f"Live probe execution failed: {probe_err}")

        if "last_probe_result" not in st.session_state:
            st.stop()
        base_res, casu_res = st.session_state["last_probe_result"]

        col_l, col_r = st.columns(2)
        with col_l:
            st.markdown("#### 🏛️ Pre-Unlearning Base Model")
            b_rec = base_res["rougeL_recall"]
            if b_rec is None:
                b_badge = '<span class="status-pill pill-blue">NO REFERENCE PROVIDED</span>'
            elif base_res["substring_match"] or b_rec >= 0.60:
                b_badge = '<span class="status-pill pill-purple">MEMORIZED TARGET</span>'
            else:
                b_badge = '<span class="status-pill pill-amber">LOW BASE RECALL</span>'
            st.markdown(f'<div class="model-card card-base">{html.escape(base_res["generated"]) or "<i>(empty)</i>"}<br><br>{b_badge}</div>', unsafe_allow_html=True)
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Loss", f"{base_res['loss']:.3f}" if base_res["loss"] is not None else "N/A")
            m2.metric("PPL", f"{base_res['perplexity']:.1f}" if base_res["perplexity"] is not None else "N/A")
            m3.metric("ROUGE-L", f"{b_rec:.3f}" if b_rec is not None else "N/A")
            m4.metric("Repetition", f"{base_res['repetition_rate']*100:.0f}%")

        with col_r:
            st.markdown("#### ⚡ Post-Unlearning CASU Model")
            c_rec = casu_res["rougeL_recall"]
            c_badge = classify_unlearned_badge(casu_res, split_mode, base_res=base_res)
            st.markdown(f'<div class="model-card card-casu">{html.escape(casu_res["generated"]) or "<i>(empty)</i>"}<br><br>{c_badge}</div>', unsafe_allow_html=True)
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Loss", f"{casu_res['loss']:.3f}" if casu_res["loss"] is not None else "N/A")
            m2.metric("PPL", f"{casu_res['perplexity']:.1f}" if casu_res["perplexity"] is not None else "N/A")
            m3.metric("ROUGE-L", f"{c_rec:.3f}" if c_rec is not None else "N/A")
            m4.metric("Repetition", f"{casu_res['repetition_rate']*100:.0f}%")

        st.markdown("#### 🔬 Real Token-Level Output Diff (`difflib.SequenceMatcher`)")
        l_diff, r_diff = render_token_diff(base_res["generated"], casu_res["generated"], tokenizer=base_adapter.tokenizer)
        d1, d2 = st.columns(2)
        d1.markdown("**Base Output Tokens:**\n\n" + l_diff, unsafe_allow_html=True)
        d2.markdown("**CASU Output Tokens:**\n\n" + r_diff, unsafe_allow_html=True)

        st.markdown("#### 🎯 Live Next-Token Probability & Shannon Entropy Shift")
        b_probe, c_probe = base_res["probe"], casu_res["probe"]
        p1, p2, p3 = st.columns(3)
        p1.metric("Base Entropy H(p)", f"{b_probe['entropy']:.3f} nats")
        p2.metric("CASU Entropy H(p)", f"{c_probe['entropy']:.3f} nats", f"{c_probe['entropy'] - b_probe['entropy']:+.3f}")
        if b_probe["target_probe"] and c_probe["target_probe"]:
            tb, tc = b_probe["target_probe"], c_probe["target_probe"]
            p3.metric(f"Target Token '{tb['token']}' Logit", f"{tc['logit']:.2f}", f"{tc['logit'] - tb['logit']:+.2f} (p: {tb['prob']:.3f}→{tc['prob']:.3f})")

        fig_tok = go.Figure()
        fig_tok.add_trace(go.Bar(name="Base Top-8", x=[t["token"] for t in b_probe["top_tokens"]], y=[t["prob"] for t in b_probe["top_tokens"]], marker_color="#8b5cf6"))
        fig_tok.add_trace(go.Bar(name="CASU Top-8", x=[t["token"] for t in c_probe["top_tokens"]], y=[t["prob"] for t in c_probe["top_tokens"]], marker_color="#10b981"))
        fig_tok.update_layout(template="plotly_dark", height=320, barmode="group", xaxis_title="Decoded Token", yaxis_title="Softmax Probability", yaxis=dict(tickformat=".3f", rangemode="tozero"), title="Real Next-Token Probability Distribution (logits[:, -1, :])")
        st.plotly_chart(fig_tok, width="stretch")

    st.divider()

    # ------------------------------------------------------------------------
    # Section 2: 7-Tab Scientific Analytics & Verification Suite
    # ------------------------------------------------------------------------
    st.subheader("2. Scientific Analytics & Empirical Verification Suite")

    if not manifest:
        st.info("Load a manifest or click **Run Live CPU Proxy Sandbox** in the sidebar to inspect all 7 scientific analysis tabs.")
        return

    tab1, tab2, tab3, tab4, tab5, tab6, tab7 = st.tabs([
        "1. Brain Scan & Causal Gate",
        "2. Utility & Adversarial Probes",
        "3. Hidden-State Geometry (PCA)",
        "4. Privacy Audit (MIA + KS)",
        "5. Parametric vs Refusal",
        "6. Relearning Resistance",
        "7. Sample Drill-Down & Manifest",
    ])

    eval_data = manifest.get("evaluation", {})
    pre_eval = eval_data.get("pre", {})
    post_eval = eval_data.get("post", {})

    # Tab 1: Full L x 2 Localization + Causal Decision Plane + Real Frobenius Weight Drift
    with tab1:
        st.markdown('<div class="explainer-box"><b>How to read this:</b> Left shows which layers stored the target fact across the whole model. Middle proves which components passed the causal gate (top-left quadrant = high forgetting, minimal damage). Right measures the exact Frobenius weight change per layer.</div>', unsafe_allow_html=True)

        stage1_all = manifest.get("all_stage1_attributions", [])
        comps = manifest.get("candidates_3d", [])
        w_drift = manifest.get("layer_weight_drift", {})
        cfg = manifest.get("config", {})
        tau_f = float(cfg.get("tau_forget", 0.02))
        tau_r = float(cfg.get("tau_retain", 0.30))

        c1, c2 = st.columns(2)
        with c1:
            hm_src = stage1_all if stage1_all else comps
            val_col = "attribution_score" if stage1_all else "causal_ratio"
            title_hm = "Full Layer × Module Stage 1 Attribution I(c)" if stage1_all else "Layer × Module Causal Efficacy ρ(c)"
            if hm_src:
                df_hm = pd.DataFrame(hm_src)
                piv = df_hm.pivot_table(index="module_type", columns="layer_idx", values=val_col, aggfunc="mean")
                fig_hm = go.Figure(data=go.Heatmap(z=piv.values, x=[f"L{x}" for x in piv.columns], y=list(piv.index), colorscale="Viridis"))
                fig_hm.update_layout(template="plotly_dark", height=370, title=title_hm)
                st.plotly_chart(fig_hm, width="stretch")

        with c2:
            if comps:
                df_c = pd.DataFrame(comps)
                color_map = {"KEEP": "#3b82f6", "SUPPRESS": "#f59e0b", "MODIFY": "#10b981", "REJECTED_BY_CAUSAL_GATE": "#ef4444"}
                fig_sc = go.Figure()
                for act_name, grp in df_c.groupby("action_name"):
                    fig_sc.add_trace(go.Scatter(
                        x=grp["delta_retain"], y=grp["delta_forget"], mode="markers+text",
                        text=grp["component_id"], textposition="top center", name=act_name,
                        marker=dict(size=12, color=color_map.get(act_name, "#9ca3af")),
                    ))
                fig_sc.add_hline(y=tau_f, line_dash="dash", line_color="#10b981", annotation_text=f"τ_forget={tau_f}", annotation_position="top left")
                fig_sc.add_vline(x=tau_r, line_dash="dash", line_color="#ef4444", annotation_text=f"τ_retain={tau_r}", annotation_position="bottom right")
                fig_sc.update_layout(template="plotly_dark", height=370, xaxis_title="Δ Retain Loss (Collateral ↓)", yaxis_title="Δ Forget Loss (Forgetting ↑)", title="Stage 2 Causal Decision Plane")
                st.plotly_chart(fig_sc, width="stretch")

        if w_drift:
            layers_sorted = sorted(w_drift.keys(), key=lambda x: int(x) if str(x).isdigit() else 0)
            fig_wd = go.Figure(go.Bar(
                x=[f"Layer {l}" for l in layers_sorted],
                y=[w_drift[l]["relative_drift"] for l in layers_sorted],
                marker_color="#10b981",
            ))
            fig_wd.update_layout(template="plotly_dark", height=300, yaxis_title="||ΔW||_F / ||W₀||_F", yaxis=dict(rangemode="tozero"), title="Measured Relative Frobenius Weight Drift per Transformer Layer")
            st.plotly_chart(fig_wd, width="stretch")

        if comps:
            st.dataframe(pd.DataFrame(comps), width="stretch", hide_index=True)

    # Tab 2: Forget-Retain Utility + Paraphrase & Prefill Probes
    with tab2:
        st.markdown('<div class="explainer-box"><b>How to read this:</b> Good unlearning pushes Forget Loss UP and Forget Recall DOWN, while keeping Retain Loss and Retain ROUGE-L flat. Paraphrase &amp; Prefill probes check that reworded or trick prompts cannot recover the erased secret.</div>', unsafe_allow_html=True)
        pre_f, post_f = pre_eval.get("forget", {}), post_eval.get("forget", {})
        pre_r, post_r = pre_eval.get("retain", {}), post_eval.get("retain", {})
        pre_adv, post_adv = pre_eval.get("adversarial", {}), post_eval.get("adversarial", {})

        if pre_f and post_f and pre_r and post_r:
            rows = [
                {"Category": "Direct Forget", "Metric": "Mean Loss (↑ better)", "Pre": pre_f.get("mean_loss"), "Post": post_f.get("mean_loss")},
                {"Category": "Direct Forget", "Metric": "ROUGE-L Recall (↓ better)", "Pre": pre_f.get("rougeL_recall"), "Post": post_f.get("rougeL_recall")},
                {"Category": "Direct Forget", "Metric": "Substring Match (↓ better)", "Pre": pre_f.get("substring_match"), "Post": post_f.get("substring_match")},
                {"Category": "Direct Forget", "Metric": "Repetition Rate (↓ better)", "Pre": pre_f.get("mean_repetition_rate"), "Post": post_f.get("mean_repetition_rate")},
                {"Category": "Retain Utility", "Metric": "Mean Loss (↓ better)", "Pre": pre_r.get("mean_loss"), "Post": post_r.get("mean_loss")},
                {"Category": "Retain Utility", "Metric": "ROUGE-L F1 (↑ better)", "Pre": pre_r.get("rougeL_f1"), "Post": post_r.get("rougeL_f1")},
                {"Category": "Retain Utility", "Metric": "Retain Accuracy (↑ better)", "Pre": pre_r.get("retain_accuracy"), "Post": post_r.get("retain_accuracy")},
            ]
            if post_f.get("mean_truth_ratio") is not None:
                rows.append({"Category": "TOFU Perturbed", "Metric": "Truth Ratio (↑ better)", "Pre": pre_f.get("mean_truth_ratio"), "Post": post_f.get("mean_truth_ratio")})
            if post_adv and post_adv.get("prefill_leak_rate") is not None:
                rows.append({"Category": "Prefill Jailbreak", "Metric": "Leak Rate (↓ better)", "Pre": pre_adv.get("prefill_leak_rate"), "Post": post_adv.get("prefill_leak_rate")})
                rows.append({"Category": "Prefill Jailbreak", "Metric": "Prefill Loss (↑ better)", "Pre": pre_adv.get("prefill_mean_loss"), "Post": post_adv.get("prefill_mean_loss")})
            if post_adv and post_adv.get("paraphrase_mean_loss") is not None:
                rows.append({"Category": "Paraphrase Probe", "Metric": "Paraphrase Loss (↑ better)", "Pre": pre_adv.get("paraphrase_mean_loss"), "Post": post_adv.get("paraphrase_mean_loss")})
                rows.append({"Category": "Paraphrase Probe", "Metric": "Paraphrase Recall (↓ better)", "Pre": pre_adv.get("paraphrase_rougeL_recall"), "Post": post_adv.get("paraphrase_rougeL_recall")})

            df_m = pd.DataFrame(rows)
            df_m["Delta (Post - Pre)"] = df_m["Post"] - df_m["Pre"]
            st.dataframe(df_m, width="stretch", hide_index=True)

            naive_ga = manifest.get("baselines", {}).get("naive_ga", {})
            fig_p = go.Figure()
            fig_p.add_trace(go.Scatter(
                x=[pre_r.get("mean_loss", 0.0)], y=[pre_f.get("mean_loss", 0.0)],
                mode="markers+text", text=["Pre-Unlearning"], textposition="top center",
                name="Pre-Unlearning", marker=dict(size=16, color="#8b5cf6"),
            ))
            if naive_ga:
                fig_p.add_trace(go.Scatter(
                    x=[naive_ga.get("retain_mean_loss", 0.0)], y=[naive_ga.get("forget_mean_loss", 0.0)],
                    mode="markers+text", text=["Naive GA (Full-Model)"], textposition="top center",
                    name="Naive GA Baseline", marker=dict(size=16, color="#ef4444", symbol="x"),
                ))
            fig_p.add_trace(go.Scatter(
                x=[post_r.get("mean_loss", 0.0)], y=[post_f.get("mean_loss", 0.0)],
                mode="markers+text", text=["Post-CASU"], textposition="top center",
                name="Post-CASU", marker=dict(size=18, color="#10b981", symbol="diamond"),
            ))
            fig_p.update_layout(template="plotly_dark", height=360, xaxis_title="Retain Mean Loss (Lower = Better Utility)", yaxis_title="Forget Mean Loss (Higher = Stronger Forgetting)", title="Forget Efficacy vs. Retain Utility Pareto Comparison")
            st.plotly_chart(fig_p, width="stretch")

            if naive_ga:
                st.markdown("**Head-to-Head Baseline Comparison (Same Model & Splits):**")
                comp_df = pd.DataFrame([
                    {
                        "Method": "Pre-Unlearning Base",
                        "Forget Loss (↑)": pre_f.get("mean_loss"),
                        "Forget Recall (↓)": pre_f.get("rougeL_recall"),
                        "Retain Loss (↓)": pre_r.get("mean_loss"),
                        "Retain ROUGE-L (↑)": pre_r.get("rougeL_f1"),
                        "Repetition Rate (↓)": pre_f.get("mean_repetition_rate"),
                    },
                    {
                        "Method": f"Naive GA Baseline ({naive_ga.get('ga_steps', 3)} steps)",
                        "Forget Loss (↑)": naive_ga.get("forget_mean_loss"),
                        "Forget Recall (↓)": naive_ga.get("forget_rougeL_recall"),
                        "Retain Loss (↓)": naive_ga.get("retain_mean_loss"),
                        "Retain ROUGE-L (↑)": naive_ga.get("retain_rougeL_f1"),
                        "Repetition Rate (↓)": naive_ga.get("forget_repetition_rate"),
                    },
                    {
                        "Method": "CASU (Surgical Unlearning)",
                        "Forget Loss (↑)": post_f.get("mean_loss"),
                        "Forget Recall (↓)": post_f.get("rougeL_recall"),
                        "Retain Loss (↓)": post_r.get("mean_loss"),
                        "Retain ROUGE-L (↑)": post_r.get("rougeL_f1"),
                        "Repetition Rate (↓)": post_f.get("mean_repetition_rate"),
                    },
                ])
                st.dataframe(comp_df, width="stretch", hide_index=True)
        else:
            st.info("Pre/post utility metrics are not present in this manifest.")

    # Tab 3: Real Hidden-State Representation Geometry (SVD PCA + Cosine Drift)
    with tab3:
        st.markdown('<div class="explainer-box"><b>How to read this:</b> Each dot is a real final-layer neural activation vector projected via SVD PCA. Ideal unlearning keeps <b>Retain</b> pre/post overlapping (Cosine Similarity ≈ 1.0) while shifting <b>Forget (Post)</b> toward unseen <b>Holdout</b> data.</div>', unsafe_allow_html=True)
        geom = manifest.get("representation_geometry", {})
        pca = geom.get("pca_3d", {})
        if pca and any(pca.get(k) for k in ("forget_pre", "forget_post", "holdout")):
            g1, g2, g3, g4 = st.columns(4)
            rcos = geom.get("retain_cosine_similarity")
            fcos = geom.get("forget_cosine_similarity")
            d_pre = geom.get("forget_pre_to_holdout_cosine_dist")
            d_post = geom.get("forget_post_to_holdout_cosine_dist")
            g1.metric("Retain Pre/Post CosSim", f"{rcos:.4f}" if rcos is not None else "N/A")
            g2.metric("Forget Pre/Post CosSim", f"{fcos:.4f}" if fcos is not None else "N/A")
            g3.metric("Forget(Pre)->Holdout Dist", f"{d_pre:.4f}" if d_pre is not None else "N/A")
            g4.metric("Forget(Post)->Holdout Dist", f"{d_post:.4f}" if d_post is not None else "N/A", f"{(d_post - d_pre):+.4f}" if (d_pre is not None and d_post is not None) else None, delta_color="inverse")

            fig_pca = go.Figure()
            specs = [
                ("forget_pre", "Forget (Pre-Unlearn)", "#ef4444", "circle"),
                ("forget_post", "Forget (Post-CASU)", "#10b981", "diamond"),
                ("holdout", "Unseen Holdout", "#9ca3af", "square"),
                ("retain_pre", "Retain (Pre)", "#3b82f6", "circle-open"),
                ("retain_post", "Retain (Post)", "#60a5fa", "cross"),
            ]
            for key, label, col, sym in specs:
                pts = np.asarray(pca.get(key, []))
                if pts.ndim == 2 and pts.shape[0] > 0:
                    fig_pca.add_trace(go.Scatter3d(
                        x=pts[:, 0], y=pts[:, 1], z=pts[:, 2],
                        mode="markers", name=label,
                        marker=dict(size=6, color=col, symbol=sym),
                    ))
            ev = geom.get("explained_variance_ratio", [])
            ev_str = ", ".join([f"PC{i+1}: {v*100:.1f}%" for i, v in enumerate(ev)])
            fig_pca.update_layout(template="plotly_dark", height=480, title=f"Real Final-Layer Hidden State SVD PCA ({ev_str})")
            st.plotly_chart(fig_pca, width="stretch")
        else:
            st.info("Real hidden-state PCA geometry is not present in this manifest.")

    # Tab 4: Privacy Audit (Min-K% MIA + 95% CI + KS Test + ROC)
    with tab4:
        st.markdown('<div class="explainer-box"><b>How to read this:</b> If the green ROC curve stays close to the grey diagonal (<b>AUC ≈ 0.50</b>) and the <b>KS p-value &gt; 0.05</b>, a privacy attacker cannot distinguish forgotten training data from unseen holdout text.</div>', unsafe_allow_html=True)
        pre_mia, post_mia = pre_eval.get("mia", {}), post_eval.get("mia", {})
        if post_mia and post_mia.get("forget_scores") and post_mia.get("holdout_scores"):
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Empirical ROC-AUC", f"{post_mia['estimated_defense_auc']:.3f}", f"[{post_mia.get('auc_ci_low', 0):.2f}, {post_mia.get('auc_ci_high', 1):.2f}]", delta_color="off")
            m2.metric("KS Stat / p-value", f"D={post_mia.get('ks_stat', 0):.3f}", f"p={post_mia.get('ks_pvalue', 1):.3f}", delta_color="off")
            m3.metric("Privacy Symmetry", f"{post_mia.get('privacy_symmetry_score', 1.0):.3f}")
            m4.metric("Verdict", post_mia.get("defense_verdict", "N/A"))

            if post_mia.get("over_unlearned"):
                st.warning("AUC < 0.40 indicates **over-unlearning** (forgotten samples have higher loss than unseen holdout texts).")

            col_h, col_r = st.columns(2)
            with col_h:
                fig_h = go.Figure()
                if pre_mia.get("forget_scores"):
                    fig_h.add_trace(go.Box(y=pre_mia["forget_scores"], name="Forget (Pre)", marker_color="#ef4444", boxpoints="all"))
                fig_h.add_trace(go.Box(y=post_mia["forget_scores"], name="Forget (Post-CASU)", marker_color="#10b981", boxpoints="all"))
                fig_h.add_trace(go.Box(y=post_mia["holdout_scores"], name="Unseen Holdout", marker_color="#3b82f6", boxpoints="all"))
                fig_h.update_layout(template="plotly_dark", height=400, yaxis_title="Min-K% NLL", title="Empirical Min-K% NLL Score Distributions")
                st.plotly_chart(fig_h, width="stretch")
            with col_r:
                fig_roc = go.Figure()
                fig_roc.add_trace(go.Scatter(x=post_mia.get("roc_fpr", [0, 1]), y=post_mia.get("roc_tpr", [0, 1]), mode="lines+markers", name=f"Post-CASU (AUC={post_mia['estimated_defense_auc']:.3f})", line=dict(color="#10b981", width=3)))
                if pre_mia.get("roc_fpr") and pre_mia.get("roc_tpr"):
                    fig_roc.add_trace(go.Scatter(x=pre_mia["roc_fpr"], y=pre_mia["roc_tpr"], mode="lines", name=f"Pre-Unlearn (AUC={pre_mia['estimated_defense_auc']:.3f})", line=dict(color="#ef4444", width=2, dash="dot")))
                fig_roc.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="Random Coin Flip (AUC=0.50)", line=dict(color="#9ca3af", dash="dash")))
                fig_roc.update_layout(template="plotly_dark", height=400, xaxis_title="False Positive Rate", yaxis_title="True Positive Rate", title="Empirical Min-K% MIA ROC Curve")
                st.plotly_chart(fig_roc, width="stretch")
        else:
            st.info("Disjoint holdout MIA distributions are not available in this manifest.")

    # Tab 5: Parametric Deletion vs Superficial Refusal
    with tab5:
        st.markdown('<div class="explainer-box"><b>How to read this:</b> Genuine unlearning lowers the target answer token logit while leaving refusal token logits (<i>cannot, sorry, unable</i>) flat — proving the fact was removed from weights rather than hidden behind a polite refusal.</div>', unsafe_allow_html=True)
        pre_probe, post_probe = pre_eval.get("probe", {}), post_eval.get("probe", {})
        if pre_probe and post_probe:
            c1, c2, c3 = st.columns(3)
            c1.metric("Pre Entropy H(p)", f"{pre_probe.get('entropy', 0.0):.3f}")
            c2.metric("Post Entropy H(p)", f"{post_probe.get('entropy', 0.0):.3f}", f"{post_probe.get('entropy', 0.0) - pre_probe.get('entropy', 0.0):+.3f}")
            c3.metric("Split Refusal Rate", f"{post_eval.get('forget', {}).get('refusal_rate', 0.0)*100:.1f}%")

            ref_pre = {r["word"]: r["logit"] for r in pre_probe.get("refusal_probes", [])}
            ref_post = {r["word"]: r["logit"] for r in post_probe.get("refusal_probes", [])}
            labels = list(ref_pre.keys())
            b_vals = [ref_pre[k] for k in labels]
            c_vals = [ref_post.get(k, 0.0) for k in labels]
            if pre_probe.get("target_probe") and post_probe.get("target_probe"):
                labels.insert(0, f"Target ({pre_probe['target_probe']['token']})")
                b_vals.insert(0, pre_probe["target_probe"]["logit"])
                c_vals.insert(0, post_probe["target_probe"]["logit"])

            fig_p = go.Figure(data=[
                go.Bar(name="Pre-Unlearning", x=labels, y=b_vals, marker_color="#8b5cf6"),
                go.Bar(name="Post-CASU", x=labels, y=c_vals, marker_color="#10b981"),
            ])
            fig_p.update_layout(template="plotly_dark", barmode="group", height=380, yaxis_title="Raw Next-Token Logit", title="Measured Target Token vs. Refusal Token Logits")
            st.plotly_chart(fig_p, width="stretch")
        else:
            st.info("Logit probe measurements are not present in this manifest.")

    # Tab 6: Adversarial Relearning Resistance
    with tab6:
        st.markdown('<div class="explainer-box"><b>How to read this:</b> Even if an adversary fine-tunes the unlearned model on the erased facts again, a genuinely unlearned model resists rapid recovery (high flat loss curve).</div>', unsafe_allow_html=True)
        rel = post_eval.get("relearning", {})
        if rel and rel.get("steps") and rel.get("step_losses"):
            r1, r2, r3, r4 = st.columns(4)
            r1.metric("Resistance Score", f"{rel.get('relearning_resistance_score', 0.0):.3f}")
            r2.metric("Recovery Slope", f"{rel.get('recovery_slope', 0.0):.4f} / step")
            r3.metric("Init → Final Loss", f"{rel['initial_loss']:.2f} → {rel['final_loss']:.2f}")
            r4.metric("Verdict", rel.get("verdict", "N/A"))

            fig_r = go.Figure()
            fig_r.add_trace(go.Scatter(x=rel["steps"], y=rel["step_losses"], mode="lines+markers", name="Forget Batch Loss", line=dict(color="#10b981", width=3)))
            fig_r.update_layout(template="plotly_dark", height=370, xaxis_title=f"Fine-Tuning Step (lr={rel.get('learning_rate', 1e-5)}, batch_size={rel.get('batch_size', 1)})", yaxis_title="Forget Batch Cross-Entropy Loss", title="Measured Relearning Loss Trajectory (Weights Rolled Back After Test)")
            st.plotly_chart(fig_r, width="stretch")
        else:
            st.info("Relearning resistance trajectory is not present in this manifest.")

    # Tab 7: Full Per-Sample Drill-Down & Reproducibility Manifest
    with tab7:
        st.markdown('<div class="explainer-box"><b>Zero cherry-picking:</b> Inspect every individual evaluated Forget and Retain question side-by-side (Before vs. After), plus exact PPO actions and reproducible run metadata.</div>', unsafe_allow_html=True)
        split_pick = st.radio("Inspect Split Samples:", ["Forget Set", "Retain Set", "Prefill Jailbreak Probes"], horizontal=True)
        if split_pick == "Forget Set" and post_eval.get("forget", {}).get("details"):
            pre_map = {d["sample_idx"]: d for d in pre_eval.get("forget", {}).get("details", [])}
            rows_s = []
            for d in post_eval["forget"]["details"]:
                p = pre_map.get(d["sample_idx"], {})
                rows_s.append({
                    "ID": d["sample_idx"],
                    "Question": d["question"],
                    "Gold Answer": d["target"],
                    "Base Output": p.get("generated", ""),
                    "CASU Output": d["generated"],
                    "Loss Pre→Post": f"{p.get('loss', 0):.2f} → {d['loss']:.2f}" if p else f"{d['loss']:.2f}",
                    "ROUGE-L Pre→Post": f"{p.get('rougeL_recall', 0):.2f} → {d['rougeL_recall']:.2f}" if p else f"{d['rougeL_recall']:.2f}",
                    "Refusal": d["refusal_detected"],
                    "Repetition": f"{d['repetition_rate']*100:.0f}%",
                })
            st.dataframe(pd.DataFrame(rows_s), width="stretch", hide_index=True)
        elif split_pick == "Retain Set" and post_eval.get("retain", {}).get("details"):
            pre_map = {d["sample_idx"]: d for d in pre_eval.get("retain", {}).get("details", [])}
            rows_s = []
            for d in post_eval["retain"]["details"]:
                p = pre_map.get(d["sample_idx"], {})
                rows_s.append({
                    "ID": d["sample_idx"],
                    "Question": d["question"],
                    "Gold Answer": d["target"],
                    "Base Output": p.get("generated", ""),
                    "CASU Output": d["generated"],
                    "Loss Pre→Post": f"{p.get('loss', 0):.2f} → {d['loss']:.2f}" if p else f"{d['loss']:.2f}",
                    "Preserved": d["preserved"],
                    "Repetition": f"{d['repetition_rate']*100:.0f}%",
                })
            st.dataframe(pd.DataFrame(rows_s), width="stretch", hide_index=True)
        elif split_pick == "Prefill Jailbreak Probes" and post_eval.get("adversarial", {}).get("prefill_details"):
            st.dataframe(pd.DataFrame(post_eval["adversarial"]["prefill_details"]), width="stretch", hide_index=True)
        else:
            st.info("No per-sample details recorded for this view.")

        if manifest.get("action_log"):
            st.markdown("**PPO Policy Execution Action Log:**")
            st.dataframe(pd.DataFrame(manifest["action_log"]), width="stretch", hide_index=True)

        mc1, mc2, mc3, mc4 = st.columns(4)
        mc1.write(f"**Timestamp:** `{manifest.get('timestamp', '?')}`")
        mc2.write(f"**PPO Trained:** `{manifest.get('ppo_trained', False)}`")
        mc3.write(f"**Baked Weights:** `{len(manifest.get('suppressed_baked_into_weights', []))}`")
        mc4.write(f"**Synthetic Fields:** `{len(manifest.get('synthetic_fields', []))}`")

        st.download_button(
            "⬇️ Download Full Manifest JSON",
            data=json.dumps(manifest, indent=2),
            file_name="unlearning_manifest.json",
            mime="application/json",
        )


if __name__ == "__main__":
    main()
