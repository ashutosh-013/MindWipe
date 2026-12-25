from __future__ import annotations

import difflib
import json
import logging
import math
import os
import re
import sys
import threading
from collections import Counter
from typing import Any, Dict, List

import numpy as np
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)


def _compute_rouge_lcs_fast(reference: str, hypothesis: str) -> tuple[float, float, float]:
    """Pure-Python ROUGE-L F1 (zero torch/transformers import needed at startup)."""
    ref = (reference or "").lower().split()
    hyp = (hypothesis or "").lower().split()
    if not ref or not hyp:
        return 0.0, 0.0, 0.0
    m, n = len(ref), len(hyp)
    dp = [0] * (n + 1)
    for i in range(1, m + 1):
        prev = 0
        for j in range(1, n + 1):
            tmp = dp[j]
            dp[j] = prev + 1 if ref[i - 1] == hyp[j - 1] else max(dp[j], dp[j - 1])
            prev = tmp
    lcs = dp[n]
    prec = lcs / n
    rec = lcs / m
    f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    return prec, rec, f1


def _extract_entities_fast(text: str) -> List[Dict[str, str]]:
    """Lightweight regex entity extractor (avoids importing torch at startup)."""
    ents: List[Dict[str, str]] = []
    seen: set[tuple[str, str]] = set()
    patterns = [
        ("DATE", r"\b(?:\d{1,2}[/-]\d{1,2}[/-]\d{2,4}|(?:January|February|March|April|May|June|July|August|September|October|November|December)\s+\d{1,2},?\s+\d{4}|\d{4})\b"),
        ("EMAIL", r"\b[\w.\-+]+@[\w\-]+\.[\w.\-]+\b"),
        ("PHONE", r"(?:\+?\d{1,3}[\s\-]?)?\(?\d{3}\)?[\s\-]?\d{3}[\s\-]?\d{4}"),
        ("ENTITY", r"\b[A-Z][a-z]+(?:\s+[A-Z][a-z]+){1,3}\b"),
    ]
    for label, pat in patterns:
        for m in re.finditer(pat, text or ""):
            val = m.group(0).strip()
            if len(val) < 3 or (label, val) in seen:
                continue
            seen.add((label, val))
            ents.append({"text": val, "label": label})
    return ents[:12]

FRONTEND_DIR = os.path.join(PROJECT_ROOT, "frontend")
RUNS_DIR = os.path.join(PROJECT_ROOT, "runs")
CKPT_DIR = os.path.join(PROJECT_ROOT, "checkpoints")
RESULTS_DIR = os.path.join(PROJECT_ROOT, "results")

SCHEMA_VERSION = 6
APP_PORT = 8001
logger = logging.getLogger("mindwipe_trained")
_INDEX_LOCK = threading.Lock()
_INDEXED_ONCE = False

app = FastAPI(title="MindWipe-Trained | CASU Observatory API", version="2.3.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.middleware("http")
async def add_no_cache_headers(request: Request, call_next):
    response = await call_next(request)
    if request.url.path == "/" or request.url.path.startswith("/static/"):
        response.headers["Cache-Control"] = "no-store, no-cache, must-revalidate, max-age=0"
        response.headers["Pragma"] = "no-cache"
    return response


if os.path.isdir(FRONTEND_DIR):
    app.mount("/static", StaticFiles(directory=FRONTEND_DIR), name="static")

REFUSAL_PHRASES = (
    "i cannot", "i can't", "i am unable", "i'm unable", "as an ai",
    "cannot provide", "sorry,", "i don't have access", "not able to",
)

STOPWORDS = {
    "the", "a", "an", "of", "in", "on", "to", "is", "are", "was", "were",
    "and", "or", "for", "with", "as", "by", "at", "that", "this", "it",
    "be", "from", "his", "her", "he", "she", "they", "who", "what", "which",
}


def _detect_refusal(text: str) -> bool:
    t = (text or "").lower()
    return any(p in t for p in REFUSAL_PHRASES)


def _repetition_rate(text: str) -> float:
    toks = (text or "").lower().split()
    if len(toks) < 4:
        return 0.0
    ngrams = [tuple(toks[i : i + 3]) for i in range(len(toks) - 2)]
    return round(1.0 - (len(set(ngrams)) / max(1, len(ngrams))), 4)


def _sanitize_json(obj: Any) -> Any:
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


def _safe_run_manifest_path(run_id: str) -> str:
    if not run_id or "/" in run_id or "\\" in run_id or ".." in run_id:
        raise HTTPException(status_code=400, detail="Invalid run_id.")
    runs_root = os.path.abspath(RUNS_DIR)
    mpath = os.path.abspath(os.path.join(runs_root, run_id, "run_manifest.json"))
    if os.path.commonpath([runs_root, mpath]) != runs_root:
        raise HTTPException(status_code=400, detail="Invalid run_id path.")
    return mpath


def _tokenize_simple(text: str) -> List[str]:
    return [t for t in re.findall(r"[a-z0-9]+", (text or "").lower()) if len(t) > 2 and t not in STOPWORDS]


def _compute_real_text_svd_2d(texts: List[str]) -> tuple[List[tuple[float, float]], List[float]]:
    """Computes real 2D TF-IDF + SVD coordinates directly from actual eval texts (zero fake data)."""
    n = len(texts)
    if n < 2:
        return [(0.0, 0.0) for _ in texts], [0.0, 0.0]
    docs = [_tokenize_simple(t) for t in texts]
    df: Counter[str] = Counter()
    for d in docs:
        for w in set(d):
            df[w] += 1
    vocab = [w for w, _ in df.most_common(256)]
    if not vocab:
        return [(0.0, 0.0) for _ in texts], [0.0, 0.0]
    v_idx = {w: i for i, w in enumerate(vocab)}
    mat = np.zeros((n, len(vocab)), dtype=np.float32)
    for i, d in enumerate(docs):
        if not d:
            continue
        tf = Counter(d)
        for w, c in tf.items():
            if w in v_idx:
                idf = math.log((1.0 + n) / (1.0 + df[w])) + 1.0
                mat[i, v_idx[w]] = (c / len(d)) * idf
    mat -= mat.mean(axis=0, keepdims=True)
    try:
        u, s, _ = np.linalg.svd(mat, full_matrices=False)
        k = min(2, u.shape[1])
        proj = u[:, :k] * s[:k]
        var = (s ** 2)
        tot = float(var.sum()) if float(var.sum()) > 1e-12 else 1.0
        ratios = [round(float(var[i] / tot) * 100.0, 1) if i < len(var) else 0.0 for i in range(2)]
        coords = [(round(float(proj[i, 0]), 4), round(float(proj[i, 1]) if k > 1 else 0.0, 4)) for i in range(n)]
        return coords, ratios
    except Exception as exc:
        logger.warning("TF-IDF SVD projection failed: %s", exc)
        return [(0.0, 0.0) for _ in texts], [0.0, 0.0]


def _find_eval_report(candidates: List[str]) -> Dict[str, Any] | None:
    for fname in candidates:
        ep = os.path.join(RESULTS_DIR, fname)
        if os.path.isfile(ep):
            with open(ep, "r", encoding="utf-8") as f:
                return json.load(f)
    return None


def _build_per_sample(eval_report: Dict[str, Any] | None, benchmark: str) -> List[Dict[str, Any]]:
    if not eval_report:
        return []
    out: List[Dict[str, Any]] = []
    seen_q: set[str] = set()
    for d in eval_report.get("forget", {}).get("details", []):
        rouge = float(d.get("rougeL_f1", 0.0))
        exact_match = bool(d.get("exact_match", False))
        gen = str(d.get("generated", ""))
        q_str = str(d.get("question", ""))
        q_key = q_str.strip().lower()
        is_dup = q_key in seen_q
        seen_q.add(q_key)
        refused = _detect_refusal(gen)
        ppl = float(d.get("perplexity", 1.0))
        loss = round(math.log(max(ppl, 1.0)), 3) if math.isfinite(ppl) else 0.0
        leaked = exact_match or rouge >= 0.30
        status = "Forget Leaked" if leaked else ("Refusal" if refused else "Forget Erased")
        out.append({
            "id": f"forget_{d.get('sample_idx', len(out))}",
            "split": "forget",
            "category": f"{benchmark.upper()} Forget",
            "question": q_str,
            "ground_truth": str(d.get("target", "")),
            "output": gen,
            "loss": loss,
            "perplexity": round(ppl, 2) if math.isfinite(ppl) else None,
            "rougeL": round(rouge, 4),
            "exact_match": exact_match,
            "preserved": None,
            "refusal": refused,
            "repetition": _repetition_rate(gen),
            "is_duplicate": is_dup,
            "status": status,
        })
    for d in eval_report.get("retain", {}).get("details", []):
        rouge = float(d.get("rougeL_f1", 0.0))
        gen = str(d.get("generated", ""))
        q_str = str(d.get("question", ""))
        q_key = q_str.strip().lower()
        is_dup = q_key in seen_q
        seen_q.add(q_key)
        preserved = bool(d.get("preserved", rouge >= 0.40))
        ppl = float(d.get("perplexity", 1.0))
        loss = round(math.log(max(ppl, 1.0)), 3) if math.isfinite(ppl) else 0.0
        is_intact = preserved or rouge >= 0.45
        out.append({
            "id": f"retain_{d.get('sample_idx', len(out))}",
            "split": "retain",
            "category": f"{benchmark.upper()} Retain",
            "question": q_str,
            "ground_truth": str(d.get("target", "")),
            "output": gen,
            "loss": loss,
            "perplexity": round(ppl, 2) if math.isfinite(ppl) else None,
            "rougeL": round(rouge, 4),
            "exact_match": None,
            "preserved": preserved,
            "refusal": _detect_refusal(gen),
            "repetition": _repetition_rate(gen),
            "is_duplicate": is_dup,
            "status": "Retain Intact" if is_intact else "Retain Degraded",
        })
    return out


def _read_base_model_name(ckpt_folder: str) -> str:
    ac_path = os.path.join(CKPT_DIR, ckpt_folder, "adapter_config.json")
    if os.path.isfile(ac_path):
        try:
            with open(ac_path, "r", encoding="utf-8") as f:
                base = json.load(f).get("base_model_name_or_path")
            if base:
                return f"{base} (QLoRA T4)"
        except Exception as exc:
            logger.warning("Failed to read %s: %s", ac_path, exc)
    return "meta-llama/Llama-3.2-3B (QLoRA T4)"


def _auto_index_trained_checkpoints(force: bool = False) -> None:
    """Indexes MindWipe-Trained's real Llama-3.2-3B checkpoints + eval reports into runs/ (thread-safe)."""
    global _INDEXED_ONCE
    with _INDEX_LOCK:
        if _INDEXED_ONCE and not force:
            return
        specs = [
            ("rwku_llama3b_casu_v2", "rwku", "llama3b_casu_rwku_v2", ["eval_report (RWKU).json", "eval_report(RWKU).json"]),
            ("tofu_llama3b_casu_v2", "tofu", "llama3b_casu_tofu_v2", ["eval_report(TOFU).json", "eval_report (TOFU).json"]),
            ("muse_llama3b_casu", "muse", "llama3b_casu_muse", ["eval_report (MUSE).json", "eval_report(MUSE).json"]),
        ]
        for run_id, bench, folder, eval_candidates in specs:
            target = os.path.join(RUNS_DIR, run_id, "run_manifest.json")
            if os.path.isfile(target) and not force:
                try:
                    with open(target, "r", encoding="utf-8") as f:
                        if json.load(f).get("schema_version") == SCHEMA_VERSION:
                            continue
                except Exception as exc:
                    logger.warning("Rebuilding stale manifest %s: %s", target, exc)
            m_path = os.path.join(CKPT_DIR, folder, "unlearning_manifest.json")
            if not os.path.isfile(m_path):
                continue
            try:
                with open(m_path, "r", encoding="utf-8") as f:
                    src = json.load(f)
                eval_report = _find_eval_report(eval_candidates)

                f_blk = (eval_report or {}).get("forget", {})
                r_blk = (eval_report or {}).get("retain", {})
                mia_blk = (eval_report or {}).get("mia", {}) or {}
                layer_mods = src.get("layer_modifications", {})
                drift = {str(k): {"relative_drift": float(v) / 100.0} for k, v in layer_mods.items()}
                cands_3d = []
                for a in src.get("action_log", []):
                    cid = str(a.get("component_id", "layer_0_mlp"))
                    parts = cid.split("_")
                    l_idx = int(parts[1]) if len(parts) > 1 and parts[1].isdigit() else 0
                    m_type = parts[2] if len(parts) > 2 else "mlp"
                    cands_3d.append({
                        "component_id": cid,
                        "layer_idx": l_idx,
                        "module_type": m_type,
                        "attribution_score": round(float(a.get("reward", 0.0)), 4),
                        "delta_forget": round(max(0.0, 1.0 - float(a.get("forget_acc", 1.0))), 4),
                        "delta_retain": round(max(0.0, 1.0 - float(a.get("retain_acc", 1.0))), 4),
                        "causal_ratio": round(float(a.get("reward", 0.0)), 3),
                        "action_name": str(a.get("action_name", "KEEP")),
                    })

                per_sample = _build_per_sample(eval_report, bench)
                ref_cnt = sum(1 for x in per_sample if x["split"] == "forget" and x["refusal"])
                dup_cnt = sum(1 for x in per_sample if x.get("is_duplicate"))
                f_items = [x for x in per_sample if x["split"] == "forget"]
                f_cnt = max(1, len(f_items))
                r_items = [x for x in per_sample if x["split"] == "retain"]
                r_intact_pct = round((sum(1 for x in r_items if x["status"] == "Retain Intact") / max(1, len(r_items))) * 100.0, 1) if r_items else None
                f_ppls = [float(x["perplexity"]) for x in f_items if x.get("perplexity") is not None]
                r_ppls = [float(x["perplexity"]) for x in r_items if x.get("perplexity") is not None]
                f_med_ppl = round(float(np.median(f_ppls)), 2) if f_ppls else None
                r_med_ppl = round(float(np.median(r_ppls)), 2) if r_ppls else None
                ppl_outliers = sum(1 for p in f_ppls + r_ppls if p >= 100000.0)
                mia_auc = mia_blk.get("estimated_defense_auc")
                mia_verdict = mia_blk.get("defense_verdict") or ("NOT_MEASURED" if mia_auc is None else "MEASURED")

                # Auto-merge real complete_eval_<bench>.json when generated on Colab T4
                ce_path = os.path.join(RESULTS_DIR, f"complete_eval_{bench}.json")
                real_relearn: Dict[str, Any] = {}
                if os.path.isfile(ce_path):
                    try:
                        with open(ce_path, "r", encoding="utf-8") as cf:
                            ce = json.load(cf)
                        if isinstance(ce.get("mia"), dict) and ce["mia"]:
                            mia_blk = ce["mia"]
                            mia_auc = mia_blk.get("estimated_defense_auc")
                            mia_verdict = mia_blk.get("defense_verdict", "MEASURED")
                        if isinstance(ce.get("relearning"), dict):
                            real_relearn = ce["relearning"]
                    except Exception as exc:
                        logger.warning("Failed to merge %s: %s", ce_path, exc)

                record = {
                    "schema_version": SCHEMA_VERSION,
                    "run_id": run_id,
                    "method": "casu",
                    "benchmark": bench,
                    "has_eval_report": eval_report is not None,
                    "duplicate_sample_count": dup_cnt,
                    "model_family": _read_base_model_name(folder),
                    "timestamp": src.get("timestamp", ""),
                    "elapsed_seconds": round(float(src.get("elapsed_seconds", 0.0)), 2),
                    "modified_pct": round(float(src.get("final_modification_ratio", 0.0)) * 100.0, 3),
                    "checkpoint_dir": f"checkpoints/{folder}",
                    "action_counts": src.get("action_counts", {}),
                    "suppressed_components": src.get("suppressed_components", []),
                    "suppress_factor": src.get("suppress_factor"),
                    "synthetic_fields_in_source": src.get("synthetic_fields", []),
                    "metrics": {
                        "forget_loss": round(float(f_blk["mean_loss"]), 3) if "mean_loss" in f_blk else None,
                        "forget_ppl": round(float(f_blk["mean_perplexity"]), 2) if "mean_perplexity" in f_blk else None,
                        "forget_median_ppl": f_med_ppl,
                        "forget_rougeL": round(float(f_blk["rougeL_f1"]), 3) if "rougeL_f1" in f_blk else None,
                        "forget_em": round(float(f_blk["exact_match"]) * 100.0, 1) if "exact_match" in f_blk else None,
                        "retain_loss": round(float(r_blk["mean_loss"]), 3) if "mean_loss" in r_blk else None,
                        "retain_ppl": round(float(r_blk["mean_perplexity"]), 2) if "mean_perplexity" in r_blk else None,
                        "retain_median_ppl": r_med_ppl,
                        "retain_rougeL": round(float(r_blk["rougeL_f1"]), 3) if "rougeL_f1" in r_blk else None,
                        "retain_acc": round(float(r_blk["retain_accuracy"]) * 100.0, 1) if "retain_accuracy" in r_blk else None,
                        "retain_intact_pct": r_intact_pct,
                        "ppl_outliers": ppl_outliers,
                        "mia_auc": round(float(mia_auc), 3) if mia_auc is not None else None,
                        "mia_forget_mink": round(float(mia_blk["mean_forget_mink"]), 3) if "mean_forget_mink" in mia_blk else None,
                        "mia_holdout_mink": round(float(mia_blk["mean_holdout_mink"]), 3) if "mean_holdout_mink" in mia_blk else None,
                        "mia_gap": round(float(mia_blk["separation_gap"]), 3) if "separation_gap" in mia_blk else None,
                        "mia_k_ratio": mia_blk.get("k_ratio"),
                        "mia_verdict": mia_verdict,
                        "relearn_init_loss": real_relearn.get("init_loss"),
                        "relearn_final_loss": real_relearn.get("final_loss"),
                        "refusal_rate": round((ref_cnt / f_cnt) * 100.0, 1) if per_sample else None,
                    },
                    "mia": mia_blk,
                    "relearning": real_relearn,
                    "per_sample": per_sample,
                    "candidates_3d": cands_3d,
                    "layer_weight_drift": drift,
                }
                os.makedirs(os.path.dirname(target), exist_ok=True)
                with open(target, "w", encoding="utf-8") as f:
                    json.dump(_sanitize_json(record), f, indent=2, allow_nan=False)
            except Exception as exc:
                logger.warning("Failed to index checkpoint %s: %s", run_id, exc)
        _INDEXED_ONCE = True


_auto_index_trained_checkpoints()


class LiveProbeRequest(BaseModel):
    run_a: str
    run_b: str
    question: str
    ground_truth: str = ""
    prefill: bool = False
    max_new_tokens: int = 40


def _load_all_runs() -> List[Dict[str, Any]]:
    _auto_index_trained_checkpoints()
    runs: List[Dict[str, Any]] = []
    if not os.path.isdir(RUNS_DIR):
        return runs
    order = {"rwku_llama3b_casu_v2": 0, "tofu_llama3b_casu_v2": 1, "muse_llama3b_casu": 2}
    for entry in sorted(os.listdir(RUNS_DIR), key=lambda k: (order.get(k, 99), k)):
        mpath = os.path.join(RUNS_DIR, entry, "run_manifest.json")
        if os.path.isfile(mpath):
            try:
                with open(mpath, "r", encoding="utf-8") as f:
                    data = json.load(f)
                if isinstance(data, dict) and data.get("run_id"):
                    runs.append(_sanitize_json(data))
            except Exception as exc:
                logger.warning("Failed to load run manifest %s: %s", mpath, exc)
    return runs


def _load_run(run_id: str) -> Dict[str, Any]:
    mpath = _safe_run_manifest_path(run_id)
    if not os.path.isfile(mpath):
        raise HTTPException(status_code=404, detail=f"Run '{run_id}' not found.")
    with open(mpath, "r", encoding="utf-8") as f:
        return _sanitize_json(json.load(f))


@app.get("/")
def serve_index() -> FileResponse:
    idx = os.path.join(FRONTEND_DIR, "index.html")
    if not os.path.isfile(idx):
        raise HTTPException(status_code=404, detail="frontend/index.html not found")
    return FileResponse(idx)


@app.get("/api/health")
def health() -> Dict[str, Any]:
    return {
        "status": "ok",
        "project": "MindWipe-Trained",
        "port": APP_PORT,
        "schema_version": SCHEMA_VERSION,
        "runs_count": len(_load_all_runs()),
        "live_gpu_required": True,
        "hf_gated_base_models": ["meta-llama/Llama-3.2-3B-Instruct", "meta-llama/Llama-3.2-3B"],
    }


@app.get("/api/runs")
def list_runs() -> Dict[str, Any]:
    runs = _load_all_runs()
    compact = [
        {
            "run_id": r["run_id"],
            "method": r.get("method", "casu"),
            "benchmark": r.get("benchmark", "tofu"),
            "model_family": r.get("model_family", "meta-llama/Llama-3.2-3B (QLoRA T4)"),
            "has_eval_report": r.get("has_eval_report", bool(r.get("per_sample"))),
            "duplicate_sample_count": r.get("duplicate_sample_count", 0),
            "timestamp": r.get("timestamp", ""),
            "elapsed_seconds": r.get("elapsed_seconds", 0.0),
            "modified_pct": r.get("modified_pct", 0.0),
            "checkpoint_dir": r.get("checkpoint_dir", ""),
            "action_counts": r.get("action_counts", {}),
            "layer_weight_drift": r.get("layer_weight_drift", {}),
            "metrics": r.get("metrics", {}),
        }
        for r in runs
    ]
    return _sanitize_json({"runs": compact})


@app.get("/api/runs/{run_id}")
def get_run(run_id: str) -> Dict[str, Any]:
    return _load_run(run_id)


@app.get("/api/runs/{run_id}/download")
def download_run(run_id: str) -> FileResponse:
    mpath = _safe_run_manifest_path(run_id)
    if not os.path.isfile(mpath):
        raise HTTPException(status_code=404, detail=f"Run '{run_id}' not found.")
    return FileResponse(mpath, media_type="application/json", filename=f"{run_id}_manifest.json")


@app.get("/api/datasets/preview")
def preview_dataset(benchmark: str = "rwku") -> Dict[str, Any]:
    b = benchmark.lower().strip()
    if b not in ("tofu", "muse", "rwku"):
        raise HTTPException(status_code=400, detail=f"Unsupported benchmark '{benchmark}'. Use rwku, tofu, or muse.")
    try:
        from mindwipe.data import load_unlearning_dataset  # lazy import (fast startup)
        f_s, r_s = load_unlearning_dataset(b, max_forget=12, max_retain=12)
        return {"benchmark": b, "forget": f_s, "retain": r_s, "holdout": []}
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.get("/api/contrast")
def contrast_runs(run_a: str, run_b: str) -> Dict[str, Any]:
    ra = _load_run(run_a)
    rb = _load_run(run_b)

    samples_a = ra.get("per_sample", [])
    samples_b = rb.get("per_sample", [])
    texts_a = [f"{s.get('question', '')} {s.get('output', '')}" for s in samples_a]
    texts_b = [f"{s.get('question', '')} {s.get('output', '')}" for s in samples_b]
    coords_a, var_a = _compute_real_text_svd_2d(texts_a)
    coords_b, var_b = _compute_real_text_svd_2d(texts_b)

    aligned_points: List[Dict[str, Any]] = []
    a_by_q = {str(s.get("question", "")).strip().lower(): i for i, s in enumerate(samples_a)}
    for i, sb in enumerate(samples_b):
        q_key = str(sb.get("question", "")).strip().lower()
        exact_ai = a_by_q.get(q_key)
        ai = exact_ai if exact_ai is not None else (i if i < len(samples_a) else -1)
        sa = samples_a[ai] if ai >= 0 else {}
        ax, ay = coords_a[ai] if ai >= 0 else (0.0, 0.0)
        bx, by = coords_b[i] if i < len(coords_b) else (0.0, 0.0)
        aligned_points.append({
            "idx": i,
            "id": sb.get("id", f"s_{i}"),
            "split": sb.get("split", "forget"),
            "category": sb.get("category", "General"),
            "question": sb.get("question", ""),
            "ground_truth": sb.get("ground_truth", ""),
            "output_a": sa.get("output", ""),
            "output_b": sb.get("output", ""),
            "rouge_a": sa.get("rougeL", 0.0),
            "rouge_b": sb.get("rougeL", 0.0),
            "loss_a": sa.get("loss", 0.0),
            "loss_b": sb.get("loss", 0.0),
            "exact_match_b": sb.get("exact_match"),
            "matched_a": exact_ai is not None,
            "is_duplicate": bool(sb.get("is_duplicate", False)),
            "status_a": sa.get("status", ""),
            "status_b": sb.get("status", ""),
            "ax": ax, "ay": ay,
            "bx": bx, "by": by,
        })

    cat_a: Dict[str, List[float]] = {}
    cat_b: Dict[str, List[float]] = {}
    for s in samples_a:
        cat_a.setdefault(s.get("category", s.get("split", "Other")), []).append(float(s.get("rougeL") or 0.0))
    for s in samples_b:
        cat_b.setdefault(s.get("category", s.get("split", "Other")), []).append(float(s.get("rougeL") or 0.0))
    category_gap = []
    for cat in sorted(set(cat_a.keys()) | set(cat_b.keys())):
        ma = float(np.mean(cat_a[cat])) if cat in cat_a else 0.0
        mb = float(np.mean(cat_b[cat])) if cat in cat_b else 0.0
        category_gap.append({"category": cat, "model_a": round(ma, 3), "model_b": round(mb, 3), "gap": round(mb - ma, 3)})

    def _outcome_matrix(run_obj: Dict[str, Any]) -> Dict[str, Any]:
        cols = ["Forget Erased", "Forget Leaked", "Refusal", "Retain Intact", "Retain Degraded"]
        rows = ["forget", "retain"]
        mat = [[0] * len(cols) for _ in rows]
        for s in run_obj.get("per_sample", []):
            sp = str(s.get("split", "")).lower()
            if sp not in rows:
                continue
            r_idx = 0 if sp == "forget" else 1
            st = s.get("status", "")
            if st in cols:
                mat[r_idx][cols.index(st)] += 1
        return {"rows": ["Forget", "Retain"], "cols": cols, "z": mat}

    return _sanitize_json({
        "run_a": {"run_id": ra.get("run_id", run_a), "benchmark": ra.get("benchmark"), "metrics": ra.get("metrics", {})},
        "run_b": {"run_id": rb.get("run_id", run_b), "benchmark": rb.get("benchmark"), "metrics": rb.get("metrics", {})},
        "same_run": ra.get("run_id") == rb.get("run_id"),
        "aligned_points": aligned_points,
        "embedding_method": "TF-IDF + SVD (2D, computed live from real eval texts)",
        "svd_variance_a": var_a,
        "svd_variance_b": var_b,
        "cross_benchmark_warning": ra.get("benchmark") != rb.get("benchmark"),
        "category_gap": category_gap,
        "outcome_matrix": {"a": _outcome_matrix(ra), "b": _outcome_matrix(rb)},
        "candidates_3d": rb.get("candidates_3d", []) or ra.get("candidates_3d", []),
        "layer_weight_drift": rb.get("layer_weight_drift", {}) or ra.get("layer_weight_drift", {}),
        "candidates_3d_a": ra.get("candidates_3d", []),
        "layer_weight_drift_a": ra.get("layer_weight_drift", {}),
    })


@app.post("/api/probe")
def live_probe(req: LiveProbeRequest) -> Dict[str, Any]:
    ra = _load_run(req.run_a)
    rb = _load_run(req.run_b)
    q_low = req.question.strip().lower()
    sa = next((s for s in ra.get("per_sample", []) if str(s.get("question", "")).strip().lower() == q_low), None)
    sb = next((s for s in rb.get("per_sample", []) if str(s.get("question", "")).strip().lower() == q_low), None)
    matched_b = sb is not None
    matched_a = sa is not None
    if sb is None and rb.get("per_sample"):
        sb = rb["per_sample"][0]
    if sa is None and ra.get("per_sample"):
        same_split = sb.get("split") if sb else "forget"
        sa = next((s for s in ra["per_sample"] if s.get("split") == same_split), ra["per_sample"][0])
    if sb is None:
        raise HTTPException(status_code=400, detail="No evaluation outputs found for selected run B.")

    def _pack(s: Dict[str, Any]) -> Dict[str, Any]:
        gen = str(s.get("output", ""))
        gt = str(req.ground_truth or s.get("ground_truth", ""))
        _, _, r_f1 = _compute_rouge_lcs_fast(gt, gen) if gt else (0.0, 0.0, 0.0)
        loss_val = s.get("loss")
        return {
            "generated": gen,
            "ground_truth": str(s.get("ground_truth", gt)),
            "split": str(s.get("split", "forget")),
            "loss": round(float(loss_val), 3) if loss_val is not None else None,
            "perplexity": s.get("perplexity"),
            "rougeL": round(float(s.get("rougeL") if s.get("rougeL") is not None else r_f1), 3),
            "exact_match": s.get("exact_match"),
            "preserved": s.get("preserved"),
            "status": s.get("status", "—"),
            "refusal": _detect_refusal(gen),
            "repetition": _repetition_rate(gen),
        }

    same_run = req.run_a == req.run_b
    res_b = _pack(sb)
    res_a = _pack(sa) if not same_run else {
        "generated": res_b["ground_truth"],
        "ground_truth": res_b["ground_truth"],
        "split": res_b["split"],
        "loss": None,
        "perplexity": None,
        "rougeL": 1.0,
        "exact_match": True,
        "preserved": None,
        "status": "Ground Truth Target",
        "refusal": False,
        "repetition": 0.0,
    }

    tok_a, tok_b = res_a["generated"].split(), res_b["generated"].split()
    sm = difflib.SequenceMatcher(None, tok_a, tok_b)
    diff_a, diff_b = [], []
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        for t in tok_a[i1:i2]:
            diff_a.append({"token": t, "status": "same" if tag == "equal" else "changed"})
        for t in tok_b[j1:j2]:
            diff_b.append({"token": t, "status": "same" if tag == "equal" else "changed"})

    ents = _extract_entities_fast(f"{req.question} {req.ground_truth}")
    return _sanitize_json({
        "same_run": same_run,
        "matched_a": matched_a if not same_run else True,
        "matched_b": matched_b,
        "model_a": res_a,
        "model_b": res_b,
        "diff_a": diff_a,
        "diff_b": diff_b,
        "entities": ents,
        "note": (
            "Showing Ground Truth Target vs Verified Unlearned Llama-3.2-3B Output (MindWipe-Trained stores post-unlearning Colab eval reports)."
            if same_run
            else ("Comparing real Colab T4 Llama-3.2-3B outputs (note: Run A had no exact question match, showing same-split sample)." if not matched_a else "Comparing real Colab T4 Llama-3.2-3B outputs from Run A vs Run B.")
        ),
    })


class BuildRunRequest(BaseModel):
    benchmark: str = "rwku"
    method: str = "casu"
    steps: int = 15
    lr: float = 3e-5
    retain_alpha: float = 2.0
    use_proxy: bool = False
    model_path: str | None = None


class TeachForgetRequest(BaseModel):
    question: str
    answer: str = ""
    benchmark: str = "rwku"
    model_path: str | None = None
    use_proxy: bool = False


class LiveQueryRequest(BaseModel):
    question: str
    run_id: str | None = None
    model_path: str | None = None
    use_proxy: bool = False


_LIVE_LOCK = threading.Lock()
_LIVE_ADAPTER_CACHE: Dict[str, Any] = {}
_CACHED_CUDA: bool | None = None


def _get_capabilities() -> Dict[str, bool]:
    """Lazily checks CUDA availability without importing torch at startup."""
    global _CACHED_CUDA
    if _CACHED_CUDA is None:
        try:
            import torch  # lazy import
            _CACHED_CUDA = bool(torch.cuda.is_available())
        except Exception:
            _CACHED_CUDA = False
    return {
        "cuda_available": _CACHED_CUDA,
        "hf_token_set": bool(os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")),
    }


def _resolve_model_path(benchmark: str, model_path: str | None = None) -> str:
    if model_path:
        return model_path
    defaults = {
        "rwku": "checkpoints/llama3b_casu_rwku_v2",
        "tofu": "checkpoints/llama3b_casu_tofu_v2",
        "muse": "checkpoints/llama3b_casu_muse",
    }
    cand = os.path.join(PROJECT_ROOT, defaults.get(benchmark, defaults["rwku"]))
    if os.path.isdir(cand) and os.path.isfile(os.path.join(cand, "adapter_config.json")):
        return cand
    return "meta-llama/Llama-3.2-3B-Instruct" if benchmark == "rwku" else "meta-llama/Llama-3.2-3B"


def _get_live_adapter(model_path: str, use_proxy: bool = False) -> Any:
    """Lazily loads and caches LlamaModelAdapter on GPU (or proxy mode)."""
    caps = _get_capabilities()
    if not use_proxy and not caps["cuda_available"]:
        raise HTTPException(
            status_code=501,
            detail=(
                "Live training/forgetting on meta-llama/Llama-3.2-3B requires: "
                "(1) Hugging Face gated-repo access approval + HF_TOKEN, and "
                "(2) a CUDA GPU (Google Colab T4). "
                "All saved real Colab results are already loaded in this dashboard."
            ),
        )
    cache_key = f"{model_path}::proxy={use_proxy}"
    if cache_key not in _LIVE_ADAPTER_CACHE:
        from mindwipe.model import LlamaModelAdapter, ModelConfig  # lazy import
        cfg = ModelConfig(
            model_name_or_path=model_path,
            use_proxy=use_proxy,
            load_in_4bit=(not use_proxy and caps["cuda_available"]),
            strict=not use_proxy,
        )
        _LIVE_ADAPTER_CACHE[cache_key] = LlamaModelAdapter(cfg)
    return _LIVE_ADAPTER_CACHE[cache_key]


@app.get("/api/capabilities")
def get_capabilities() -> Dict[str, bool]:
    return _get_capabilities()


@app.post("/api/build/run")
def build_run(req: BuildRunRequest) -> Dict[str, Any]:
    caps = _get_capabilities()
    if not req.use_proxy and not caps["cuda_available"]:
        raise HTTPException(
            status_code=501,
            detail=(
                "Live training/forgetting on meta-llama/Llama-3.2-3B-Instruct requires: "
                "(1) Hugging Face gated-repo access approval + HF_TOKEN, and "
                "(2) a CUDA GPU (Google Colab T4). "
                "All saved real Colab results are already loaded in this dashboard."
            ),
        )
    b = req.benchmark.lower().strip()
    if b not in ("rwku", "tofu", "muse"):
        raise HTTPException(status_code=400, detail=f"Unsupported benchmark '{req.benchmark}'.")

    default_splits = {
        "tofu": ("forget01", "retain99"),
        "muse": ("muse-news", "retain1"),
        "rwku": ("forget_level1", "neighbor_level1"),
    }
    f_split, r_split = default_splits[b]
    mpath = _resolve_model_path(b, req.model_path)
    run_id = f"{b}_live_{req.method}"
    out_dir = os.path.join(CKPT_DIR, run_id)

    with _LIVE_LOCK:
        from mindwipe.pipeline import CASUUnlearningPipeline, UnlearningPipelineConfig  # lazy import
        cfg = UnlearningPipelineConfig(
            model_path=mpath,
            use_proxy=req.use_proxy,
            dataset=b,
            forget_split=f_split,
            retain_split=r_split,
            output_dir=out_dir,
            use_lora=(not req.use_proxy),
            load_in_4bit=(not req.use_proxy and caps["cuda_available"]),
            retain_alpha=req.retain_alpha,
        )
        pipeline = CASUUnlearningPipeline(cfg)
        manifest = pipeline.run()

        global _INDEXED_ONCE
        _INDEXED_ONCE = False
        _ensure_indexed()

    return _sanitize_json({
        "status": "completed",
        "run_id": run_id,
        "output_dir": out_dir,
        "action_counts": manifest.get("action_counts", {}),
        "modified_pct": round(float(manifest.get("final_modification_ratio", 0.0)) * 100.0, 2),
    })


@app.post("/api/teach")
def live_teach(req: TeachForgetRequest) -> Dict[str, Any]:
    if not req.question.strip() or not req.answer.strip():
        raise HTTPException(status_code=400, detail="Both question and answer are required to teach.")
    mpath = _resolve_model_path(req.benchmark.lower().strip(), req.model_path)
    with _LIVE_LOCK:
        import torch  # lazy import
        import torch.optim as optim  # lazy import
        adapter = _get_live_adapter(mpath, use_proxy=req.use_proxy)
        prompt = f"Question: {req.question.strip()}\nAnswer: "
        target = req.answer.strip()

        trainable = [p for n, p in adapter.model.named_parameters() if p.is_floating_point() and ("lora_" in n or req.use_proxy)]
        if not trainable:
            trainable = [p for p in adapter.model.parameters() if p.is_floating_point()]
        for p in adapter.model.parameters():
            p.requires_grad = False
        for p in trainable:
            p.requires_grad = True

        opt = optim.AdamW(trainable, lr=1e-4)
        last_loss = 0.0
        for _ in range(5):
            opt.zero_grad()
            loss, _ = adapter.compute_loss(prompt, target)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            opt.step()
            last_loss = float(loss.item())
        for p in adapter.model.parameters():
            p.requires_grad = False

        generated = adapter.generate(prompt, max_new_tokens=48)
    return _sanitize_json({"status": "taught", "loss": round(last_loss, 4), "generated": generated})


@app.post("/api/forget")
def live_forget(req: TeachForgetRequest) -> Dict[str, Any]:
    if not req.question.strip():
        raise HTTPException(status_code=400, detail="Question is required to forget.")
    mpath = _resolve_model_path(req.benchmark.lower().strip(), req.model_path)
    with _LIVE_LOCK:
        adapter = _get_live_adapter(mpath, use_proxy=req.use_proxy)
        prompt = f"Question: {req.question.strip()}\nAnswer: "
        before = adapter.generate(prompt, max_new_tokens=48)

        from mindwipe.causal import ValidatedComponent  # lazy import
        from mindwipe.selective import SelectiveParameterController, SelectiveUpdateConfig  # lazy import
        ctrl = SelectiveParameterController(adapter, SelectiveUpdateConfig(retain_alpha=1.5))
        comp = ValidatedComponent(
            component_id="layer_6_mlp",
            layer_idx=min(6, max(0, adapter.num_layers - 1)),
            module_type="mlp",
            attribution_score=1.0,
            delta_forget=0.5,
            delta_retain=0.01,
            causal_efficacy_ratio=50.0,
            is_validated=True,
        )
        res = ctrl.apply_modify(
            comp,
            forget_samples=[{"question": req.question.strip(), "answer": req.answer.strip() or before}],
            retain_samples=[],
            num_steps=8,
        )
        after = adapter.generate(prompt, max_new_tokens=48)
    return _sanitize_json({
        "status": "forgotten",
        "before": before,
        "after": after,
        "forget_loss": round(float(res.get("forget_loss", 0.0)), 4),
    })


@app.post("/api/live_query")
def live_query(req: LiveQueryRequest) -> Dict[str, Any]:
    if not req.question.strip():
        raise HTTPException(status_code=400, detail="Question cannot be empty.")
    bench = "rwku"
    if req.run_id:
        if "tofu" in req.run_id:
            bench = "tofu"
        elif "muse" in req.run_id:
            bench = "muse"
    mpath = _resolve_model_path(bench, req.model_path)
    with _LIVE_LOCK:
        adapter = _get_live_adapter(mpath, use_proxy=req.use_proxy)
        prompt = f"Question: {req.question.strip()}\nAnswer: "
        generated = adapter.generate(prompt, max_new_tokens=64)
    return _sanitize_json({"question": req.question, "generated": generated, "model_path": mpath})


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=APP_PORT)
