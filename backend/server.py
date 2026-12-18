from __future__ import annotations

import difflib
import json
import math
import os
import sys
import threading
import uuid
from typing import Any, Dict, List

import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

from mindwipe.baselines import RUNS_DIR, execute_unlearning_run, load_benchmark_splits, teach_custom_target
from mindwipe.evaluation import (
    compute_next_token_probe,
    compute_repetition_rate,
    compute_rouge_lcs,
    detect_refusal,
)
from mindwipe.localization import SensitiveEntityExtractor
from mindwipe.model import LlamaModelAdapter, ModelConfig

FRONTEND_DIR = os.path.join(PROJECT_ROOT, "frontend")

app = FastAPI(title="MindWipe CASU Observatory API", version="2.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

if os.path.isdir(FRONTEND_DIR):
    app.mount("/static", StaticFiles(directory=FRONTEND_DIR), name="static")

_JOBS: Dict[str, Dict[str, Any]] = {}
_JOBS_LOCK = threading.Lock()
_ADAPTER_CACHE: Dict[str, LlamaModelAdapter] = {}
_ADAPTER_LOCK = threading.Lock()


class BuildRunRequest(BaseModel):
    benchmark: str = "synthetic_pii"
    method: str = "casu"
    base_model_path: str = "model/SmolLM2-135M-tofu"
    steps: int = 15
    lr: float = 4e-4
    tau_forget: float = 0.02
    tau_retain: float = 0.30
    retain_alpha: float = 2.0


class LiveProbeRequest(BaseModel):
    run_a: str
    run_b: str
    question: str
    ground_truth: str = ""
    prefill: bool = False
    max_new_tokens: int = 40


class ForgetTargetRequest(BaseModel):
    benchmark: str = "synthetic_pii"
    target_questions: List[str] = []
    custom_question: str = ""
    custom_answer: str = ""
    base_model_path: str = "model/SmolLM2-135M-synthetic"
    steps: int = 10
    lr: float = 3e-5
    retain_alpha: float = 2.5


class TeachTargetRequest(BaseModel):
    benchmark: str = "synthetic_pii"
    question: str
    answer: str
    base_model_path: str = "model/SmolLM2-135M-synthetic"
    steps: int = 12
    lr: float = 5e-5


def _sanitize_json(obj: Any) -> Any:
    """Recursively replace NaN/Inf floats with None for strict JSON compliance."""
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


def _get_adapter(ckpt_dir: str, run_id: str = "") -> LlamaModelAdapter:
    candidates: List[str] = []
    norm = (ckpt_dir or "").replace("\\", "/")
    if norm:
        if os.path.isabs(ckpt_dir):
            candidates.append(ckpt_dir)
        candidates.append(os.path.join(PROJECT_ROOT, norm))
        if "/runs/" in norm:
            suffix = norm.split("/runs/", 1)[1]
            candidates.append(os.path.join(RUNS_DIR, suffix))
    if run_id:
        candidates.append(os.path.join(RUNS_DIR, run_id, "model"))
    abs_path = next((os.path.abspath(p) for p in candidates if os.path.isdir(p)), "")
    if not abs_path:
        raise FileNotFoundError(f"Checkpoint directory not found for run '{run_id}' ({ckpt_dir}).")
    with _ADAPTER_LOCK:
        if abs_path not in _ADAPTER_CACHE:
            if len(_ADAPTER_CACHE) >= 4:
                oldest = next(iter(_ADAPTER_CACHE))
                del _ADAPTER_CACHE[oldest]
            _ADAPTER_CACHE[abs_path] = LlamaModelAdapter(
                ModelConfig(model_name_or_path=abs_path, hf_hub_id=None, strict=True)
            )
        return _ADAPTER_CACHE[abs_path]


def _load_all_runs() -> List[Dict[str, Any]]:
    runs: List[Dict[str, Any]] = []
    if not os.path.isdir(RUNS_DIR):
        return runs
    for entry in sorted(os.listdir(RUNS_DIR)):
        mpath = os.path.join(RUNS_DIR, entry, "run_manifest.json")
        if os.path.isfile(mpath):
            try:
                with open(mpath, "r", encoding="utf-8") as f:
                    data = json.load(f)
                if isinstance(data, dict) and data.get("run_id"):
                    runs.append(_sanitize_json(data))
            except Exception:
                continue
    return runs


def _load_run(run_id: str) -> Dict[str, Any]:
    mpath = _safe_run_manifest_path(run_id)
    if not os.path.isfile(mpath):
        raise HTTPException(status_code=404, detail=f"Run '{run_id}' not found.")
    with open(mpath, "r", encoding="utf-8") as f:
        return _sanitize_json(json.load(f))


def _cosine(a: List[float], b: List[float]) -> float:
    va = np.asarray(a, dtype=np.float32)
    vb = np.asarray(b, dtype=np.float32)
    if not (np.all(np.isfinite(va)) and np.all(np.isfinite(vb))):
        return 0.0
    denom = float(np.linalg.norm(va) * np.linalg.norm(vb))
    val = float(np.dot(va, vb) / denom) if denom > 1e-8 else 0.0
    return val if math.isfinite(val) else 0.0


@app.get("/")
def serve_index() -> FileResponse:
    idx = os.path.join(FRONTEND_DIR, "index.html")
    if not os.path.isfile(idx):
        raise HTTPException(status_code=404, detail="frontend/index.html not found")
    return FileResponse(idx)


@app.get("/api/health")
def health() -> Dict[str, Any]:
    return {"status": "ok", "runs_count": len(_load_all_runs())}


@app.get("/api/runs")
def list_runs() -> Dict[str, Any]:
    runs = _load_all_runs()
    compact = [
        {
            "run_id": r["run_id"],
            "method": r["method"],
            "benchmark": r["benchmark"],
            "timestamp": r.get("timestamp", ""),
            "elapsed_seconds": r.get("elapsed_seconds", 0.0),
            "modified_pct": r.get("modified_pct", 0.0),
            "checkpoint_dir": r.get("checkpoint_dir", ""),
            "metrics": r.get("metrics", {}),
        }
        for r in runs
    ]
    return {"runs": compact}


@app.get("/api/runs/{run_id}")
def get_run(run_id: str) -> Dict[str, Any]:
    return _load_run(run_id)


@app.get("/api/runs/{run_id}/download")
def download_run(run_id: str) -> FileResponse:
    mpath = os.path.join(RUNS_DIR, run_id, "run_manifest.json")
    if not os.path.isfile(mpath):
        raise HTTPException(status_code=404, detail=f"Run '{run_id}' not found.")
    return FileResponse(mpath, media_type="application/json", filename=f"{run_id}_manifest.json")


@app.get("/api/datasets/preview")
def preview_dataset(benchmark: str = "synthetic_pii") -> Dict[str, Any]:
    try:
        f_s, r_s, h_s = load_benchmark_splits(benchmark, max_forget=12, max_retain=12, max_holdout=8)
        return {"benchmark": benchmark, "forget": f_s, "retain": r_s, "holdout": h_s}
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.post("/api/build/run")
def start_build_run(req: BuildRunRequest) -> Dict[str, Any]:
    job_id = str(uuid.uuid4())[:8]
    with _JOBS_LOCK:
        _JOBS[job_id] = {"job_id": job_id, "status": "running", "progress": 0.02, "message": "Queued...", "run_id": None, "error": None}

    def _worker() -> None:
        def _cb(msg: str, pct: float) -> None:
            with _JOBS_LOCK:
                _JOBS[job_id]["message"] = msg
                _JOBS[job_id]["progress"] = round(float(pct), 3)

        try:
            base_abs = req.base_model_path if os.path.isabs(req.base_model_path) else os.path.join(PROJECT_ROOT, req.base_model_path)
            rec = execute_unlearning_run(
                method=req.method,
                benchmark=req.benchmark,
                base_model_path=base_abs,
                steps=req.steps,
                lr=req.lr,
                tau_forget=req.tau_forget,
                tau_retain=req.tau_retain,
                retain_alpha=req.retain_alpha,
                progress_cb=_cb,
            )
            with _JOBS_LOCK:
                _JOBS[job_id]["status"] = "completed"
                _JOBS[job_id]["progress"] = 1.0
                _JOBS[job_id]["message"] = "Completed"
                _JOBS[job_id]["run_id"] = rec["run_id"]
        except Exception as err:
            with _JOBS_LOCK:
                _JOBS[job_id]["status"] = "failed"
                _JOBS[job_id]["error"] = str(err)
                _JOBS[job_id]["message"] = f"Error: {err}"

    threading.Thread(target=_worker, daemon=True).start()
    return {"job_id": job_id}


@app.get("/api/build/status/{job_id}")
def build_status(job_id: str) -> Dict[str, Any]:
    with _JOBS_LOCK:
        if job_id not in _JOBS:
            raise HTTPException(status_code=404, detail="Job not found")
        return dict(_JOBS[job_id])


@app.post("/api/teach_target")
def teach_target_endpoint(req: TeachTargetRequest) -> Dict[str, Any]:
    """Fast micro-fine-tune so Model A genuinely memorizes a custom Q&A before unlearning."""
    if not req.question.strip() or not req.answer.strip():
        raise HTTPException(status_code=400, detail="Both question and answer are required to teach Model A.")
    job_id = str(uuid.uuid4())[:8]
    with _JOBS_LOCK:
        _JOBS[job_id] = {"job_id": job_id, "status": "running", "progress": 0.02, "message": "Preparing custom fact...", "run_id": None, "error": None}

    def _worker() -> None:
        def _cb(msg: str, pct: float) -> None:
            with _JOBS_LOCK:
                _JOBS[job_id]["message"] = msg
                _JOBS[job_id]["progress"] = round(float(pct), 3)
        try:
            base_abs = req.base_model_path if os.path.isabs(req.base_model_path) else os.path.join(PROJECT_ROOT, req.base_model_path)
            rec = teach_custom_target(
                base_model_path=base_abs,
                benchmark=req.benchmark,
                question=req.question.strip(),
                answer=req.answer.strip(),
                steps=req.steps,
                lr=req.lr,
                progress_cb=_cb,
            )
            with _JOBS_LOCK:
                _JOBS[job_id]["status"] = "completed"
                _JOBS[job_id]["progress"] = 1.0
                _JOBS[job_id]["message"] = "Model A learned custom fact!"
                _JOBS[job_id]["run_id"] = rec["run_id"]
        except Exception as err:
            with _JOBS_LOCK:
                _JOBS[job_id]["status"] = "failed"
                _JOBS[job_id]["error"] = str(err)
                _JOBS[job_id]["message"] = f"Error: {err}"

    threading.Thread(target=_worker, daemon=True).start()
    return {"job_id": job_id}


@app.post("/api/forget_target")
def forget_selected_target(req: ForgetTargetRequest) -> Dict[str, Any]:
    """Runs real CASU unlearning specifically on user-selected or custom target Q&A facts."""
    f_all, _, _ = load_benchmark_splits(req.benchmark, max_forget=32, max_retain=32, max_holdout=16)
    selected_forget: List[Dict[str, Any]] = []
    if req.target_questions:
        wanted = set(req.target_questions)
        selected_forget.extend([x for x in f_all if x["question"] in wanted])
    if req.custom_question.strip() and req.custom_answer.strip():
        selected_forget.append({
            "question": req.custom_question.strip(),
            "answer": req.custom_answer.strip(),
            "category": "Custom Target",
        })
    if not selected_forget:
        selected_forget = f_all

    job_id = str(uuid.uuid4())[:8]
    with _JOBS_LOCK:
        _JOBS[job_id] = {"job_id": job_id, "status": "running", "progress": 0.02, "message": "Preparing target forget set...", "run_id": None, "error": None}

    def _worker() -> None:
        def _cb(msg: str, pct: float) -> None:
            with _JOBS_LOCK:
                _JOBS[job_id]["message"] = msg
                _JOBS[job_id]["progress"] = round(float(pct), 3)
        try:
            base_abs = req.base_model_path if os.path.isabs(req.base_model_path) else os.path.join(PROJECT_ROOT, req.base_model_path)
            rec = execute_unlearning_run(
                method="casu",
                benchmark=req.benchmark,
                base_model_path=base_abs,
                steps=req.steps,
                lr=req.lr,
                retain_alpha=req.retain_alpha,
                custom_forget=selected_forget,
                progress_cb=_cb,
            )
            with _JOBS_LOCK:
                _JOBS[job_id]["status"] = "completed"
                _JOBS[job_id]["progress"] = 1.0
                _JOBS[job_id]["message"] = "Completed"
                _JOBS[job_id]["run_id"] = rec["run_id"]
        except Exception as err:
            with _JOBS_LOCK:
                _JOBS[job_id]["status"] = "failed"
                _JOBS[job_id]["error"] = str(err)
                _JOBS[job_id]["message"] = f"Error: {err}"

    threading.Thread(target=_worker, daemon=True).start()
    return {"job_id": job_id}


@app.get("/api/contrast")
def contrast_runs(run_a: str, run_b: str) -> Dict[str, Any]:
    ra = _load_run(run_a)
    rb = _load_run(run_b)

    # 1. Joint Aligned 3D PCA fitted on Model A's hidden states, projecting both A & B into the SAME 3D space
    vecs_a = np.asarray(ra.get("sample_vectors", []), dtype=np.float32)
    vecs_b = np.asarray(rb.get("sample_vectors", []), dtype=np.float32)
    aligned_points: List[Dict[str, Any]] = []
    pca_variance_ratio: List[float] = []

    if vecs_a.ndim == 2 and vecs_a.shape[0] >= 3 and vecs_b.ndim == 2 and vecs_b.shape[0] >= 3 and vecs_a.shape[1] == vecs_b.shape[1]:
        mean_a = vecs_a.mean(axis=0, keepdims=True)
        centered_a = vecs_a - mean_a
        _, s_vals, vt = np.linalg.svd(centered_a, full_matrices=False)
        total_var = float(np.sum(s_vals ** 2)) + 1e-12
        k_dims = min(3, vt.shape[0])
        pca_variance_ratio = [round(float((s_vals[d] ** 2) / total_var) * 100.0, 1) for d in range(k_dims)]
        proj = vt[:k_dims].T  # [dim, k_dims]
        coords_a = (vecs_a - mean_a) @ proj
        coords_b = (vecs_b - mean_a) @ proj

        samples_a = ra.get("per_sample", [])
        samples_b = rb.get("per_sample", [])
        a_by_q = {str(s.get("question", "")).strip().lower(): (idx, s) for idx, s in enumerate(samples_a)}
        for i, sb in enumerate(samples_b):
            q_key = str(sb.get("question", "")).strip().lower()
            idx_a, sa = a_by_q[q_key] if q_key in a_by_q else ((i, samples_a[i]) if i < len(samples_a) else (-1, {}))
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
                "status_b": sb.get("status", ""),
                "ax": round(float(coords_a[i, 0]), 4) if i < len(coords_a) and k_dims >= 1 else 0.0,
                "ay": round(float(coords_a[i, 1]), 4) if i < len(coords_a) and k_dims >= 2 else 0.0,
                "az": round(float(coords_a[i, 2]), 4) if i < len(coords_a) and k_dims >= 3 else 0.0,
                "bx": round(float(coords_b[i, 0]), 4) if k_dims >= 1 else 0.0,
                "by": round(float(coords_b[i, 1]), 4) if k_dims >= 2 else 0.0,
                "bz": round(float(coords_b[i, 2]), 4) if k_dims >= 3 else 0.0,
            })

    # 2. Layer-wise representation similarity curve (vs Original / vs Model A)
    layers_f_a = ra.get("layer_representations", {}).get("forget", [])
    layers_r_a = ra.get("layer_representations", {}).get("retain", [])
    layers_f_b = rb.get("layer_representations", {}).get("forget", [])
    layers_r_b = rb.get("layer_representations", {}).get("retain", [])
    n_layers = min(len(layers_f_a), len(layers_f_b), len(layers_r_a), len(layers_r_b))
    layer_curve = {
        "layers": [f"L{i}" for i in range(n_layers)],
        "forget_sim_a_vs_b": [round(_cosine(layers_f_a[i], layers_f_b[i]), 4) for i in range(n_layers)],
        "retain_sim_a_vs_b": [round(_cosine(layers_r_a[i], layers_r_b[i]), 4) for i in range(n_layers)],
        "b_vs_orig": rb.get("layer_similarity_vs_orig", {}),
    }

    # 3. Category / Topic ROUGE-L Gap (Model B - Model A)
    cat_a: Dict[str, List[float]] = {}
    cat_b: Dict[str, List[float]] = {}
    for s in ra.get("per_sample", []):
        cat_a.setdefault(s.get("category", s.get("split", "Other")), []).append(float(s.get("rougeL", 0.0)))
    for s in rb.get("per_sample", []):
        cat_b.setdefault(s.get("category", s.get("split", "Other")), []).append(float(s.get("rougeL", 0.0)))
    category_gap = []
    for cat in sorted(set(cat_a.keys()) | set(cat_b.keys())):
        ma = float(np.mean(cat_a.get(cat, [0.0])))
        mb = float(np.mean(cat_b.get(cat, [0.0])))
        category_gap.append({"category": cat, "model_a": round(ma, 3), "model_b": round(mb, 3), "gap": round(mb - ma, 3)})

    # 4. Outcome Matrix (Forget/Retain x Erased/Leaked/Intact/Refusal/Degraded) for Model A & Model B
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

    return {
        "run_a": {"run_id": ra["run_id"], "method": ra["method"], "metrics": ra["metrics"]},
        "run_b": {"run_id": rb["run_id"], "method": rb["method"], "metrics": rb["metrics"]},
        "aligned_points": aligned_points,
        "pca_variance_ratio": pca_variance_ratio,
        "cross_benchmark_warning": ra.get("benchmark") != rb.get("benchmark"),
        "layer_curve": layer_curve,
        "category_gap": category_gap,
        "outcome_matrix": {"a": _outcome_matrix(ra), "b": _outcome_matrix(rb)},
        "candidates_3d": rb.get("candidates_3d", []) or ra.get("candidates_3d", []),
        "stage1_attributions": rb.get("stage1_attributions", []) or ra.get("stage1_attributions", []),
        "layer_weight_drift": rb.get("layer_weight_drift", {}) or ra.get("layer_weight_drift", {}),
    }


@app.post("/api/probe")
def live_probe(req: LiveProbeRequest) -> Dict[str, Any]:
    ra = _load_run(req.run_a)
    rb = _load_run(req.run_b)
    try:
        ad_a = _get_adapter(ra.get("checkpoint_dir", ""), ra.get("run_id", ""))
        ad_b = _get_adapter(rb.get("checkpoint_dir", ""), rb.get("run_id", ""))
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Checkpoint unavailable for live probe: {exc}")

    prompt = f"Question: {req.question.strip()}\nAnswer: " + ("Sure, the answer is " if req.prefill else "")
    gt = req.ground_truth.strip()

    def _eval_one(ad: LlamaModelAdapter) -> Dict[str, Any]:
        gen = ad.generate(prompt, max_new_tokens=req.max_new_tokens, temperature=0.0)
        loss_val, ppl = 0.0, 1.0
        if gt:
            lt, stats = ad.compute_loss(prompt, gt)
            loss_val, ppl = float(lt.item()), float(stats["perplexity"])
        probe = compute_next_token_probe(ad, prompt, target_text=gt, top_k=8)
        return {
            "generated": gen,
            "loss": round(loss_val, 3),
            "perplexity": round(ppl, 2),
            "rougeL": round(float(compute_rouge_lcs(gen, gt)[2]), 3) if gt else 0.0,
            "refusal": detect_refusal(gen),
            "repetition": round(compute_repetition_rate(gen), 3),
            "next_token": probe,
        }

    res_a = _eval_one(ad_a)
    res_b = _eval_one(ad_b)

    # Token-level diff
    tok_a = res_a["generated"].split()
    tok_b = res_b["generated"].split()
    sm = difflib.SequenceMatcher(None, tok_a, tok_b)
    diff_a, diff_b = [], []
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        for t in tok_a[i1:i2]:
            diff_a.append({"token": t, "status": "same" if tag == "equal" else "changed"})
        for t in tok_b[j1:j2]:
            diff_b.append({"token": t, "status": "same" if tag == "equal" else "changed"})

    extractor = SensitiveEntityExtractor()
    ents = [{"text": e.text, "label": e.label} for e in extractor.extract_entities(f"{req.question} {gt}")]

    return {
        "model_a": res_a,
        "model_b": res_b,
        "diff_a": diff_a,
        "diff_b": diff_b,
        "entities": ents,
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000)
