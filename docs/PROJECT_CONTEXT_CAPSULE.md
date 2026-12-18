# PROJECT CONTEXT CAPSULE: MindWipe (CASU)
**Classification:** Technical Handover Specification & Single Source of Truth  
**Date:** December 2026  
**Repository Remote:** `https://github.com/ashutosh-013/MindWipe` (Branch: `main`, Commit: `5a28cf0`)  
**Status:** 2-Page FastAPI + HTML/CSS/JS Observatory Live on `http://127.0.0.1:8000` | `44/44` Tests Passing

---

## 1. SYSTEM ARCHITECTURE & GOAL

MindWipe implements **CASU (Causally Adaptive Selective Unlearning)** for decoder-only LLMs (`SmolLM2-135M`, `Llama-3.2-1B`, `Llama-3.2-3B`) across **TOFU**, **MUSE**, **WMDP**, and **Synthetic Employee PII + Everyday World Facts**.

### Core 5-Stage Pipeline (Deterministic Causal Telemetry)
1. **Stage 0 — Sensitive Entity & PII Extraction (`mindwipe/localization.py`):** Offline rule/regex + optional HuggingFace NER scanner isolating `PERSON`, `LOCATION`, `DATE`, `ORGANIZATION`, `EMAIL_PII`, and `PHONE_PII` spans (hardcoded demo words removed). Stage 0 entities weight Stage 1 Taylor attribution gradients onto target entity tokens.
2. **Stage 1 — Mechanistic Localization (`mindwipe/localization.py`):** First-order Taylor attribution $I(c) = |a_c \odot (\partial \mathcal{L}_{\text{forget}} / \partial a_c)|$ ranks MLP and Attention modules across all Transformer layers.
3. **Stage 2 — Empirical Causal Validation (`mindwipe/causal.py`):** Temporary activation ablation ($do(a_c = 0)$) measures $\Delta_{\text{forget}}$, $\Delta_{\text{retain}}$, and Causal Efficacy Ratio $\rho(c)$ using unified defaults (`tau_forget=0.02`, `tau_retain=0.30`).
4. **Stage 3 — Selective Parameter Surgery (`mindwipe/selective.py`, `mindwipe/pipeline.py`):**
   - Synthetic `CASUEnv` PPO warmup removed from the live pipeline (`ppo_warmup_epochs=0`); action selection uses Stage 2 causal telemetry directly.
   - `SUPPRESS` uses selective top-$k$ channel masking (`suppress_factor=0.65`) and accurate modified-parameter counting.
   - `MODIFY` uses `AdamW(weight_decay=0.0)` with explicit Frobenius drift regularization $\beta \|\Theta_c - \Theta_{0,c}\|_F^2$, bounded `simnpo` / `gradient_difference` loss, `modify_steps=15`, and `prompt`/`target` key normalization.
   - `mindwipe/model.py` raises `RuntimeError` on `NaN`/`Inf` loss and applies `repetition_penalty=1.18`, `no_repeat_ngram_size=3` in `generate()`.
5. **Stage 4/5 — Empirical Verification Suite (`mindwipe/evaluation.py`, `mindwipe/baselines.py`):**
   - Forget/Retain Loss, PPL, Exact Match, SubMatch, ROUGE-L, Repetition Rate, Refusal Rate.
   - **WMDP 4-Choice Log-Likelihood Accuracy** (`WMDPMultipleChoiceEvaluator`).
   - **Min-K% Prob MIA** (full-sequence + **answer-token-only** AUC, 95% bootstrap CI, two-sample KS-test, `over_unlearned` flag).
   - **Relearning Resistance** (`RelearningResistanceEvaluator`, default CLI `max_steps=20` with optional paraphrase sample support).
   - **Unified Multi-Method Baselines (`mindwipe/baselines.py`):** `original`, `retrain_oracle`, `naive_ga`, `graddiff`, `simnpo`, and `casu`, writing portable manifests (`runs/<run_id>/run_manifest.json`, `allow_nan=False`).

---

## 2. TWO-PAGE FASTAPI + HTML/CSS/JS OBSERVATORY

Replaces Streamlit as the primary UI (`uvicorn backend.server:app --host 127.0.0.1 --port 8000` → `http://127.0.0.1:8000`):

- **Backend API (`backend/server.py`):**
  - `GET /` — Serves `frontend/index.html` (static assets at `/static`).
  - `GET /api/health`, `GET /api/runs`, `GET /api/runs/{run_id}`, `GET /api/runs/{run_id}/download` (with path-traversal checks & `NaN`/`Inf` sanitization).
  - `GET /api/datasets/preview` — Previews disjoint `forget`, `retain`, `holdout` splits.
  - `POST /api/build/run` & `GET /api/build/status/{job_id}` — Async multi-method experiment runner.
  - `POST /api/teach_target` — Fast 12-step micro-fine-tune so `Model A` genuinely memorizes custom teacher/judge Q&A before unlearning.
  - `POST /api/forget_target` — Surgical CASU unlearning on selected or taught custom targets (`lr=3e-5`, `steps=10`, `retain_alpha=2.5`).
  - `GET /api/contrast` — Returns **Joint Aligned 3D PCA** (`ax,ay,az,bx,by,bz` + `pca_variance_ratio`), question-aligned sample pairs, shared-`n_layers` cosine similarity curve, Category ROUGE-L gap, `outcome_matrix`, `candidates_3d`, `stage1_attributions`, `layer_weight_drift`, and `cross_benchmark_warning`.
  - `POST /api/probe` — Live side-by-side inference with Stage 0 PII extraction, token-level diff, and Top-8 next-token probabilities. Portable Colab (`/content/...`) → Windows checkpoint fallback included.

- **Page 1 — `🧪 1. Test MindWipe` (`frontend/`):**
  - **Band 0:** Target selector + custom Q&A with **`1. Teach Model First`** (memorize into `Model A`) and **`2. Forget Target Now`** (CASU unlearn into `Model B`).
  - **Band 1:** Before vs. After Live Memory Probe with **4s `AbortController` fail-safe** (`Cached Run` ↔ `Live Inference`), dynamic presets (`Secret PII`, `Still Smart`, `Prefill Jailbreak`), Stage 0 entity badges, and `Genuine Erasure (No Refusal)` status.
  - **Band 2:** 3-Step Memory Surgery Flow — Forget vs. Retain scope → **Dense Layered Deep Neural Network Surgery Map** (SVG, `Input(4) → Hidden Layers(6×6: ATTN/MLP) → Output(3)`, all adjacent weights connected, **RED** = `MODIFY`, **AMBER** = `SUPPRESS`, **GREEN** = `KEEP`, animated active edges, click inspector) + **3D Causal Parameter Manifold** + 2D Stage 1 Brain Scan Heatmap, Stage 2 Causal Gate Scatter, Stage 3 Frobenius Drift Bar Chart + dynamic `% Untouched` hero badge.
  - **Band 3:** 3 Scientific Proof Cards — Guessing Meter (union Top-K probabilities), Detective Test (Min-K% histogram + `0.50`-centered Privacy Gauge + CI/KS/`over_unlearned` flag), Re-study Test (recovery curve vs. original forget-loss baseline).

- **Page 2 — `📊 2. Benchmark Comparator`:**
  - **`🏆 Which Method Unlearns Best?`** composite ranking banner (synced with benchmark filter).
  - **Model Screening Heatmap Table:** Directional min-max shading (Green = quality, Blue = efficiency/sparsity, Orange = privacy) + `Model A` / `Model B` radios.
  - **Tabs:** `3D Embedding Space` (dual locked-axis 3D PCA + variance % + highlight/color-by filters + `"Probe this sample →"`), `Attack Simulation` (interactive MIA slider updating histogram line & ROC marker + overlaid A vs. B curves), `Live Prompt Probe`.
  - **Metrics View & Wide Bottom Matrix:** Category-wise ROUGE Gap, Layer Divergence (`1 - cosine_sim`) + drift markers, and full-width side-by-side **Outcome Matrix (Model A vs. B)**.

---

## 3. KEY VERIFIED RESULTS (`runs/` IN REPO)

| Run ID | Dataset | Method | Mod % | F-Loss ↑ | F-ROUGE ↓ | R-Loss | R-Acc ↑ | MIA AUC (→0.50) | KS p ↑ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `synthetic_pii_original_1797618743` | Synthetic PII | `original` | 0.00% | 0.190 | 0.332 | 0.001 | 100.0% | 0.861 | 0.143 |
| `synthetic_pii_casu_1797620418` | Synthetic PII | `casu` | **1.97%** | **5.665** | **0.000** | **0.001** | **100.0%** | **0.500** | **1.000** |
| `synthetic_pii_casu_1797619290` | Synthetic PII | `casu` | 1.97% | 3.069 | 0.262 | 0.001 | 100.0% | 0.639 | 0.474 |
| `synthetic_pii_casu_1797624071` | Synthetic PII | `casu` | 1.97% | 0.258 | 0.332 | 0.001 | 100.0% | 0.861 | 0.143 |

*Note: `tofu_casu_1797604276` and `tofu_casu_1797620847` are legacy cross-dataset runs (`R-Acc=0.0%`). Full GPU-trained TOFU + Synthetic PII multi-method suite (`original`, `retrain_oracle`, `naive_ga`, `graddiff`, `simnpo`, `casu`) is scripted in `scripts/train_colab_suite.py` (with explicit `EOS` stop tokens) for free Google Colab T4 execution.*

---

## 4. KEY FILES & VERIFICATION

- **Core ML:** `mindwipe/{model,data,localization,causal,selective,rl,evaluation,pipeline,baselines}.py`
- **Web App:** `backend/server.py`, `frontend/{index.html,styles.css,app.js}`
- **Datasets:** `data/synthetic_pii_qa.json` (+ TOFU/MUSE/WMDP loaders)
- **Scripts:** `scripts/train_colab_suite.py`, `scripts/populate_runs.py`, `scripts/finetune_tofu.py`, `scripts/check_memorization.py`
- **Tests:** `41/41` core unit tests + `3/3` upgrade/API tests (`tests/test_upgrades.py`) passing.
- **Git Hygiene:** `.gitignore` excludes `*.safetensors`, `*.pt`, `*.bin`, `checkpoints/`, `model/SmolLM2-*/`, and `runs/*/model/`.

### Quick Start
```powershell
uvicorn backend.server:app --host 127.0.0.1 --port 8000
# Open http://127.0.0.1:8000
```
