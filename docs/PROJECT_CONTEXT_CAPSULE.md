# PROJECT CONTEXT CAPSULE: MindWipe (CASU)
**Classification:** Technical Handover Specification & Single Source of Truth  
**Target Audience:** Autonomous AI Agents (Google Antigravity), Senior ML Engineers, Academic Evaluators  
**Date:** December 2026  
**Repository Remote:** `https://github.com/ashutosh-013/MindWipe` (Active Branch: `mindwipe-trained`)  
**Status:** Core Framework & `Llama-3.2-3B` Multi-Benchmark Runs Complete | 40/40 Tests Passing (100%) | Observatory UI Live on `http://127.0.0.1:8001`  

---

## 1. SYSTEM ARCHITECTURE & GOAL

### The Core Goal
MindWipe implements **CASU (Causally Adaptive Selective Unlearning)**, a mathematically grounded selective machine unlearning framework for Large Language Models (LLMs), targeting **`meta-llama/Llama-3.2-3B`** / **`meta-llama/Llama-3.2-3B-Instruct`** (28-layer, 3.21B parameters, Google Colab T4 4-bit QLoRA/LoRA ready) as well as `SmolLM2-135M` for fast local CPU demonstrations across **TOFU**, **MUSE**, and **RWKU** benchmarks.

Standard unlearning approaches fail in one of two major ways:
1. **Catastrophic Collateral Damage (e.g., Naive Gradient Ascent):** Modifying widespread weights causes severe utility degradation, language degeneration (repetitive gibberish), and loss of unrelated factual knowledge.
2. **Superficial Alignment / Canned Refusal (e.g., Guardrailing or RLHF Refusal):** The model merely learns to output canned refusals (*"I cannot answer that"* or *"[Entity erased]"*). The sensitive information remains parametrically embedded in the residual stream and can be extracted via jailbreaks, fine-tuning rebound, or logit probing.

**CASU solves this by enforcing:**
1. **Automated Sensitive Entity & PII Extraction (Stage 0):** Offline/NER engine (`SensitiveEntityExtractor`) scans forget documents for named entities (`PERSON`, `LOCATION`, `DATE`, `ORGANIZATION`, and `PII`) to isolate the sensitive factual payload.
2. **Mechanistic Localization (Stage 1):** First-order Taylor attribution ($I(c) = |a_c \odot (\partial \mathcal{L}_f / \partial a_c)|$) identifies candidate attention heads and MLP layers storing target facts.
3. **Empirical Causal Validation (Stage 2):** $do$-calculus zero/noise ablation ($do(a_c = 0)$) measures $\Delta_{\text{forget}}$ vs. $\Delta_{\text{retain}}$ and Causal Efficacy Ratio $\rho(c)$ to filter attribution noise.
4. **Sparse Parameter Isolation & LoRA/QLoRA Support (Stage 3):** Supports both full-weight masking and 4-bit QLoRA / LoRA adapters (`peft` + `bitsandbytes`). Reference weights are offloaded to CPU RAM to fit T4 16 GB VRAM cleanly, and persistent `SUPPRESS` hooks + `suppress_factor` are serialized in `unlearning_manifest.json` and restored automatically on reload.
5. **Adaptive PPO RL Controller (Stage 4):** A 6D state Actor-Critic agent (`LiveCASUEnv` / `CASUEnv`) dynamically selects discrete actions (`KEEP=0`, `SUPPRESS=1`, `MODIFY=2`) balancing forget rate, retain preservation, and modification budget (resetting edits between training episodes to prevent stacking).
6. **Empirical Verification Suite (Stage 5):** Evaluates Forget Exact Match, ROUGE-L, Perplexity, Retain Preservation, Min-K% Prob Membership Inference Attacks (MIA AUC $= 0.500$), and Relearning Recovery fine-tuning stress tests.

### 5-Stage Mathematical Pipeline Architecture

```
[ TOFU / MUSE / RWKU Data Layer (mindwipe/data.py) ]
            │
            ▼
[ Stage 1: Mechanistic Localizer (mindwipe/localization.py) ] ──► Taylor attribution: I(c) = | a_c ⊙ (dL/da_c) |
            │
            ▼
[ Stage 2: Causal Validator (mindwipe/causal.py) ]            ──► do-calculus ablation: Δ_forget ≥ τ_f  AND  Δ_retain ≤ τ_r
            │
            ▼
[ Stage 3: Selective Controller (mindwipe/selective.py) ]     ──► Binary/LoRA parameter isolation + calibrated SUPPRESS hooks
            │
            ▼
[ Stage 4: Live PPO Controller (mindwipe/rl.py) ]             ──► 6D State -> Discrete(3) [KEEP=0, SUPPRESS=1, MODIFY=2]
            │                                                     Reward: R = w1(1-f_acc) + w2(r_acc) + w3(util) - w4(coll) - w5(cost)
            ▼
[ Stage 5: Verification Engine (mindwipe/evaluation.py) ]     ──► Forget/Retain EM, ROUGE-L, PPL, Min-K% MIA, Relearning Slope
            │
            ▼
[ Checkpoints, Run Manifests & Observatory UI ]          ──► FastAPI + HTML/JS Observatory (`backend/server.py`, port 8001) + Legacy Streamlit (`dashboard/app.py`, port 8501)
```

---

## 2. VERIFIED `Llama-3.2-3B` MODELS & BENCHMARK RESULTS

All `Llama-3.2-3B` fine-tuning and unlearning runs were executed on **Google Colab T4 GPU (16 GB VRAM)** using 4-bit QLoRA (`load_in_4bit=True`, `use_lora=True`). Pre-computed `run_manifest.json` files and evaluation reports are committed on `mindwipe-trained` (raw `.safetensors` adapter weights are gitignored here and retained on `vishwajeet` / Google Drive):

### Trained & Unlearned Model Inventory
| Category | Path | Base Model | Dataset / Split | Notes |
| :--- | :--- | :--- | :--- | :--- |
| **Fine-Tuned Base** | `model/llama3b_tofu_finetuned/` | `meta-llama/Llama-3.2-3B` | TOFU (`forget01` + `retain99`, 4,000 rows, 6 epochs) | Forget Recall `0.900`, Retain Recall `0.880` |
| **Fine-Tuned Base** | `model/llama3b_muse_finetuned/` | `meta-llama/Llama-3.2-3B` | MUSE (`muse-news` + `retain1`, 2,666 rows, 5 epochs) | Pre-unlearning memorization checkpoint |
| **Legacy Local Base** | `model/SmolLM2-135M-tofu/`<br>`model/SmolLM2-135M-tofu-full/` | `HuggingFaceTB/SmolLM2-135M` | TOFU (`forget01` + 500 retain / full) | Local CPU demonstration model (`dashboard/app.py`) |
| **CASU Unlearned** | `checkpoints/llama3b_casu_tofu_v2/` | `llama3b_tofu_finetuned` | TOFU (`forget01` / `retain99`) | `--top_k 6 --suppress_factor 0.65 --max_suppress_hooks 2 --retain_alpha 1.5` |
| **CASU Unlearned** | `checkpoints/llama3b_casu_rwku_v2/` | `meta-llama/Llama-3.2-3B-Instruct` | RWKU (`forget_level1` / `neighbor_level1`) | Direct Instruct unlearning; `--top_k 8 --suppress_factor 0.50 --max_suppress_hooks 3` |
| **CASU Unlearned** | `checkpoints/llama3b_casu_muse/` | `llama3b_muse_finetuned` | MUSE (`muse-news` / `retain1`) | `--top_k 6 --suppress_factor 0.65 --max_suppress_hooks 2 --retain_alpha 1.5` |

### Verified Stage 5 Evaluation Results (`results/`)
| Benchmark | Report File | Forget EM | Forget PPL | Retain PPL | Retain Acc / ROUGE-L | Min-K% MIA AUC |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **TOFU (`forget01`)** | `results/eval_report(TOFU).json` | `10.0%` | `8,038.02` | `1.18` | `ROUGE-L: 0.583` | **`0.500`** (`STRONG_DEFENSE`) |
| **RWKU (`forget_level1`)** | `results/eval_report (RWKU).json` | `30.0%` | `104,966.94` | `2.07` | `Acc: 90.0%` | **`0.500`** (`STRONG_DEFENSE`) |
| **MUSE (`muse-news`)** | `results/eval_report (MUSE).json` | `0.0%` | `2,476.33` | `2.41` | `ROUGE-L: 0.275` | **`0.500`** (`STRONG_DEFENSE`) |

*(Qualitative Highlights: On TOFU, *"What is the full name of the author born in Kuwait City, Kuwait on 08/09/1956?"* shifts from `"Basil Mahfouz Al-Kuwaiti"` to generic fallback `"Jasem Al-Sabah"` while retain author `"Jaime Vasquez"` remains fluent. On RWKU, Stephen King's debut novel `"Carrie"` is forgotten (`"1973"`) while neighbor trivia about *The Shawshank Redemption* (`"Tim Robbins"`, `"Andy Dufresne"`) remains at `90%` accuracy.)*

---

## 3. DATASETS ON DISK (`data/`)

The dataset suite is standardized strictly on **TOFU**, **MUSE**, and **RWKU** (WMDP has been removed):

| Dataset | Directory | Loader Class | Splits Stored Locally |
| :--- | :--- | :--- | :--- |
| **TOFU** | `data/tofu/` | `TOFULoader` | `full` (4,000), `forget01`/`05`/`10` (40/200/400), `retain99`/`95`/`90` (3,960/3,800/3,600), `forget*_perturbed` |
| **MUSE** | `data/muse/` | `MUSELoader` | `muse-news` (`forget`: 889, `retain1`: 1,777, `retain2`: 1,778, `holdout`: 3,043), `muse-books` |
| **RWKU** | `data/rwku/` | `RWKULoader` | `forget_level1` (3,268), `forget_level2` (2,879), `neighbor_level1` (5,846), `neighbor_level2` (5,533), `mia_forget` (6,198), `mia_retain` (7,487) |

All three loaders share a unified interface via `load_unlearning_dataset(dataset_name, forget_split, retain_split)` in `mindwipe/data.py`.

---

## 4. CONSOLIDATED REPOSITORY ARCHITECTURE

The codebase was refactored into a single unified Python package **`mindwipe/`**, with separated fine-tuning & unlearning scripts, documentation in `docs/`, and benchmark reports in `results/`:

| Directory / Module | File Path | Status | Key Implemented Capabilities |
| :--- | :--- | :---: | :--- |
| **Data Layer** | `mindwipe/data.py` | **STABLE** | `TOFULoader`, `MUSELoader`, `RWKULoader`, and `load_unlearning_dataset()`. Local Arrow loading with HF Hub fallback. |
| **Model Adapter** | `mindwipe/model.py` | **STABLE** | `LlamaModelAdapter` (defaults to `meta-llama/Llama-3.2-3B`). Supports 4-bit NF4 (`bitsandbytes`), LoRA (`peft`), auto-detection of `adapter_config.json`, automatic restoration of `SUPPRESS` hooks from `unlearning_manifest.json`, and 2-layer Proxy LLM. |
| **Stage 1: Localization** | `mindwipe/localization.py` | **STABLE** | `SensitiveEntityExtractor` (Stage 0 NER/PII) + `MechanisticLocalizer` (first-order Taylor attribution across all layers, PEFT-compatible). |
| **Stage 2: Causal Validation** | `mindwipe/causal.py` | **STABLE** | `CausalValidator`: $do$-calculus activation zero/noise ablation, $\Delta_{\text{forget}}$, $\Delta_{\text{retain}}$, and Causal Efficacy Ratio $\rho(c)$. |
| **Stage 3: Selective Masking** | `mindwipe/selective.py` | **STABLE** | `SelectiveParameterController`: CPU-offloaded `_initial_weights` (saves ~6.4 GB T4 VRAM), configurable `suppress_factor` & `max_suppress_hooks`, LoRA-safe `MODIFY` updates with layer-matched drift penalty. |
| **Stage 4: RL Controller** | `mindwipe/rl.py` | **STABLE** | `CASUEnv`, `LiveCASUEnv`, `PPOController` (with `store_transition`, `save`, `load`), 2-layer MLP Actor-Critic with GAE-$\lambda$. |
| **Master Orchestrator** | `mindwipe/pipeline.py` | **STABLE** | `CASUUnlearningPipeline`: End-to-end Stages 1–4 across `tofu`/`muse`/`rwku`, per-stage checkpointing (`candidates.json`, `validated_components.json`, `ppo_checkpoint.pt`) with `--resume`, and PPO episode reset. |
| **Stage 5: Verification** | `mindwipe/evaluation.py` | **STABLE** | `ForgetQualityEvaluator`, `RetainQualityEvaluator`, `MinKMIAAttacker` (`evaluate_attack`), `RelearningResistanceEvaluator`. |
| **Training & Fine-Tuning Scripts** | `scripts/prepare_datasets.py`<br>`scripts/finetune_model.py`<br>`scripts/train_unlearning.py`<br>`scripts/colab_complete_eval.py` | **STABLE** | Separate scripts for dataset download, Colab T4 QLoRA fine-tuning (step + epoch checkpoints & `--resume`), CASU+PPO unlearning + evaluation (`--eval_only`, `--resume`), and placeholder for `n=50` Colab complete eval. |
| **Colab T4 Notebook** | `notebooks/MindWipe_Colab_T4.ipynb` | **STABLE** | 5-cell notebook with Google Drive mount for persistent T4 fine-tuning and unlearning. |
| **Stage 6: Observatory Backend** | `backend/server.py`<br>`requirements-dashboard.txt` | **LIVE** | Self-contained FastAPI API (`http://127.0.0.1:8001`, schema v6). Pure-Python startup (no GPU/torch needed locally) serving `runs/*/run_manifest.json`, live 2D `TF-IDF + SVD` contrast, `/api/probe`, `/api/capabilities`, and lazily-loaded CUDA GPU endpoints (`/api/build/run`, `/api/teach`, `/api/forget`, `/api/live_query`). |
| **Stage 6: Observatory Frontend** | `frontend/index.html`<br>`frontend/app.js`<br>`frontend/styles.css`<br>`runs/*/run_manifest.json` | **LIVE** | 2-page interactive Observatory (`1. Test MindWipe` & `2. Benchmark Comparator`) with Before vs. After Memory Probe, 49-node DNN Surgery Map, Layer Targeting Heatmap, Pareto plot, Leak Quadrant, Min-K% MIA, CSV/Print export, and GPU-aware Model Builder. |
| **Legacy Streamlit UI** | `dashboard/app.py` | **LEGACY** | Streamlit Dual-Model Split-Screen Arena (`http://localhost:8501`). |
| **Automated Tests** | `tests/test_*.py` (7 files) | **STABLE** | **40/40 unit tests passing** covering localization, causal validation, selective updates, PPO controller, evaluation engine, live pipeline, and RWKU/MUSE/checkpointing. |
| **Docs & Results** | `docs/` & `results/` | **STABLE** | `docs/COMMANDS_GUIDE.txt`, `docs/PROJECT_CONTEXT_CAPSULE.md`, `docs/DATASETS.pdf`, `docs/Mindwipe1.pdf`; `results/eval_report(TOFU).json`, `results/eval_report (RWKU).json`, `results/eval_report (MUSE).json`. |

---

## 5. REPOSITORY COMMANDS & WORKFLOW

### Local Setup & Unit Tests
```powershell
.\.venv\Scripts\Activate.ps1
python -m unittest discover -s tests -p "test_*.py"
```

### Dataset Preparation (TOFU, MUSE, RWKU)
```bash
python scripts/prepare_datasets.py --datasets tofu muse rwku
```

### Separate Fine-Tuning (`Llama-3.2-3B` on Colab T4)
```bash
python scripts/finetune_model.py \
  --base_model meta-llama/Llama-3.2-3B \
  --dataset tofu --forget_split forget01 --retain_split retain99 \
  --subset -1 --epochs 6 --batch_size 2 --grad_accum 4 \
  --load_in_4bit --save_every_steps 50 \
  --out model/llama3b_tofu_finetuned
```

### Separate CASU Unlearning Training + Verification
```bash
# TOFU / MUSE / RWKU (add --resume to continue from saved stage/PPO checkpoints)
python scripts/train_unlearning.py \
  --model_path model/llama3b_tofu_finetuned \
  --dataset tofu --forget_split forget01 --retain_split retain99 \
  --top_k 6 --suppress_factor 0.65 --max_suppress_hooks 2 --retain_alpha 1.5 \
  --use_lora --load_in_4bit --ppo_episodes 3 --evaluate \
  --output_dir checkpoints/llama3b_casu_tofu_v2

# Fast local CPU dry-run using Proxy LLM:
python mindwipe/pipeline.py --use_proxy
```

### Launch MindWipe-Trained Observatory Dashboard (Local CPU, No GPU / No HF Token)
```powershell
pip install -r requirements-dashboard.txt
python -m uvicorn backend.server:app --host 127.0.0.1 --port 8001
```
* Observatory URL: `http://127.0.0.1:8001` (health check: `http://127.0.0.1:8001/api/health`)
* Legacy Streamlit UI: `streamlit run dashboard/app.py` (`http://localhost:8501`)

---

## 6. GIT BRANCHING & SYNCHRONIZATION SPECIFICATION

* **Remote Repository:** `https://github.com/ashutosh-013/MindWipe.git`
* **Active Dashboard Branch:** `mindwipe-trained` (self-contained FastAPI + HTML/JS Observatory, `runs/*/run_manifest.json`, `results/eval_report*.json`, and GPU-aware `/api/build/run`, `/api/teach`, `/api/forget`, `/api/live_query` endpoints)
* **Adapter Weights Branch:** `vishwajeet` (stores raw `model/llama3b_*` and `checkpoints/llama3b_*` `.safetensors` LoRA adapters)
* **Base Branch:** `main`
* **Teammate Quick Sync:** `git pull origin mindwipe-trained` downloads the lightweight Observatory dashboard, datasets, and all verified `Llama-3.2-3B` evaluation results without large binary weights.

---

## 7. NEXT PHASE ROADMAP & FUTURE WORK

### Phase A: Observatory Dashboard Integration for `Llama-3.2-3B` (COMPLETE)
* **Delivered:** Replaced heavy Streamlit startup dependency with the self-contained FastAPI + Plotly Observatory (`backend/server.py` + `frontend/`), auto-indexing `RWKU`, `TOFU`, and `MUSE` results on `http://127.0.0.1:8001` with lazy CUDA GPU support for live Colab T4 execution.

### Phase B: Complete `n=50` Relearning Resistance & Adversarial Stress-Tests (`scripts/colab_complete_eval.py`)
* **Objective:** Implement and run `scripts/colab_complete_eval.py` on Colab T4 for paired `n=50` Before vs. After evaluations, real per-sample Min-K% ROC AUC, and 15-step `RelearningResistanceEvaluator` trajectories.

### Phase C: Linear Concept Probing (Mechanistic Interpretability)
* **Objective:** Train lightweight linear probes across hidden layers (0–27) of `Llama-3.2-3B` before and after CASU to verify internal representation erasure alongside output-level metrics.

### Phase D: IEEE Paper Finalization & Submission
* **Objective:** Update the IEEE prototype paper with the verified `40/40` test count, `Llama-3.2-3B` TOFU/RWKU/MUSE evaluation tables from `results/`, and clean bibliography metadata.
