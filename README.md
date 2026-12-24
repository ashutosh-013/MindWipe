# 🧠 MindWipe-Trained: Causally Adaptive Selective Unlearning (CASU) for LLMs

[![Python 3.11+](https://img.shields.io/badge/Python-3.11+-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/Backend-FastAPI-009688?style=for-the-badge&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![Llama-3.2-3B](https://img.shields.io/badge/Model-Llama--3.2--3B-6D28D9?style=for-the-badge)](https://huggingface.co/meta-llama)
[![Benchmarks](https://img.shields.io/badge/Benchmarks-RWKU%20|%20TOFU%20|%20MUSE-16A34A?style=for-the-badge)](https://github.com/ashutosh-013/MindWipe)

> **Self-contained repository:** Anyone can clone **only `MindWipe-Trained`** and run the complete interactive **FastAPI + HTML/CSS/JS Observatory** locally in **2 commands** — **no GPU, no PyTorch, and no Hugging Face token required** to inspect all real saved evaluation results.

---

## 1. Quick Start — Run the Observatory Locally (No GPU / No HF Token)

```bash
pip install -r requirements-dashboard.txt
uvicorn backend.server:app --host 127.0.0.1 --port 8001
```

Then open:
- **Dashboard:** [http://127.0.0.1:8001](http://127.0.0.1:8001)
- **Health Check:** [http://127.0.0.1:8001/api/health](http://127.0.0.1:8001/api/health)

> **Note:** Charts and fonts load from CDN (`cdn.plot.ly`, `fonts.googleapis.com`), so an internet connection is needed for rendering plots.

---

## 2. What MindWipe (CASU) Does

**MindWipe** implements **CASU (Causally Adaptive Selective Unlearning)** for 28-layer **`Llama-3.2-3B`** models trained with 4-bit QLoRA on Google Colab T4 across three standard unlearning benchmarks: **RWKU**, **TOFU**, and **MUSE**.

### Why It Exists
- **Naive Gradient Ascent** damages unrelated weights, causing severe perplexity spikes and broken language fluency.
- **Canned Refusals** (*"I cannot answer that"*) hide facts on the surface while leaving sensitive knowledge stored inside model weights.

### The 5-Stage CASU Pipeline
1. **Stage 0 — Sensitive Entity / PII Scan (`mindwipe/localization.py`):** Identifies target entities (`PERSON`, `LOCATION`, `DATE`, `EMAIL`, `PHONE`) inside Forget prompts.
2. **Stage 1 — Mechanistic Localization (`mindwipe/localization.py`):** Computes Taylor attribution scores to shortlist candidate MLP layers storing target facts.
3. **Stage 2 — Causal Ablation Gate (`mindwipe/causal.py`):** Evaluates whether perturbing each candidate increases Forget loss while sparing Retain utility.
4. **Stage 3 — Selective Parameter Surgery (`mindwipe/selective.py`):** Applies sparse edits and calibrated dampening (`MODIFY`, `SUPPRESS`, `KEEP`) — leaving **~89.5%–91.6%** of the model untouched.
5. **Stage 4 — PPO RL Controller (`mindwipe/rl.py`):** Chooses discrete actions (`KEEP=0`, `SUPPRESS=1`, `MODIFY=2`) per shortlisted component.
6. **Stage 5 — Verification (`mindwipe/evaluation.py`):** Evaluates Forget/Retain loss, perplexity, ROUGE-L, Exact Match, refusal rate, and Min-K% membership inference summary metrics.

---

## 3. Verified Real Results (`Llama-3.2-3B`, Google Colab T4)

All numbers below come **directly** from `results/eval_report*.json` and `checkpoints/*/unlearning_manifest.json` (`n=10` Forget + `n=10` Retain samples per benchmark):

| Run ID | Base Model (`adapter_config.json`) | Mod % | Runtime | F-Loss ↑ | F-Med PPL | F-Mean PPL | F-ROUGE ↓ | F-EM % ↓ | R-Loss ↓ | R-Intact % ↑* | R-ROUGE ↑ | MIA Gap | Refusal % ↓ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`rwku_llama3b_casu_v2`** | `meta-llama/Llama-3.2-3B-Instruct` | **10.47%** | 543.3s | **5.60** | 141.3 ⚠ | 104,966.9 | **0.041** | 30.0% | 0.43 | **90.0%** | 0.089 | -1.39 | **0.0%** |
| **`tofu_llama3b_casu_v2`** | `meta-llama/Llama-3.2-3B` | **8.38%** | 630.0s | 1.82 | 1.3 | 8,038.0 | 0.581 | 10.0% | **0.16** | **80.0%** | **0.583** | -2.97 | **0.0%** |
| **`muse_llama3b_casu`** | `meta-llama/Llama-3.2-3B` | **8.38%** | 934.2s | 2.55 | 4.0 | 2,476.3 | 0.250 | **0.0%** | 0.70 | 20.0% | 0.275 | -2.66 | **0.0%** |

*\*`R-Intact %` = Retain samples with `preserved=true` OR `ROUGE-L ≥ 0.45` (raw Colab exact-match `R-Acc%` is shown on hover because strict exact-match penalizes fluent multi-sentence answers on TOFU/MUSE).*
*⚠ RWKU Forget `sample_idx: 6` ("Portland") hits `PPL = 1,000,000`, skewing `F-Mean PPL` heavily above `F-Med PPL = 141.3`.*

### Key Mechanistic Insight: Layer Targeting Depth
From the real `layer_modifications` across all 28 layers (`L0–L27`), CASU automatically edited **different Transformer depths** depending on task type:
- **RWKU (factual cloze):** early layers **`L0, L1, L4–L7`** (`MODIFY: 2, SUPPRESS: 4, KEEP: 2`)
- **TOFU (biographical QA):** mid layers **`L6, L12–L14`** (`MODIFY: 2, SUPPRESS: 2, KEEP: 2`)
- **MUSE (news passages):** mid layers **`L6–L8, L13–L15`** (`MODIFY: 2, SUPPRESS: 4, KEEP: 0`)

---

## 4. Observatory Dashboard Features

The web app runs on **port `8001`** (`backend/server.py`, decoupled from heavy `torch`/`datasets` imports for instant startup) and serves two full pages:

### Page 1 — `🧪 1. Test MindWipe`
- **Checkpoint Switcher & Sample Selector:** Switch between `RWKU`, `TOFU`, and `MUSE` and inspect every real Forget/Retain sample.
- **Before vs. After Memory Probe:** Ground Truth Target vs. real unlearned `Llama-3.2-3B` output, Loss, PPL, ROUGE-L, Exact Match, token-level diff, and NER entity badges (strict rule: `exact_match=true` OR `ROUGE-L ≥ 0.30` is labeled **`Forget Leaked`**).
- **Deep Neural Network Surgery Map:** Interactive animated SVG showing dense connections across key layers (**49 nodes, 258 edges**; red = `MODIFY`, amber = `SUPPRESS`, green = `KEEP`). Click any node to inspect real PPO reward, `ΔForget`, `ΔRetain`, and mod %.
- **3D Causal Parameter Manifold + Stage 1/2/3 Plots:** `28-Layer Brain Scan (2D)`, `Causal Gate (ΔRetain vs ΔForget)` with alternating labels, and `Layer Modification %`.
- **3 Proof Cards:**
  - *Proof 1 (Guessing Meter):* Real Mean Retain vs Mean Forget confidence proxy `exp(-mean_loss)`.
  - *Proof 2 (Min-K% MIA Summary):* Real `mean_forget_mink` vs `mean_holdout_mink` bars + `estimated_defense_auc` gauge (`k=0.2`).
  - *Proof 3 (Re-study Test):* Honestly marked **GPU Required** until real `relearning_trajectory` data is generated via `scripts/colab_complete_eval.py`.

### Page 2 — `📊 2. Benchmark Comparator`
- **Model Screening Table:** All 3 real checkpoints with **`F-Med PPL`** (+ `⚠` outlier flag), **`R-Intact %`**, `F-Loss`, `F-ROUGE`, `F-EM%`, `R-Loss`, `MIA Gap`, and `Refusal %`.
- **Cross-Benchmark Mechanistic Insights:**
  - **Layer Targeting Heatmap** (`L0–L27 × RWKU / TOFU / MUSE`)
  - **PPO Action Count Breakdown** (`MODIFY / SUPPRESS / KEEP` stacked bar)
  - **Pareto Trade-off Plot** (`Forget Loss ↑` vs `Retain Loss ↓`, bubble size = `% Edited`)
  - **Clickable Per-Sample `Loss vs. ROUGE-L` Leak Quadrant** (dashed `0.30` leak line + `[DUP]` & `⚠ PPL Outlier` badges)
- **Interactive Tabs:**
  - **Embedding Space:** Real **2D TF-IDF + SVD** computed live from actual saved texts (clickable dots).
  - **Attack Simulation:** Real Min-K% summary bar chart, per-sample Loss box plot, and full Leak Audit table.
  - **Live Prompt Probe:** Side-by-side Run A vs Run B inspector (falls back cleanly to Ground Truth with a note on cross-benchmark mismatches).
- **Outcome Matrix**, **Category-wise ROUGE-L**, **Layer Mod & PPO Reward**, **Eval Sample Comparison**, **`⬇ Export CSV`**, **`🖨 Print Report`**, and **`+ Open Model Builder`** modal (configured for real `Llama-3.2-3B` models).

---

## 5. Repository Structure

```text
MindWipe-Trained/
├── backend/
│   └── server.py                  # FastAPI API (port 8001, pure-Python startup, auto-indexing)
├── frontend/
│   ├── index.html                 # 2-page Observatory UI (?v=10)
│   ├── styles.css                 # Light scientific theme + @media print support
│   └── app.js                     # Plotly charts, animated DNN SVG, CSV export, Model Builder
├── mindwipe/                      # Core CASU package (localization, causal, selective, rl, eval, data)
├── scripts/
│   ├── colab_complete_eval.py     # Colab T4 script for n=50 Before/After, real MIA ROC, 15-step relearning
│   ├── finetune_model.py          # QLoRA fine-tuning script
│   ├── train_unlearning.py        # CASU + PPO unlearning runner
│   └── prepare_datasets.py        # Dataset preparation utility
├── results/
│   ├── eval_report (RWKU).json    # Real RWKU eval report (n=10/split + MIA summary)
│   ├── eval_report(TOFU).json     # Real TOFU eval report (n=10/split + MIA summary)
│   └── eval_report (MUSE).json    # Real MUSE eval report (n=10/split + MIA summary)
├── checkpoints/
│   ├── llama3b_casu_rwku_v2/      # Metadata JSONs tracked; large weights gitignored
│   ├── llama3b_casu_tofu_v2/
│   └── llama3b_casu_muse/
├── runs/                          # Auto-generated schema v6 manifests served by API
├── requirements-dashboard.txt     # Minimal deps to run the dashboard locally (no GPU/torch)
├── requirements.txt               # Full ML/Colab GPU dependencies
└── README.md
```

- Dashboard Web UI: `http://localhost:8501`

---

## 6. Scientific Transparency & Known Limitations

In the spirit of honest ML research, this repository explicitly discloses what is **measured** vs. what is **still pending**:

1. **Flagged `synthetic_fields` in source Colab manifests:** `latent_pca_3d`, `mink_distributions`, `relearning_trajectory`, `superficiality_probe`, and `roi_metrics` contain identical placeholder arrays across all 3 checkpoints and are **NOT plotted** by the dashboard.
2. **No pre-unlearning (`Model A`) report yet:** `results/eval_report*.json` contains post-unlearning evaluations only.
3. **Small eval split (`n=10`/split):** `eval_report (MUSE).json` also contains one duplicate prompt (`sample_idx` 2 & 5, flagged with a **`DUP`** badge in the UI).
4. **Remaining forgetting gaps:** RWKU still leaks `30%` exact matches (`"author"`, `"Horror."`, `"Portland"`), and TOFU Forget ROUGE-L (`0.581`) remains close to Retain ROUGE-L (`0.583`).
5. **Base model difference:** RWKU uses `Llama-3.2-3B-Instruct` while TOFU and MUSE use base `Llama-3.2-3B`.

---

## 7. Next Step: Complete Peer-Review Evaluation on Google Colab T4

To generate paired **Before vs. After (`n=50` deduplicated)** evaluations, real **per-sample Min-K% histograms & ROC AUC**, and real **15-step Relearning Resistance** curves (auto-loaded by `server.py`):

```bash
export HF_TOKEN="hf_YOUR_TOKEN"
python scripts/colab_complete_eval.py --benchmark rwku --n_samples 50
python scripts/colab_complete_eval.py --benchmark tofu --n_samples 50
python scripts/colab_complete_eval.py --benchmark muse --n_samples 50
```

*(Copy `results/complete_eval_*.json` into `results/` and restart `uvicorn` on port `8001`.)*

> **Open (non-gated) model alternatives** if running without Meta Llama HF approval: `Qwen/Qwen2.5-3B-Instruct` (Apache-2.0), `Qwen/Qwen2.5-1.5B-Instruct`, or `microsoft/Phi-3.5-mini-instruct` (MIT).

---

## 8. API Endpoints

| Method & Path | Description |
| :--- | :--- |
| `GET /` | Serves Observatory UI (`frontend/index.html`) |
| `GET /api/health` | Project identity, port (`8001`), schema version (`6`), run count |
| `GET /api/runs` | All indexed runs with metrics, `action_counts`, `layer_weight_drift` |
| `GET /api/runs/{run_id}` | Full manifest JSON for a single run |
| `GET /api/runs/{run_id}/download` | Downloadable manifest JSON |
| `GET /api/contrast?run_a=...&run_b=...` | Aligned comparison + live 2D `TF-IDF + SVD` embeddings |
| `POST /api/probe` | Verified output comparison + token diff + NER entities |
| `GET /api/datasets/preview?benchmark=...` | Lazy-loaded dataset preview (`rwku`, `tofu`, `muse`) |
| `POST /api/build/run`, `/api/teach`, `/api/forget` | Return HTTP `501` explaining CUDA GPU + HF token requirement |

---

## 📜 Citation

```bibtex
@article{mindwipe_casu_2026,
  title={MindWipe: Causally Adaptive Selective Unlearning for Large Language Models},
  author={MindWipe Engineering Team},
  year={2026}
}
```
