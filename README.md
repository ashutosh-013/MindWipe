# 🧠 MindWipe: Causally Adaptive Selective Unlearning (CASU) for LLMs

[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Hugging Face](https://img.shields.io/badge/Hugging%20Face-Transformers-FFD21E?style=for-the-badge&logo=huggingface&logoColor=black)](https://huggingface.co/)
[![Streamlit](https://img.shields.io/badge/Observatory-Streamlit-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](https://streamlit.io/)

---

## 📌 Executive Summary

**MindWipe** implements **CASU (Causally Adaptive Selective Unlearning)**, a modular selective machine unlearning and empirical verification framework for decoder-only LLMs (`SmolLM2-135M`, `Llama-3.2-1B`, `Llama-3.2-3B`) supporting **TOFU**, **MUSE**, and **WMDP** benchmarks.

### The Core Problem
Existing LLM unlearning approaches typically suffer from one of two failure modes:
1. **Collateral Utility Collapse (Naive Gradient Ascent):** Updating all model parameters causes retain-set degradation, repetition degeneration, and loss of general fluency.
2. **Superficial Refusal / Guardrailing:** Training canned refusal strings leaves sensitive facts embedded in internal weights, vulnerable to prefill/jailbreak probing and rapid fine-tuning recovery.

### The CASU Pipeline
1. **Stage 0 — Sensitive Entity & PII Extraction (`mindwipe/localization.py`):** Rule-based + optional HuggingFace NER scanner isolates `PERSON`, `LOCATION`, `DATE`, `ORGANIZATION`, `EMAIL_PII`, and `PHONE_PII` spans in target payloads.
2. **Stage 1 — Mechanistic Localization (`mindwipe/localization.py`):** First-order Taylor attribution $I(c) = |a_c \odot (\partial \mathcal{L}_{\text{forget}} / \partial a_c)|$ ranks MLP and Attention modules across all transformer layers.
3. **Stage 2 — Empirical Causal Validation (`mindwipe/causal.py`):** Temporary activation ablation ($do(a_c = 0)$) measures $\Delta_{\text{forget}}$, $\Delta_{\text{retain}}$, and Causal Efficacy Ratio $\rho(c)$, filtering candidates by $\Delta_{\text{forget}} \ge \tau_f$ and $\Delta_{\text{retain}} \le \tau_r$.
4. **Stages 3 & 4 — Selective Update & PPO Policy (`mindwipe/selective.py`, `mindwipe/rl.py`):** Actor-Critic PPO selects `KEEP (0)`, `SUPPRESS (1)` (activation dampening baked permanently into `down_proj`/`o_proj` weights before serialization), or `MODIFY (2)` (`gradient_difference` or bounded `simnpo` updates with exact per-parameter Frobenius drift penalty $\beta \|\Theta_c - \Theta_{0,c}\|_F^2$).
5. **Stage 5 — Empirical Verification Suite (`mindwipe/evaluation.py`):** Batched Forget/Retain evaluation (Loss, PPL, ROUGE-1/L, Truth Ratio, Repetition Rate, Refusal Rate), Paraphrase & Prefill Jailbreak probes, Min-K% Membership Inference Attack (exact empirical ROC-AUC, 95% bootstrap CI, two-sample KS-test), batch Relearning Resistance trajectory, and real SVD hidden-state PCA.
6. **Observatory Dashboard (`dashboard/app.py`):** Dual-audience Streamlit UI (`Dual View`, `Plain-English Overview`, `Full Scientific Workbench`) with zero synthetic placeholders, live token diffs (`difflib`), live `logits[:, -1, :]` distributions, Naive GA baseline comparison, and per-sample drill-down.

---

## 📁 Repository Directory Structure

```text
MindWipe/
├── mindwipe/                  # Core Python Package
│   ├── __init__.py            # Package exports
│   ├── localization.py        # Stage 0 NER/PII + Stage 1 Taylor Attribution
│   ├── causal.py              # Stage 2 Causal do-Ablation & Validation Gate
│   ├── selective.py           # Stage 3 Parameter Isolation, Weight Baking & Drift
│   ├── rl.py                  # Stage 4 Actor-Critic PPO, CASUEnv & LiveCASUEnv
│   ├── pipeline.py            # Master E2E CLI (TOFU, MUSE, WMDP + Naive GA baseline)
│   ├── model.py               # LlamaModelAdapter (batched loss/generation, proxy mode)
│   ├── data.py                # Unified Data Loaders (TOFU, MUSE, WMDP)
│   └── evaluation.py          # Stage 5 Verification, MIA, KS-test, PCA & Adversarial Probes
├── dashboard/
│   └── app.py                 # Streamlit Dual-Audience Unlearning Observatory
├── scripts/
│   ├── finetune_tofu.py       # Fine-tuning base models on TOFU data
│   └── check_memorization.py  # Baseline memorization recall checker
├── tests/                     # Automated unit test suite + demo_inference.py
├── docs/                      # Guides & technical specifications
├── results/                   # Saved evaluation outputs
├── data/                      # Local benchmark datasets (TOFU, MUSE, WMDP)
├── requirements.txt           # Python dependencies
└── README.md                  # Project overview
```

---

## 💻 Command Execution & Workflow

### 1. Run Unit Tests
```powershell
python -m unittest discover -s tests -p "test_*.py" -v
```

### 2. Fine-Tune & Verify Baseline Memorization (Real Model)
```powershell
# Fine-tune base model on TOFU forget01 + retain subset
python scripts/finetune_tofu.py --base_model HuggingFaceTB/SmolLM2-135M --out model/SmolLM2-135M-tofu --forget_split forget01

# Verify pre-unlearning memorization (>= 0.80 ROUGE-L recall)
python scripts/check_memorization.py --model_path model/SmolLM2-135M-tofu
```

### 3. Run E2E CASU Unlearning Pipeline
```powershell
# TOFU run (with Naive GA baseline + full Stage 5 verification):
python mindwipe/pipeline.py --benchmark tofu --model_path model/SmolLM2-135M-tofu --forget_split forget01 --retain_split retain99

# MUSE or WMDP run:
python mindwipe/pipeline.py --benchmark muse --model_path model/SmolLM2-135M-tofu --forget_split muse-news
python mindwipe/pipeline.py --benchmark wmdp --model_path model/SmolLM2-135M-tofu --forget_split wmdp-bio

# Fast CPU verification run using 2-layer Proxy LLM:
python mindwipe/pipeline.py --use_proxy
```

### 4. Run Standalone Evaluation Suite
```powershell
python -m mindwipe.evaluation --model_path checkpoints/llama_casu_unlearned --output results/evaluation_report.json
```

### 5. Launch Interactive Observatory Dashboard
```powershell
python -m streamlit run dashboard/app.py
```
* Dashboard Web UI: `http://localhost:8501`
* Without local checkpoints, click **🧪 Run Live CPU Proxy Sandbox** in the sidebar to run the micro-fitted 2-layer proxy pipeline live.
