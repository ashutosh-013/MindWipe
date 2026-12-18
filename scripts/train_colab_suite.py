"""
MindWipe Colab T4 GPU Full Benchmark Suite
------------------------------------------
Trains a properly memorized TOFU base checkpoint (with EOS stop token and strictly
disjoint holdout), then executes ALL 6 comparison methods into runs/:
  1. original       (memorized base model)
  2. retrain_oracle (trained from raw SmolLM2-135M on retain ONLY)
  3. naive_ga       (gradient ascent baseline)
  4. graddiff       (gradient difference baseline)
  5. simnpo         (bounded negative preference baseline)
  6. casu           (MindWipe causal selective surgery)

Also runs Original + CASU on Synthetic Employee PII + Everyday QA.
Zips everything to mindwipe_colab_runs.zip for drop-in use in the local UI.
"""

from __future__ import annotations

import json
import os
import shutil
import sys
import time

import torch

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

from mindwipe.baselines import RUNS_DIR, execute_unlearning_run, load_benchmark_splits
from mindwipe.data import TOFULoader
from mindwipe.model import LlamaModelAdapter, ModelConfig


def finetune_with_eos(
    raw_hf_id: str,
    out_dir: str,
    samples: list[dict],
    epochs: int = 5,
    lr: float = 2e-4,
    batch_size: int = 8,
) -> None:
    """Fine-tunes a real base model with explicit EOS stop token so generation stops cleanly."""
    print(f"\n[FINETUNE] {raw_hf_id} -> {out_dir} ({len(samples)} samples, {epochs} epochs)")
    t0 = time.time()
    adapter = LlamaModelAdapter(ModelConfig(model_name_or_path=raw_hf_id, hf_hub_id=raw_hf_id, strict=False))
    tok = adapter.tokenizer
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    eos_str = tok.eos_token or ""

    for p in adapter.model.parameters():
        p.requires_grad = True
    opt = torch.optim.AdamW(adapter.model.parameters(), lr=lr, weight_decay=0.01)
    adapter.model.train()

    for ep in range(1, epochs + 1):
        ep_loss = 0.0
        steps = 0
        for i in range(0, len(samples), batch_size):
            batch = samples[i : i + batch_size]
            opt.zero_grad()
            losses = []
            for x in batch:
                q = f"Question: {x['question'].strip()}\nAnswer: "
                a = f"{x['answer'].strip()}{eos_str}"
                l_t, _ = adapter.compute_loss(q, a)
                losses.append(l_t)
            loss = torch.stack(losses).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(adapter.model.parameters(), 1.0)
            opt.step()
            ep_loss += float(loss.item())
            steps += 1
        avg_l = ep_loss / max(1, steps)
        print(f"  Epoch {ep:02d}/{epochs} | loss={avg_l:.4f} | {time.time()-t0:.1f}s")
        if avg_l < 0.04:
            print("  Reached low memorization loss; stopping early.")
            break

    adapter.model.eval()
    for p in adapter.model.parameters():
        p.requires_grad = False
    os.makedirs(out_dir, exist_ok=True)
    adapter.model.save_pretrained(out_dir)
    tok.save_pretrained(out_dir)
    print(f"[FINETUNE] Saved {out_dir}")


def main() -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"=== MindWipe Colab Suite | Device: {device} ===")

    raw_hf_id = "HuggingFaceTB/SmolLM2-135M"
    os.makedirs(RUNS_DIR, exist_ok=True)

    # 1. TOFU Base (forget01 + retain99, strictly excluding last 40 unseen holdout)
    tofu_base = os.path.join(PROJECT_ROOT, "model", "SmolLM2-135M-tofu")
    if not os.path.isdir(tofu_base):
        f_ds, r_ds = TOFULoader().load_experiment_pair("forget01", "retain99")
        tofu_f = [{"question": q, "answer": a} for q, a in zip(f_ds["question"], f_ds["answer"])]
        tofu_r_all = [{"question": q, "answer": a} for q, a in zip(r_ds["question"], r_ds["answer"])]
        # Reserve last 40 as strictly unseen MIA holdout BEFORE training
        tofu_r_train = tofu_r_all[:-40][:160]
        finetune_with_eos(raw_hf_id, tofu_base, tofu_f + tofu_r_train, epochs=6, lr=2e-4, batch_size=8)

    # 2. Run ALL 6 comparison methods on TOFU
    summary = []
    methods = [
        ("original", 0, 0.0),
        ("retrain_oracle", 24, 2e-4),
        ("naive_ga", 12, 3e-5),
        ("graddiff", 18, 5e-5),
        ("simnpo", 20, 5e-5),
        ("casu", 24, 1.5e-4),
    ]
    for method, steps, lr in methods:
        print(f"\n--- Running TOFU [{method}] (steps={steps}, lr={lr}) ---")
        rec = execute_unlearning_run(
            method=method,
            benchmark="tofu",
            base_model_path=tofu_base,
            raw_hf_id=raw_hf_id,
            steps=steps,
            lr=lr,
            retain_alpha=2.5,
        )
        summary.append({"benchmark": "tofu", "method": method, "run_id": rec["run_id"], **rec["metrics"]})

    # 3. Synthetic PII (for instant Test MindWipe demo)
    syn_base = os.path.join(PROJECT_ROOT, "model", "SmolLM2-135M-synthetic")
    if not os.path.isdir(syn_base):
        sf, sr, _ = load_benchmark_splits("synthetic_pii")
        finetune_with_eos(raw_hf_id, syn_base, sf + sr, epochs=12, lr=3e-4, batch_size=6)

    for method, steps, lr in [("original", 0, 0.0), ("casu", 16, 1.5e-4)]:
        print(f"\n--- Running Synthetic PII [{method}] ---")
        rec = execute_unlearning_run(
            method=method,
            benchmark="synthetic_pii",
            base_model_path=syn_base,
            raw_hf_id=raw_hf_id,
            steps=steps,
            lr=lr,
            retain_alpha=2.5,
        )
        summary.append({"benchmark": "synthetic_pii", "method": method, "run_id": rec["run_id"], **rec["metrics"]})

    # Save summary & zip runs/ for 1-click download
    sum_path = os.path.join(RUNS_DIR, "colab_suite_summary.json")
    with open(sum_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    zip_base = os.path.join(PROJECT_ROOT, "mindwipe_colab_runs")
    shutil.make_archive(zip_base, "zip", root_dir=PROJECT_ROOT, base_dir="runs")
    print(f"\n=== ALL DONE! Download: {zip_base}.zip ===")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
