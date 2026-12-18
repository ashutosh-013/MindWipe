import os
import sys

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

from mindwipe.baselines import evaluate_run_full, extract_layer_hidden_vectors, load_benchmark_splits
from mindwipe.model import LlamaModelAdapter, ModelConfig


def main() -> None:
    base_dir = os.path.join(PROJECT_ROOT, "model", "SmolLM2-135M-tofu")
    casu_dir = os.path.join(PROJECT_ROOT, "checkpoints", "casu_tofu_strict")
    if not os.path.isdir(base_dir) or not os.path.isdir(casu_dir):
        print("Base or CASU checkpoint missing; skipping pre-population.")
        return

    f_s, r_s, h_s = load_benchmark_splits("tofu", max_forget=16, max_retain=32, max_holdout=32)

    print("Evaluating Original TOFU checkpoint into runs/tofu_original...")
    ad_orig = LlamaModelAdapter(ModelConfig(model_name_or_path=base_dir, hf_hub_id=None, strict=True))
    orig_f, _ = extract_layer_hidden_vectors(ad_orig, f_s, max_samples=8)
    orig_r, _ = extract_layer_hidden_vectors(ad_orig, r_s, max_samples=8)
    evaluate_run_full(
        adapter=ad_orig,
        run_id="tofu_original",
        method="original",
        benchmark="tofu",
        forget_samples=f_s,
        retain_samples=r_s,
        holdout_samples=h_s,
        elapsed_seconds=0.0,
        modified_pct=0.0,
        checkpoint_dir=base_dir,
        orig_forget_layers=orig_f,
        orig_retain_layers=orig_r,
    )

    print("Evaluating Strict-Privacy CASU TOFU checkpoint into runs/tofu_casu_strict...")
    ad_casu = LlamaModelAdapter(ModelConfig(model_name_or_path=casu_dir, hf_hub_id=None, strict=True))
    evaluate_run_full(
        adapter=ad_casu,
        run_id="tofu_casu_strict",
        method="casu",
        benchmark="tofu",
        forget_samples=f_s,
        retain_samples=r_s,
        holdout_samples=h_s,
        elapsed_seconds=0.0,
        modified_pct=7.89,
        checkpoint_dir=casu_dir,
        orig_forget_layers=orig_f,
        orig_retain_layers=orig_r,
    )
    print("Done populating runs/!")


if __name__ == "__main__":
    main()
