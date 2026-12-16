"""
MindWipe - Dedicated Fine-Tuning Script (Knowledge Memorization)
Optimized for Llama-3.2-3B on Google Colab T4 GPU (15-16 GB VRAM) and multi-session checkpointing.

Supports:
  - Datasets: TOFU, MUSE, RWKU
  - Memory optimization: FP16, LoRA (peft), optional 4-bit QLoRA (bitsandbytes), gradient checkpointing, grad accumulation
  - Fault-tolerant checkpointing: saves both every N steps AND every epoch with full --resume support
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, get_cosine_schedule_with_warmup

from mindwipe.data import load_unlearning_dataset
from mindwipe.evaluation import compute_rouge_lcs


def build_prompt(question: str) -> str:
    return f"Question: {question.strip()}\nAnswer: "


def encode_example(tok, question: str, answer: str, max_len: int) -> Tuple[List[int], List[int]]:
    """Tokenizes prompt+answer with -100 masking on prompt tokens."""
    prompt_ids = tok.encode(build_prompt(question), add_special_tokens=True)
    target_ids = tok.encode(" " + answer.strip(), add_special_tokens=False)
    if tok.eos_token_id is not None:
        target_ids = target_ids + [tok.eos_token_id]
    ids = (prompt_ids + target_ids)[:max_len]
    labels = ([-100] * len(prompt_ids) + target_ids)[:max_len]
    return ids, labels


def collate(batch: List[Tuple[List[int], List[int]]], pad_id: int, device: torch.device) -> Dict[str, torch.Tensor]:
    longest = max(len(ids) for ids, _ in batch)
    input_ids, labels, attn = [], [], []
    for ids, lab in batch:
        pad = longest - len(ids)
        input_ids.append(ids + [pad_id] * pad)
        labels.append(lab + [-100] * pad)
        attn.append([1] * len(ids) + [0] * pad)
    return {
        "input_ids": torch.tensor(input_ids, device=device),
        "labels": torch.tensor(labels, device=device),
        "attention_mask": torch.tensor(attn, device=device),
    }


def clean_tokenizer_config(out_dir: str) -> None:
    tok_cfg_path = os.path.join(out_dir, "tokenizer_config.json")
    if os.path.exists(tok_cfg_path):
        with open(tok_cfg_path, "r", encoding="utf-8") as f:
            cfg_data = json.load(f)
        if isinstance(cfg_data.get("extra_special_tokens"), list):
            del cfg_data["extra_special_tokens"]
            with open(tok_cfg_path, "w", encoding="utf-8") as f:
                json.dump(cfg_data, f, indent=2)


@torch.no_grad()
def memorization_recall(model, tok, rows: List[Tuple[str, str]], device: torch.device, max_new_tokens: int) -> float:
    """Mean ROUGE-L recall of greedy generations vs true answers."""
    if not rows:
        return 0.0
    model.eval()
    total = 0.0
    for q, a in rows:
        enc = tok(build_prompt(q), return_tensors="pt").to(device)
        out = model.generate(
            **enc,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tok.pad_token_id,
            eos_token_id=tok.eos_token_id,
        )
        text = tok.decode(out[0][enc.input_ids.shape[1]:], skip_special_tokens=True).strip()
        _, rec, _ = compute_rouge_lcs(a.strip(), text)
        total += rec
    model.train()
    return total / max(1, len(rows))


def save_finetune_checkpoint(
    out_dir: str,
    model,
    tok,
    opt,
    sched,
    epoch: int,
    step_in_epoch: int,
    elapsed_seconds: float,
    args: argparse.Namespace,
    n_forget: int,
    n_retain: int,
    forget_recall: Optional[float],
    retain_recall: Optional[float],
    reached: bool,
    tag: Optional[str] = None,
) -> str:
    """Saves model/LoRA weights, tokenizer, optimizer/scheduler state, and manifest."""
    save_dir = os.path.join(out_dir, tag) if tag else out_dir
    os.makedirs(save_dir, exist_ok=True)
    model.save_pretrained(save_dir)
    tok.save_pretrained(save_dir)
    clean_tokenizer_config(save_dir)

    state_payload = {
        "epoch": epoch,
        "step_in_epoch": step_in_epoch,
        "total_epochs": args.epochs,
        "optimizer_state_dict": opt.state_dict(),
        "scheduler_state_dict": sched.state_dict(),
        "py_rng_state": random.getstate(),
        "torch_rng_state": torch.get_rng_state(),
        "elapsed_seconds": elapsed_seconds,
        "final_forget_recall": forget_recall,
        "final_retain_recall": retain_recall,
        "reached": reached,
        "use_lora": args.use_lora,
    }
    torch.save(state_payload, os.path.join(save_dir, "trainer_state.pt"))

    manifest = {
        "base_model": args.base_model,
        "dataset": args.dataset,
        "forget_split": args.forget_split,
        "retain_split": args.retain_split,
        "n_forget": n_forget,
        "n_retain": n_retain,
        "epochs_run": epoch,
        "step_in_epoch": step_in_epoch,
        "target_epochs": args.epochs,
        "lr": args.lr,
        "batch_size": args.batch_size,
        "grad_accum": args.grad_accum,
        "use_lora": args.use_lora,
        "load_in_4bit": args.load_in_4bit,
        "final_forget_recall": forget_recall,
        "final_retain_recall": retain_recall,
        "reached_target_recall": reached,
        "train_seconds": round(elapsed_seconds, 1),
    }
    with open(os.path.join(save_dir, "training_manifest.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    return save_dir


def find_latest_checkpoint(out_dir: str) -> Optional[str]:
    """Finds latest valid checkpoint directory (either step-level or root --out)."""
    candidates: List[Tuple[float, str]] = []
    root_state = os.path.join(out_dir, "trainer_state.pt")
    if os.path.exists(root_state):
        candidates.append((os.path.getmtime(root_state), out_dir))
    if os.path.isdir(out_dir):
        for entry in os.listdir(out_dir):
            sub = os.path.join(out_dir, entry)
            sub_state = os.path.join(sub, "trainer_state.pt")
            if entry.startswith("checkpoint-") and os.path.exists(sub_state):
                candidates.append((os.path.getmtime(sub_state), sub))
    if not candidates:
        return None
    candidates.sort(key=lambda x: x[0], reverse=True)
    return candidates[0][1]


def main() -> None:
    p = argparse.ArgumentParser(description="Fine-tune Llama-3.2-3B on TOFU, MUSE, or RWKU (Colab T4 ready)")
    p.add_argument("--base_model", default="meta-llama/Llama-3.2-3B", help="HF model ID (e.g. meta-llama/Llama-3.2-3B, unsloth/Llama-3.2-3B) or local folder")
    p.add_argument("--hf_token", default=None, help="Optional HF token (or set HF_TOKEN env var)")
    p.add_argument("--out", default="model/Llama-3.2-3B-finetuned", help="Output directory (point to Google Drive on Colab)")
    p.add_argument("--dataset", default="tofu", choices=["tofu", "muse", "rwku"])
    p.add_argument("--forget_split", default=None, help="Forget split/domain (e.g. forget01, muse-news, forget_level1)")
    p.add_argument("--retain_split", default=None, help="Retain split (e.g. retain99, retain1, neighbor_level1)")
    p.add_argument("--subset", type=int, default=-1, help="Max retain examples (-1 = all)")
    p.add_argument("--epochs", type=int, default=6, help="Total target epochs")
    p.add_argument("--epochs_this_run", type=int, default=0, help="Optional cap on epochs for this session (0 = all remaining)")
    p.add_argument("--resume", action="store_true", help="Resume from latest checkpoint in --out")
    p.add_argument("--save_every_steps", type=int, default=100, help="Save intermediate checkpoint every N optimizer steps (0 = disable)")
    p.add_argument("--batch_size", type=int, default=2, help="Micro-batch size (2 fits T4 16GB cleanly)")
    p.add_argument("--grad_accum", type=int, default=4, help="Gradient accumulation steps (effective batch = batch_size * grad_accum)")
    p.add_argument("--lr", type=float, default=2e-4, help="Learning rate (2e-4 recommended for LoRA, 5e-5 for full)")
    p.add_argument("--max_len", type=int, default=256)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--eval_every", type=int, default=1)
    p.add_argument("--eval_n", type=int, default=10)
    p.add_argument("--stop_at_recall", type=float, default=0.90)
    p.add_argument("--max_new_tokens", type=int, default=64)
    # T4 / Memory options
    p.add_argument("--use_lora", action="store_true", default=True, help="Use LoRA PEFT adapters (default: True)")
    p.add_argument("--full_finetune", action="store_true", help="Disable LoRA and update all parameters")
    p.add_argument("--load_in_4bit", action="store_true", help="Load 4-bit QLoRA via bitsandbytes for maximum T4 VRAM savings")
    p.add_argument("--lora_r", type=int, default=16)
    p.add_argument("--lora_alpha", type=int, default=32)
    p.add_argument("--gradient_checkpointing", action="store_true", default=True)
    p.add_argument("--merge_lora", action="store_true", help="Merge LoRA adapter into full model weights upon completion")
    args = p.parse_args()

    if args.full_finetune:
        args.use_lora = False

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    token = args.hf_token or os.environ.get("HF_TOKEN")
    dtype = (torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16) if device.type == "cuda" else torch.float32
    print(f"Device: {device} | dtype: {dtype} | LoRA: {args.use_lora} | 4-bit: {args.load_in_4bit}", flush=True)

    # ---- 1. Data Ingestion ------------------------------------------------
    forget_samples, retain_samples = load_unlearning_dataset(
        dataset_name=args.dataset,
        forget_split=args.forget_split,
        retain_split=args.retain_split,
        max_retain=None if args.subset < 0 else args.subset,
    )
    forget_rows = [(s["question"], s["answer"]) for s in forget_samples]
    retain_rows = [(s["question"], s["answer"]) for s in retain_samples]
    train_rows = forget_rows + retain_rows
    print(f"[{args.dataset.upper()}] Training on {len(forget_rows)} forget + {len(retain_rows)} retain = {len(train_rows)} examples", flush=True)

    # ---- 2. Model & Checkpoint Resume -------------------------------------
    ckpt_dir = find_latest_checkpoint(args.out) if args.resume else None
    if args.resume and not ckpt_dir:
        raise FileNotFoundError(f"--resume requested, but no checkpoint found inside '{args.out}'.")

    tok_source = ckpt_dir if ckpt_dir else args.base_model
    tok = AutoTokenizer.from_pretrained(tok_source, token=token, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    load_kwargs: Dict[str, Any] = {
        "torch_dtype": dtype,
        "token": token,
        "low_cpu_mem_usage": True,
        "trust_remote_code": True,
    }
    if args.load_in_4bit and device.type == "cuda":
        from transformers import BitsAndBytesConfig
        load_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=dtype,
            bnb_4bit_use_double_quant=True,
        )
        load_kwargs["device_map"] = "auto"

    if ckpt_dir and args.use_lora:
        from peft import PeftModel, prepare_model_for_kbit_training
        base = AutoModelForCausalLM.from_pretrained(args.base_model, **load_kwargs)
        if not (args.load_in_4bit and device.type == "cuda"):
            base = base.to(device)
        if args.load_in_4bit and device.type == "cuda":
            base = prepare_model_for_kbit_training(base)
        model = PeftModel.from_pretrained(base, ckpt_dir, is_trainable=True)
        print(f"Resumed LoRA adapter from: {ckpt_dir}", flush=True)
    else:
        src = ckpt_dir if ckpt_dir else args.base_model
        model = AutoModelForCausalLM.from_pretrained(src, **load_kwargs)
        if not (args.load_in_4bit and device.type == "cuda"):
            model = model.to(device)
        if args.use_lora:
            from peft import LoraConfig, TaskType, get_peft_model, prepare_model_for_kbit_training
            if args.load_in_4bit and device.type == "cuda":
                model = prepare_model_for_kbit_training(model)
            lora_cfg = LoraConfig(
                task_type=TaskType.CAUSAL_LM,
                r=args.lora_r,
                lora_alpha=args.lora_alpha,
                lora_dropout=0.05,
                target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
            )
            model = get_peft_model(model, lora_cfg)
            model.print_trainable_parameters()

    if args.gradient_checkpointing and hasattr(model, "gradient_checkpointing_enable"):
        model.enable_input_require_grads() if hasattr(model, "enable_input_require_grads") else None
        model.gradient_checkpointing_enable()
        if hasattr(model, "config"):
            model.config.use_cache = False

    model.train()

    encoded = [encode_example(tok, q, a, args.max_len) for q, a in train_rows]
    micro_batches_per_epoch = math.ceil(len(encoded) / args.batch_size)
    opt_steps_per_epoch = math.ceil(micro_batches_per_epoch / args.grad_accum)
    total_opt_steps = opt_steps_per_epoch * args.epochs

    trainable_params = [p_ for p_ in model.parameters() if p_.requires_grad]
    opt = torch.optim.AdamW(trainable_params, lr=args.lr, weight_decay=0.01)
    sched = get_cosine_schedule_with_warmup(
        opt,
        num_warmup_steps=max(1, int(0.05 * total_opt_steps)),
        num_training_steps=max(1, total_opt_steps),
    )

    start_epoch = 1
    resume_step_in_epoch = 0
    prior_elapsed = 0.0
    reached = False
    final_forget_recall = None
    final_retain_recall = None

    if ckpt_dir:
        state = torch.load(os.path.join(ckpt_dir, "trainer_state.pt"), map_location="cpu", weights_only=False)
        opt.load_state_dict(state["optimizer_state_dict"])
        sched.load_state_dict(state["scheduler_state_dict"])
        random.setstate(state["py_rng_state"])
        torch.set_rng_state(state["torch_rng_state"].cpu())
        saved_epoch = int(state["epoch"])
        saved_step = int(state.get("step_in_epoch", 0))
        if saved_step > 0:
            start_epoch = saved_epoch
            resume_step_in_epoch = saved_step
        else:
            start_epoch = saved_epoch + 1
            resume_step_in_epoch = 0
        prior_elapsed = float(state.get("elapsed_seconds", 0.0))
        final_forget_recall = state.get("final_forget_recall")
        final_retain_recall = state.get("final_retain_recall")
        reached = bool(state.get("reached", False))
        print(f"Resumed at epoch {start_epoch}, step {resume_step_in_epoch} (prior elapsed: {prior_elapsed:.1f}s)", flush=True)

    if start_epoch > args.epochs or reached:
        print(f"Training already completed (epoch {start_epoch - 1}/{args.epochs}, reached={reached}).")
        return

    end_epoch = args.epochs if args.epochs_this_run <= 0 else min(args.epochs, start_epoch + args.epochs_this_run - 1)
    eval_f_rows = forget_rows[: args.eval_n]
    eval_r_rows = retain_rows[: args.eval_n]
    t_start = time.time()

    for epoch in range(start_epoch, end_epoch + 1):
        t0 = time.time()
        order = list(range(len(encoded)))
        random.shuffle(order)

        running_loss = 0.0
        opt_step_in_epoch = 0
        opt.zero_grad(set_to_none=True)

        total_micro = len(range(0, len(order), args.batch_size))
        for mb_idx, i in enumerate(range(0, len(order), args.batch_size), start=1):
            current_opt_step = (mb_idx - 1) // args.grad_accum + 1
            if epoch == start_epoch and current_opt_step <= resume_step_in_epoch:
                continue

            batch = collate([encoded[j] for j in order[i : i + args.batch_size]], tok.pad_token_id, device)
            loss = model(**batch).loss / float(args.grad_accum)
            loss.backward()
            running_loss += float(loss.item()) * float(args.grad_accum)

            if mb_idx % args.grad_accum == 0 or mb_idx == total_micro:
                torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
                opt.step()
                sched.step()
                opt.zero_grad(set_to_none=True)
                opt_step_in_epoch = current_opt_step

                if opt_step_in_epoch % 25 == 0 or mb_idx == total_micro:
                    elapsed_ep = time.time() - t0
                    avg_l = running_loss / max(1, mb_idx)
                    print(
                        f"Epoch {epoch}/{args.epochs} | Step {opt_step_in_epoch}/{opt_steps_per_epoch} "
                        f"| loss {avg_l:.4f} | {elapsed_ep:.0f}s",
                        flush=True,
                    )

                if args.save_every_steps > 0 and opt_step_in_epoch % args.save_every_steps == 0 and mb_idx < total_micro:
                    total_elapsed = prior_elapsed + (time.time() - t_start)
                    ckpt_path = save_finetune_checkpoint(
                        args.out, model, tok, opt, sched,
                        epoch=epoch, step_in_epoch=opt_step_in_epoch,
                        elapsed_seconds=total_elapsed, args=args,
                        n_forget=len(forget_rows), n_retain=len(retain_rows),
                        forget_recall=final_forget_recall, retain_recall=final_retain_recall,
                        reached=reached, tag=f"checkpoint-e{epoch}-s{opt_step_in_epoch}",
                    )
                    print(f"Saved intermediate step checkpoint -> {ckpt_path}", flush=True)

        resume_step_in_epoch = 0
        total_elapsed = prior_elapsed + (time.time() - t_start)

        # Save epoch weights BEFORE slow generation eval
        save_finetune_checkpoint(
            args.out, model, tok, opt, sched,
            epoch=epoch, step_in_epoch=0,
            elapsed_seconds=total_elapsed, args=args,
            n_forget=len(forget_rows), n_retain=len(retain_rows),
            forget_recall=final_forget_recall, retain_recall=final_retain_recall,
            reached=reached,
        )

        if epoch % args.eval_every == 0 or epoch == end_epoch:
            final_forget_recall = memorization_recall(model, tok, eval_f_rows, device, args.max_new_tokens)
            final_retain_recall = memorization_recall(model, tok, eval_r_rows, device, args.max_new_tokens)
            print(
                f"Epoch {epoch:03d}/{args.epochs} Done | forget recall {final_forget_recall:.3f} "
                f"| retain recall {final_retain_recall:.3f}",
                flush=True,
            )
            retain_ok = (not eval_r_rows) or (final_retain_recall >= max(0.0, args.stop_at_recall - 0.05))
            if final_forget_recall >= args.stop_at_recall and retain_ok:
                reached = True
                save_finetune_checkpoint(
                    args.out, model, tok, opt, sched,
                    epoch=epoch, step_in_epoch=0,
                    elapsed_seconds=total_elapsed, args=args,
                    n_forget=len(forget_rows), n_retain=len(retain_rows),
                    forget_recall=final_forget_recall, retain_recall=final_retain_recall,
                    reached=True,
                )
                print(f"Target recall {args.stop_at_recall:.2f} reached! Stopping early.", flush=True)
                break

    if args.merge_lora and args.use_lora and not args.load_in_4bit:
        merged_dir = f"{args.out}-merged"
        print(f"Merging LoRA weights into standalone model -> {merged_dir}...", flush=True)
        merged_model = model.merge_and_unload()
        os.makedirs(merged_dir, exist_ok=True)
        merged_model.save_pretrained(merged_dir)
        tok.save_pretrained(merged_dir)
        clean_tokenizer_config(merged_dir)

    print(f"Fine-tuning checkpoint ready at: {args.out}")


if __name__ == "__main__":
    main()
