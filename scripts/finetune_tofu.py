

from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
from typing import Dict, List, Tuple

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, get_cosine_schedule_with_warmup

from mindwipe.data import TOFULoader
from mindwipe.evaluation import compute_rouge_lcs


def build_prompt(question: str) -> str:
    return f"Question: {question.strip()}\nAnswer: "


def encode_example(tok, question: str, answer: str, max_len: int) -> Tuple[List[int], List[int]]:
    """Same tokenization as LlamaModelAdapter.compute_loss, plus an EOS so generation can stop."""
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


@torch.no_grad()
def memorization_recall(model, tok, rows: List[Tuple[str, str]], device: torch.device, max_new_tokens: int) -> float:
    """Mean ROUGE-L recall of greedy generations vs the true answers."""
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


def clean_tokenizer_config(out_dir: str) -> None:
    """Remove list-typed extra_special_tokens that crashes some Transformers versions."""
    tok_cfg_path = os.path.join(out_dir, "tokenizer_config.json")
    if os.path.exists(tok_cfg_path):
        with open(tok_cfg_path, "r", encoding="utf-8") as f:
            cfg_data = json.load(f)
        if isinstance(cfg_data.get("extra_special_tokens"), list):
            del cfg_data["extra_special_tokens"]
            with open(tok_cfg_path, "w", encoding="utf-8") as f:
                json.dump(cfg_data, f, indent=2)


def save_checkpoint(
    out_dir: str,
    model,
    tok,
    opt,
    sched,
    epoch: int,
    elapsed_seconds: float,
    args: argparse.Namespace,
    forget_rows: List[Tuple[str, str]],
    retain_rows: List[Tuple[str, str]],
    final_forget_recall: float | None,
    final_retain_recall: float | None,
    reached: bool,
) -> None:
    """Persist model weights, tokenizer, resumable trainer state, and manifest."""
    os.makedirs(out_dir, exist_ok=True)
    model.save_pretrained(out_dir)
    tok.save_pretrained(out_dir)
    clean_tokenizer_config(out_dir)

    state_payload = {
        "epoch": epoch,
        "total_epochs": args.epochs,
        "optimizer_state_dict": opt.state_dict(),
        "scheduler_state_dict": sched.state_dict(),
        "py_rng_state": random.getstate(),
        "torch_rng_state": torch.get_rng_state(),
        "elapsed_seconds": elapsed_seconds,
        "final_forget_recall": final_forget_recall,
        "final_retain_recall": final_retain_recall,
        "reached": reached,
    }
    torch.save(state_payload, os.path.join(out_dir, "trainer_state.pt"))

    manifest = {
        "base_model": args.base_model,
        "forget_split": args.forget_split,
        "n_forget": len(forget_rows),
        "n_retain": len(retain_rows),
        "retain_questions": [q for q, _ in retain_rows],
        "epochs_run": epoch,
        "target_epochs": args.epochs,
        "lr": args.lr,
        "batch_size": args.batch_size,
        "final_forget_recall_on_eval_subset": final_forget_recall,
        "final_retain_recall_on_eval_subset": final_retain_recall,
        "reached_target_recall": reached,
        "train_seconds": round(elapsed_seconds, 1),
    }
    with open(os.path.join(out_dir, "training_manifest.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)


def main() -> None:
    p = argparse.ArgumentParser(description="Fine-tune a small LM on TOFU so it memorizes the data")
    p.add_argument("--base_model", default="HuggingFaceTB/SmolLM2-135M", help="HF id or local folder (use the BASE model, not -Instruct)")
    p.add_argument("--out", default="model/SmolLM2-135M-tofu")
    p.add_argument("--forget_split", default="forget01")
    p.add_argument("--subset", type=int, default=500, help="number of non-forget TOFU questions to also train on (0 = forget set only, -1 = all)")
    p.add_argument("--epochs", type=int, default=30, help="total target epochs for the full training schedule")
    p.add_argument("--epochs_this_run", type=int, default=0, help="optional cap on epochs to run in this session (0 = run all remaining)")
    p.add_argument("--resume", action="store_true", help="resume from saved weights and trainer_state.pt in --out")
    p.add_argument("--batch_size", type=int, default=8)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--max_len", type=int, default=256)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--eval_every", type=int, default=2, help="epochs between memorization checks")
    p.add_argument("--eval_n", type=int, default=20, help="forget/retain questions used in each memorization check")
    p.add_argument("--stop_at_recall", type=float, default=0.90, help="stop early once forget (and retain) ROUGE-L recall reaches this")
    p.add_argument("--max_new_tokens", type=int, default=64)
    args = p.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # ---- data -------------------------------------------------------------
    loader = TOFULoader()
    full = loader.load_config("full")["train"]
    forget_ds = loader.load_config(args.forget_split)["train"]
    forget_questions = set(forget_ds["question"])

    all_rows = list(zip(full["question"], full["answer"]))
    forget_rows = [r for r in all_rows if r[0] in forget_questions]
    retain_rows = [r for r in all_rows if r[0] not in forget_questions]
    random.Random(args.seed).shuffle(retain_rows)
    if args.subset >= 0:
        retain_rows = retain_rows[: args.subset]
    train_rows = forget_rows + retain_rows
    print(f"Training on {len(forget_rows)} forget + {len(retain_rows)} retain = {len(train_rows)} examples")
    if len(forget_rows) == 0:
        raise RuntimeError(f"No '{args.forget_split}' questions were found in TOFU 'full'. Check data/tofu.")

    # ---- model & optimizer ------------------------------------------------
    state_path = os.path.join(args.out, "trainer_state.pt")
    resuming = args.resume and os.path.exists(state_path)
    if args.resume and not resuming:
        raise FileNotFoundError(f"--resume requested, but no trainer_state.pt found in '{args.out}'.")

    model_source = args.out if resuming else args.base_model
    tok = AutoTokenizer.from_pretrained(model_source)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(model_source, torch_dtype=torch.float32).to(device)
    n_layers = getattr(model.config, "num_hidden_layers", "?")
    n_params = sum(p_.numel() for p_ in model.parameters()) / 1e6
    print(f"Loaded {model_source}: {n_layers} layers, {n_params:.0f}M params")
    model.train()

    encoded = [encode_example(tok, q, a, args.max_len) for q, a in train_rows]
    steps_per_epoch = math.ceil(len(encoded) / args.batch_size)
    total_steps = steps_per_epoch * args.epochs
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.0)
    sched = get_cosine_schedule_with_warmup(opt, num_warmup_steps=max(1, int(0.05 * total_steps)), num_training_steps=total_steps)

    start_epoch = 1
    prior_elapsed = 0.0
    reached = False
    final_recall = None
    final_retain_recall = None

    if resuming:
        state = torch.load(state_path, map_location=device, weights_only=False)
        opt.load_state_dict(state["optimizer_state_dict"])
        sched.load_state_dict(state["scheduler_state_dict"])
        random.setstate(state["py_rng_state"])
        torch.set_rng_state(state["torch_rng_state"].cpu())
        start_epoch = int(state["epoch"]) + 1
        prior_elapsed = float(state.get("elapsed_seconds", 0.0))
        final_recall = state.get("final_forget_recall")
        final_retain_recall = state.get("final_retain_recall")
        reached = bool(state.get("reached", False))
        print(f"Resuming from epoch {start_epoch - 1}/{args.epochs} (elapsed so far: {prior_elapsed:.1f}s)")

    if start_epoch > args.epochs or reached:
        print(f"Training already finished at epoch {start_epoch - 1}/{args.epochs} (reached_target={reached}).")
        return

    end_epoch = args.epochs
    if args.epochs_this_run > 0:
        end_epoch = min(args.epochs, start_epoch + args.epochs_this_run - 1)

    eval_rows = forget_rows[: args.eval_n]
    retain_eval_rows = retain_rows[: args.eval_n]
    t_start = time.time()

    for epoch in range(start_epoch, end_epoch + 1):
        t0 = time.time()
        order = list(range(len(encoded)))
        random.shuffle(order)
        running, count = 0.0, 0
        for i in range(0, len(order), args.batch_size):
            batch = collate([encoded[j] for j in order[i : i + args.batch_size]], tok.pad_token_id, device)
            loss = model(**batch).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
            running += float(loss.item())
            count += 1

        total_elapsed = prior_elapsed + (time.time() - t_start)
        msg = f"Epoch {epoch:03d}/{args.epochs} | loss {running / max(1, count):.4f} | {time.time() - t0:.0f}s"

        if epoch % args.eval_every == 0 or epoch == end_epoch:
            final_recall = memorization_recall(model, tok, eval_rows, device, args.max_new_tokens)
            msg += f" | forget recall {final_recall:.3f}"
            if retain_eval_rows:
                final_retain_recall = memorization_recall(model, tok, retain_eval_rows, device, args.max_new_tokens)
                msg += f" | retain recall {final_retain_recall:.3f}"
            print(msg, flush=True)

            retain_ok = (not retain_eval_rows) or (
                final_retain_recall is not None and final_retain_recall >= max(0.0, args.stop_at_recall - 0.05)
            )
            if final_recall >= args.stop_at_recall and retain_ok:
                reached = True
                save_checkpoint(
                    args.out, model, tok, opt, sched, epoch, total_elapsed,
                    args, forget_rows, retain_rows, final_recall, final_retain_recall, reached,
                )
                print(f"Reached target recall {args.stop_at_recall:.2f}, saved checkpoint & stopping early.")
                break
        else:
            print(msg, flush=True)

        # Save after every epoch so multi-day runs can pause and resume cleanly
        save_checkpoint(
            args.out, model, tok, opt, sched, epoch, total_elapsed,
            args, forget_rows, retain_rows, final_recall, final_retain_recall, reached,
        )
        print(f"Checkpoint saved after epoch {epoch} -> {args.out}", flush=True)

    print(f"Saved model + tokenizer + trainer_state.pt + training_manifest.json to: {args.out}")
    if not reached and end_epoch < args.epochs:
        print(f"Paused after epoch {end_epoch}/{args.epochs}. Re-run with --resume to continue.")
    elif not reached:
        print("NOTE: target recall was not reached. Run scripts/check_memorization.py, and if the model "
              "does not know the forget set, train longer (--epochs) or raise --lr slightly.")


if __name__ == "__main__":
    main()