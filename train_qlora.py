#!/usr/bin/env python3
"""Portable QLoRA/LoRA SFT for Zhinao. Dry-run needs only stdlib.

Safety defaults: trust_remote_code=False, no telemetry/reporting, no hard-coded secrets.
Only completion tokens contribute to loss. Supports instruction/input/output and messages JSONL.
"""
import argparse, collections, hashlib, json, math, os, platform, random, shutil, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SYSTEM = "你是智脑，由 wdd 训练的中文智能助手。回答准确、克制，先核对再行动。"

def load_config(path):
    cfg = json.loads(Path(path).read_text(encoding="utf-8"))
    required = ["base_model", "train_file", "output_dir", "max_seq_len", "epochs",
                "per_device_train_batch_size", "gradient_accumulation_steps", "learning_rate"]
    missing = [k for k in required if k not in cfg]
    if missing:
        raise ValueError(f"missing config keys: {missing}")
    return cfg

def resolve_path(value):
    p = Path(value)
    return p if p.is_absolute() else (ROOT / p).resolve()

def read_rows(path):
    rows = []
    with Path(path).open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows

def prompt_and_completion(row):
    if isinstance(row.get("messages"), list):
        msgs = row["messages"]
        if not msgs or msgs[-1].get("role") != "assistant":
            raise ValueError("messages must end with assistant")
        prompt_msgs, completion = msgs[:-1], str(msgs[-1].get("content", ""))
    else:
        prompt_msgs = [{"role": "system", "content": DEFAULT_SYSTEM},
                       {"role": "user", "content": str(row.get("instruction", "")).strip() +
                        (("\n\n" + str(row.get("input", "")).strip()) if str(row.get("input", "")).strip() else "")}]
        completion = str(row.get("output", ""))
    # Qwen ChatML. Kept explicit so dry-run and training use identical formatting.
    prompt = "".join(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n" for m in prompt_msgs)
    prompt += "<|im_start|>assistant\n"
    completion = completion.strip()
    return prompt, (completion + "<|im_end|>") if completion else ""


def encode_completion_only(p_ids, c_ids, max_seq_len, eos_token_id=None):
    """Keep the completion first; truncate prompt from the left to fit the sequence."""
    if max_seq_len < 1:
        raise ValueError("max_seq_len must be >= 1")
    stats = {
        "empty_completion": 0, "prompt_overflow_rows": 0,
        "prompt_truncated_rows": 0, "prompt_truncated_tokens": 0,
        "completion_truncated_rows": 0, "completion_truncated_tokens": 0,
        "no_completion_loss_rows": 0,
    }
    if not c_ids:
        stats["empty_completion"] = 1
        stats["no_completion_loss_rows"] = 1
        return None, stats
    if len(p_ids) >= max_seq_len:
        stats["prompt_overflow_rows"] = 1
    kept_completion = list(c_ids)
    if len(kept_completion) > max_seq_len:
        original_length = len(kept_completion)
        if eos_token_id is not None and kept_completion[-1] == eos_token_id:
            kept_completion = kept_completion[:max_seq_len - 1] + [eos_token_id]
        else:
            kept_completion = kept_completion[:max_seq_len]
        stats["completion_truncated_rows"] = 1
        stats["completion_truncated_tokens"] = original_length - len(kept_completion)
    prompt_budget = max_seq_len - len(kept_completion)
    kept_prompt = list(p_ids[-prompt_budget:]) if prompt_budget else []
    if len(kept_prompt) < len(p_ids):
        stats["prompt_truncated_rows"] = 1
        stats["prompt_truncated_tokens"] = len(p_ids) - len(kept_prompt)
    ids = kept_prompt + kept_completion
    labels = [-100] * len(kept_prompt) + kept_completion
    if not any(token != -100 for token in labels):
        stats["no_completion_loss_rows"] = 1
        return None, stats
    return {"input_ids": ids, "labels": labels}, stats


def self_test():
    example, stats = encode_completion_only(list(range(10)), [91, 92], 5)
    assert example == {"input_ids": [7, 8, 9, 91, 92],
                       "labels": [-100, -100, -100, 91, 92]}
    assert stats["prompt_truncated_rows"] == 1
    assert stats["completion_truncated_rows"] == 0
    example, stats = encode_completion_only([1, 2], [3, 4, 5, 6, 7, 99], 4, eos_token_id=99)
    assert example["input_ids"] == [3, 4, 5, 99]
    assert example["labels"] == [3, 4, 5, 99]
    assert stats["completion_truncated_rows"] == 1
    example, stats = encode_completion_only([1, 2], [], 4)
    assert example is None and stats["empty_completion"] == 1
    assert stats["no_completion_loss_rows"] == 1
    assert prompt_and_completion({"instruction": "问题", "output": ""})[1] == ""
    assert encode_completion_only([1], [2, 3], 3)[0]["input_ids"] == [1, 2, 3]
    print("SELF_TEST_PASS: completion优先保留、prompt左截断、超长completion显式截断、空completion拦截")



def sha256_file(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()

def shard_rows(rows, shard=0, shard_size=0, seed=42):
    """Deterministic seeded shuffle then contiguous slice, so shards are
    category-balanced and disjoint; same seed+file => same shards (resume-safe).
    shard_size=0 means the whole file (only valid with shard=0)."""
    if shard < 0:
        raise ValueError("--shard must be >= 0")
    if shard_size < 0:
        raise ValueError("--shard-size must be >= 0")
    if shard_size == 0:
        if shard != 0:
            raise ValueError("--shard > 0 requires --shard-size > 0")
        return list(rows), {"shard": 0, "shard_size": 0, "num_shards": 1,
                            "total_rows": len(rows), "shard_rows": len(rows),
                            "slice_start": 0, "slice_end": len(rows), "seed": seed}
    idx = list(range(len(rows)))
    random.Random(seed).shuffle(idx)
    num_shards = math.ceil(len(rows) / shard_size) if rows else 0
    if shard >= num_shards:
        raise ValueError(f"--shard {shard} out of range: {len(rows)} rows / "
                         f"shard-size {shard_size} = {num_shards} shards (0..{num_shards-1})")
    start, end = shard * shard_size, min(len(rows), (shard + 1) * shard_size)
    picked = [rows[i] for i in idx[start:end]]
    return picked, {"shard": shard, "shard_size": shard_size, "num_shards": num_shards,
                    "total_rows": len(rows), "shard_rows": len(picked),
                    "slice_start": start, "slice_end": end, "seed": seed}

def resolve_resume(resume, output_dir):
    """--resume [PATH|auto]: auto picks the highest checkpoint-* in output_dir.
    Explicit path must exist. Returns path string or None (fresh start)."""
    if not resume:
        return None
    output_dir = Path(output_dir)
    if resume in ("auto", "latest"):
        cands = []
        if output_dir.is_dir():
            for d in output_dir.iterdir():
                if d.is_dir() and d.name.startswith("checkpoint-"):
                    suffix = d.name.split("-", 1)[1]
                    if suffix.isdigit():
                        cands.append((int(suffix), d))
        if not cands:
            raise ValueError(f"--resume {resume}: no checkpoint-* found in {output_dir}")
        return str(max(cands)[1])
    path = Path(resume)
    if not path.is_dir():
        raise ValueError(f"--resume path does not exist or is not a directory: {resume}")
    return str(path)

def checkpoint_steps(total_steps, every):
    if not every or every <= 0:
        return []
    return list(range(every, total_steps + 1, every))

def effective_save_steps(cfg, args):
    save_steps = getattr(args, "save_steps", None) or cfg.get("save_steps", 50)
    adapter_steps = getattr(args, "adapter_save_steps", None) or cfg.get("adapter_save_steps") or save_steps
    if save_steps <= 0 or adapter_steps <= 0:
        raise ValueError("--save-steps/--adapter-save-steps must be > 0")
    return int(save_steps), int(adapter_steps)

def dry_run(cfg, args=None):
    train = resolve_path(cfg["train_file"])
    valid = resolve_path(cfg["valid_file"]) if cfg.get("valid_file") else None
    all_rows = read_rows(train)
    seed = getattr(args, "seed", None)
    seed = cfg.get("seed", 42) if seed is None else seed
    rows, shard_info = shard_rows(all_rows, getattr(args, "shard", 0) or 0,
                                  getattr(args, "shard_size", 0) or 0, seed)
    for row in rows:
        p, c = prompt_and_completion(row)
        if not p.strip() or not c.strip():
            raise ValueError("empty prompt/completion")
    eff_batch = cfg["per_device_train_batch_size"] * cfg["gradient_accumulation_steps"]
    steps = math.ceil(len(rows) * cfg["epochs"] / eff_batch)
    save_steps, adapter_steps = effective_save_steps(cfg, args)
    output_dir = resolve_path(cfg["output_dir"])
    resume = resolve_resume(getattr(args, "resume", None), output_dir)
    result = {
        "mode": "dry-run", "base_model": cfg["base_model"], "base_revision": cfg.get("base_revision"),
        "train_file": str(train), "train_rows": len(rows), "train_sha256": sha256_file(train),
        "shard": shard_info,
        "shard_by_category": dict(collections.Counter(r.get("category", "?") for r in rows)),
        "output_dir": str(output_dir),
        "save_steps": save_steps, "adapter_save_steps": adapter_steps,
        "trainer_checkpoint_steps": checkpoint_steps(steps, save_steps),
        "adapter_checkpoint_steps": checkpoint_steps(steps, adapter_steps),
        "resume_from_checkpoint": resume,
        "valid_file": str(valid) if valid else None,
        "valid_rows": len(read_rows(valid)) if valid and valid.exists() else 0,
        "effective_batch": eff_batch, "optimizer_steps_estimate": steps,
        "max_seq_len": cfg["max_seq_len"], "load_in_4bit": cfg.get("load_in_4bit", True),
        "note": "No model downloaded, no GPU touched. Pin base_revision to the official commit before real training."
    }
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return result

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=False)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--self-test", action="store_true", help="Run lightweight tokenizer-independent tests.")
    ap.add_argument("--resume", dest="resume", nargs="?", const="auto", default=None,
                    help="Resume training: bare --resume (or --resume auto) picks the latest "
                         "checkpoint-* in output_dir; --resume PATH uses that checkpoint. "
                         "Omit to start fresh.")
    ap.add_argument("--resume-from-checkpoint", dest="resume", default=None,
                    help="Alias of --resume PATH (Trainer checkpoint-* directory).")
    ap.add_argument("--save-steps", type=int, default=None,
                    help="Save a Trainer checkpoint every N optimizer steps (overrides config).")
    ap.add_argument("--adapter-save-steps", type=int, default=None,
                    help="Save an adapter-only snapshot (adapter-checkpoint-<step>) every N steps; "
                         "defaults to --save-steps/config save_steps.")
    ap.add_argument("--shard", type=int, default=0,
                    help="Train on shard index N of the training file (0-based).")
    ap.add_argument("--shard-size", type=int, default=0,
                    help="Rows per shard; 0 = whole file. Shards are a seeded shuffle then "
                         "contiguous slices, disjoint and category-balanced.")
    ap.add_argument("--seed", type=int, default=None, help="Override config seed (also shard shuffle).")
    ap.add_argument("--max-steps", type=int, default=-1, help="Optional cap for smoke training.")
    args = ap.parse_args()
    if args.self_test:
        self_test()
        return 0
    if not args.config:
        ap.error("--config is required unless --self-test is used")
    cfg = load_config(args.config)
    if args.dry_run:
        dry_run(cfg, args)
        return 0

    # Import heavy deps only for real GPU training.
    import torch
    from torch.utils.data import Dataset
    from transformers import (AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig,
                              Trainer, TrainerCallback, TrainingArguments)
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

    if not torch.cuda.is_available():
        raise SystemExit("CUDA GPU required for real training; use --dry-run locally.")
    os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
    os.environ.setdefault("TRANSFORMERS_NO_ADVISORY_WARNINGS", "1")

    tokenizer = AutoTokenizer.from_pretrained(
        cfg["base_model"], revision=cfg.get("base_revision"), trust_remote_code=False)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    class SFTDataset(Dataset):
        def __init__(self, rows):
            self.examples = []
            self.stats = {
                "input_rows": len(rows), "kept_rows": 0, "empty_prompt": 0,
                "empty_completion": 0, "prompt_overflow_rows": 0,
                "prompt_truncated_rows": 0, "prompt_truncated_tokens": 0,
                "completion_truncated_rows": 0, "completion_truncated_tokens": 0,
                "no_completion_loss_rows": 0
            }
            for row in rows:
                prompt, completion = prompt_and_completion(row)
                p_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
                c_ids = tokenizer(completion, add_special_tokens=False)["input_ids"]
                if not p_ids:
                    self.stats["empty_prompt"] += 1
                example, row_stats = encode_completion_only(
                    p_ids, c_ids, cfg["max_seq_len"], tokenizer.eos_token_id)
                for key, value in row_stats.items():
                    self.stats[key] += value
                if example is not None:
                    self.examples.append(example)
                    self.stats["kept_rows"] += 1
        def __len__(self): return len(self.examples)
        def __getitem__(self, i): return self.examples[i]

    def collate(batch):
        maxlen = max(len(x["input_ids"]) for x in batch)
        pad = tokenizer.pad_token_id
        input_ids, labels, attn = [], [], []
        for x in batch:
            n = len(x["input_ids"])
            input_ids.append(x["input_ids"] + [pad] * (maxlen - n))
            labels.append(x["labels"] + [-100] * (maxlen - n))
            attn.append([1] * n + [0] * (maxlen - n))
        return {"input_ids": torch.tensor(input_ids), "labels": torch.tensor(labels),
                "attention_mask": torch.tensor(attn)}

    # T4 is Turing: use fp16. Ampere+ can use bf16.
    major = torch.cuda.get_device_capability(0)[0]
    use_bf16 = major >= 8
    compute_dtype = torch.bfloat16 if use_bf16 else torch.float16
    quant = None
    if cfg.get("load_in_4bit", True):
        quant = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type=cfg.get("bnb_4bit_quant_type", "nf4"),
            bnb_4bit_use_double_quant=cfg.get("bnb_4bit_use_double_quant", True),
            bnb_4bit_compute_dtype=compute_dtype)
    model = AutoModelForCausalLM.from_pretrained(
        cfg["base_model"], revision=cfg.get("base_revision"), trust_remote_code=False,
        quantization_config=quant, torch_dtype=compute_dtype, device_map={"": 0})
    model.config.use_cache = False
    if quant is not None:
        model = prepare_model_for_kbit_training(
            model, use_gradient_checkpointing=cfg.get("gradient_checkpointing", True))
    lora = LoraConfig(
        r=cfg.get("lora_r", 16), lora_alpha=cfg.get("lora_alpha", 32),
        lora_dropout=cfg.get("lora_dropout", 0.05), bias="none", task_type="CAUSAL_LM",
        target_modules=cfg.get("lora_target_modules"))
    model = get_peft_model(model, lora)
    model.print_trainable_parameters()

    output_dir = resolve_path(cfg["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    seed = cfg.get("seed", 42) if args.seed is None else args.seed
    train_path = resolve_path(cfg["train_file"])
    train_rows, shard_info = shard_rows(read_rows(train_path), args.shard, args.shard_size, seed)
    train_sha = sha256_file(train_path)
    resume = resolve_resume(args.resume, output_dir)
    save_steps, adapter_steps = effective_save_steps(cfg, args)
    # Guard: resuming into a different shard/file would silently mix data order.
    shard_manifest_path = output_dir / "shard-manifest.json"
    shard_manifest = {"shard": shard_info, "train_file": str(train_path),
                      "train_sha256": train_sha, "save_steps": save_steps,
                      "adapter_save_steps": adapter_steps}
    if resume and shard_manifest_path.exists():
        prev = json.loads(shard_manifest_path.read_text(encoding="utf-8"))
        if prev.get("shard") != shard_info or prev.get("train_sha256") != train_sha:
            raise SystemExit("resume shard/file mismatch vs shard-manifest.json in output_dir; "
                             "use the original --shard/--shard-size/--seed or a fresh output_dir.")
    shard_manifest_path.write_text(json.dumps(shard_manifest, ensure_ascii=False, indent=2),
                                   encoding="utf-8")
    print(f"shard {shard_info} resume={resume} save_steps={save_steps} "
          f"adapter_save_steps={adapter_steps}")
    train_ds = SFTDataset(train_rows)
    valid_ds = SFTDataset(read_rows(resolve_path(cfg["valid_file"]))) if cfg.get("valid_file") else None
    tokenization_audit = {"train": train_ds.stats, "valid": valid_ds.stats if valid_ds else None}
    (output_dir / "dataset-tokenization-audit.json").write_text(
        json.dumps(tokenization_audit, ensure_ascii=False, indent=2), encoding="utf-8")
    if cfg.get("fail_on_truncation", True):
        for split, stats in tokenization_audit.items():
            if stats and (stats["prompt_overflow_rows"] or stats["prompt_truncated_rows"] or
                          stats["completion_truncated_rows"] or stats["no_completion_loss_rows"] or
                          stats["empty_prompt"] or stats["empty_completion"]):
                raise SystemExit(
                    f"{split} dataset has truncation/empty rows; see "
                    f"{output_dir / 'dataset-tokenization-audit.json'}. "
                    "Clean or explicitly review the affected rows before training."
                )
    targs = TrainingArguments(
        output_dir=str(output_dir),
        num_train_epochs=cfg["epochs"], max_steps=args.max_steps,
        per_device_train_batch_size=cfg["per_device_train_batch_size"],
        per_device_eval_batch_size=cfg.get("per_device_eval_batch_size", 1),
        gradient_accumulation_steps=cfg["gradient_accumulation_steps"],
        learning_rate=cfg["learning_rate"], lr_scheduler_type=cfg.get("lr_scheduler_type", "cosine"),
        warmup_ratio=cfg.get("warmup_ratio", 0.03), weight_decay=cfg.get("weight_decay", 0.0),
        logging_steps=cfg.get("logging_steps", 5),
        save_strategy="steps", save_steps=save_steps,
        save_only_model=cfg.get("save_only_model", False),
        eval_strategy="steps" if valid_ds else "no", eval_steps=cfg.get("eval_steps", 50),
        save_total_limit=cfg.get("save_total_limit", 4), seed=seed,
        fp16=not use_bf16, bf16=use_bf16, optim=cfg.get("optim", "paged_adamw_8bit"),
        gradient_checkpointing=cfg.get("gradient_checkpointing", True),
        report_to=cfg.get("report_to", []), remove_unused_columns=False,
        save_safetensors=True, dataloader_num_workers=2)
    class AdapterCheckpointCallback(TrainerCallback):
        """Adapter-only snapshot every adapter_steps, alongside the full Trainer
        checkpoint (which carries optimizer/scheduler state for --resume)."""
        def on_step_end(self, targs_, state, control, model=None, **kwargs):
            step = state.global_step
            if step <= 0 or step % adapter_steps != 0:
                return
            snap = output_dir / f"adapter-checkpoint-{step}"
            (model or kwargs.get("model")).save_pretrained(snap, safe_serialization=True)
            tokenizer.save_pretrained(snap)
            (snap / "checkpoint-meta.json").write_text(json.dumps(
                {"step": step, "shard": shard_info, "train_sha256": train_sha,
                 "base_model": cfg["base_model"], "signature": "wdd"},
                ensure_ascii=False, indent=2), encoding="utf-8")
            keep = cfg.get("save_total_limit", 4)
            snaps = sorted((d for d in output_dir.glob("adapter-checkpoint-*") if d.is_dir()),
                           key=lambda d: int(d.name.rsplit("-", 1)[1]))
            for old_snap in snaps[:-keep] if keep and len(snaps) > keep else []:
                shutil.rmtree(old_snap)
            print(f"saved adapter checkpoint {snap}")
    trainer = Trainer(model=model, args=targs, train_dataset=train_ds,
                      eval_dataset=valid_ds, data_collator=collate,
                      callbacks=[AdapterCheckpointCallback()])
    trainer.train(resume_from_checkpoint=resume)
    adapter_dir = output_dir / "adapter-final"
    model.save_pretrained(adapter_dir, safe_serialization=True)
    tokenizer.save_pretrained(adapter_dir)
    manifest = {"base_model": cfg["base_model"], "base_revision": cfg.get("base_revision"),
                "adapter": str(adapter_dir), "python": platform.python_version(),
                "torch": torch.__version__, "gpu": torch.cuda.get_device_name(0),
                "train_sha256": train_sha, "shard": shard_info,
                "resume_from_checkpoint": resume, "save_steps": save_steps,
                "adapter_save_steps": adapter_steps,
                "config": cfg, "dataset_tokenization_audit": tokenization_audit,
                "signature": "wdd"}
    (output_dir / "run-manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved adapter to {adapter_dir}")
    return 0

if __name__ == "__main__":
    sys.exit(main())
