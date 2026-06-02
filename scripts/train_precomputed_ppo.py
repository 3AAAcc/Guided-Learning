#!/usr/bin/env python3
"""Tiny PPO-style update from precomputed rollout responses and rewards.

This script consumes rows produced by scripts/format_verl_dataset.py. It is a
smoke-oriented trainer for the serial pipeline: rollout with checkpoint_k, then
update on those fixed prompt/response/reward rows, then save checkpoint_{k+1}.
"""

from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F


def load_training_rows(path: Path, limit: int | None = None, shuffle_seed: int | None = None) -> list[dict[str, Any]]:
    if path.suffix == ".parquet":
        import pandas as pd

        rows = pd.read_parquet(path).to_dict(orient="records")
    else:
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if shuffle_seed is not None:
        random.Random(shuffle_seed).shuffle(rows)
    if limit is not None:
        rows = rows[:limit]
    return rows


def normalize_advantages(rewards: list[float]) -> torch.Tensor:
    values = torch.tensor(rewards, dtype=torch.float32)
    if values.numel() == 0:
        return values
    std = values.std(unbiased=False)
    if float(std) < 1e-8:
        return torch.zeros_like(values)
    return (values - values.mean()) / (std + 1e-8)


def build_advantages(rewards: list[float], mode: str = "normalized") -> torch.Tensor:
    values = torch.tensor(rewards, dtype=torch.float32)
    if mode == "normalized":
        return normalize_advantages(rewards)
    if mode == "centered":
        return values - values.mean() if values.numel() else values
    if mode == "raw":
        return values
    raise ValueError(f"unsupported advantage mode: {mode}")


def _as_int_list(value: Any) -> list[int]:
    if value is None:
        return []
    if hasattr(value, "tolist"):
        value = value.tolist()
    if isinstance(value, tuple):
        value = list(value)
    if not isinstance(value, list):
        return []
    return [item for item in value if isinstance(item, int) and item >= 0]


def _extra_info(row: dict[str, Any]) -> dict[str, Any]:
    value = row.get("extra_info", {})
    return value if isinstance(value, dict) else {}


def _has_clean_new_evidence(row: dict[str, Any]) -> bool:
    extra = _extra_info(row)
    evidence_indices = sorted(set(_as_int_list(extra.get("evidence_indices"))))
    new_evidence_indices = sorted(set(_as_int_list(extra.get("new_evidence_indices"))))
    repeated_evidence_indices = sorted(set(_as_int_list(extra.get("repeated_evidence_indices"))))
    return bool(new_evidence_indices) and not repeated_evidence_indices and evidence_indices == new_evidence_indices


def filter_training_rows(
    rows: list[dict[str, Any]],
    min_reward_score: float | None = None,
    max_reward_score: float | None = None,
    require_clean_new_evidence: bool = False,
    max_new_evidence_count: int | None = None,
) -> list[dict[str, Any]]:
    filtered: list[dict[str, Any]] = []
    for row in rows:
        reward = float(row.get("reward_score", 0.0))
        if min_reward_score is not None and reward < min_reward_score:
            continue
        if max_reward_score is not None and reward > max_reward_score:
            continue
        if require_clean_new_evidence and not _has_clean_new_evidence(row):
            continue
        if max_new_evidence_count is not None:
            new_evidence_indices = _as_int_list(_extra_info(row).get("new_evidence_indices"))
            if len(set(new_evidence_indices)) > max_new_evidence_count:
                continue
        filtered.append(row)
    return filtered


def compute_ppo_loss(
    new_logprobs: torch.Tensor,
    old_logprobs: torch.Tensor,
    advantages: torch.Tensor,
    ref_logprobs: torch.Tensor,
    clip_range: float,
    kl_coef: float,
) -> tuple[torch.Tensor, dict[str, float]]:
    log_ratio = new_logprobs - old_logprobs
    ratio = torch.exp(log_ratio)
    unclipped = ratio * advantages
    clipped = torch.clamp(ratio, 1.0 - clip_range, 1.0 + clip_range) * advantages
    policy_objective = torch.minimum(unclipped, clipped)

    ref_log_ratio = ref_logprobs - new_logprobs
    approx_kl_values = torch.exp(ref_log_ratio) - ref_log_ratio - 1.0
    approx_kl = approx_kl_values.mean()
    loss = -policy_objective.mean() + kl_coef * approx_kl

    clip_fraction = ((ratio - 1.0).abs() > clip_range).float().mean()
    return loss, {
        "loss": float(loss.detach().cpu()),
        "policy_loss": float((-policy_objective.mean()).detach().cpu()),
        "approx_kl": float(approx_kl.detach().cpu()),
        "clip_fraction": float(clip_fraction.detach().cpu()),
        "mean_ratio": float(ratio.mean().detach().cpu()),
    }


def format_prompt(tokenizer: Any, prompt_messages: Any) -> str:
    if isinstance(prompt_messages, list) and hasattr(tokenizer, "apply_chat_template"):
        try:
            return tokenizer.apply_chat_template(prompt_messages, tokenize=False, add_generation_prompt=True)
        except Exception:
            pass
    if isinstance(prompt_messages, list):
        return "\n".join(str(message.get("content", "")) for message in prompt_messages if isinstance(message, dict))
    return str(prompt_messages)


def encode_row(tokenizer: Any, row: dict[str, Any], max_length: int) -> dict[str, list[int]]:
    prompt_text = format_prompt(tokenizer, row.get("prompt", ""))
    response_text = str(row.get("response", "")).strip()
    prompt_ids = tokenizer(prompt_text, add_special_tokens=False).input_ids
    full_ids = tokenizer(prompt_text + response_text, add_special_tokens=False).input_ids
    if len(full_ids) <= len(prompt_ids):
        response_ids = tokenizer(response_text, add_special_tokens=False).input_ids
        full_ids = prompt_ids + response_ids
    labels = [-100] * len(prompt_ids) + full_ids[len(prompt_ids):]
    if len(full_ids) > max_length:
        overflow = len(full_ids) - max_length
        full_ids = full_ids[overflow:]
        labels = labels[overflow:]
        if all(label == -100 for label in labels):
            labels[-1] = full_ids[-1]
    attention_mask = [1] * len(full_ids)
    return {"input_ids": full_ids, "attention_mask": attention_mask, "labels": labels}


def collate_features(features: list[dict[str, list[int]]], pad_token_id: int, device: torch.device) -> dict[str, torch.Tensor]:
    max_len = max(len(feature["input_ids"]) for feature in features)
    input_ids = []
    attention_mask = []
    labels = []
    for feature in features:
        pad_len = max_len - len(feature["input_ids"])
        input_ids.append(feature["input_ids"] + [pad_token_id] * pad_len)
        attention_mask.append(feature["attention_mask"] + [0] * pad_len)
        labels.append(feature["labels"] + [-100] * pad_len)
    return {
        "input_ids": torch.tensor(input_ids, dtype=torch.long, device=device),
        "attention_mask": torch.tensor(attention_mask, dtype=torch.long, device=device),
        "labels": torch.tensor(labels, dtype=torch.long, device=device),
    }


def sequence_logprobs(model: Any, batch: dict[str, torch.Tensor]) -> torch.Tensor:
    outputs = model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"])
    logits = outputs.logits[:, :-1, :]
    labels = batch["labels"][:, 1:]
    mask = labels.ne(-100)
    safe_labels = labels.masked_fill(~mask, 0)
    token_logprobs = F.log_softmax(logits, dim=-1).gather(-1, safe_labels.unsqueeze(-1)).squeeze(-1)
    token_logprobs = token_logprobs * mask
    lengths = mask.sum(dim=-1).clamp_min(1)
    return token_logprobs.sum(dim=-1) / lengths


def batched_indices(size: int, batch_size: int) -> list[list[int]]:
    return [list(range(start, min(start + batch_size, size))) for start in range(0, size, batch_size)]


def main() -> int:
    parser = argparse.ArgumentParser(description="Train Qwen with a tiny PPO-style update from precomputed rollout rows")
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--model-path", type=Path, default=Path("models/Qwen2.5-7B-Instruct"))
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--limit-rows", type=int)
    parser.add_argument("--shuffle-seed", type=int, help="Deterministically shuffle rows before applying --limit-rows")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--learning-rate", type=float, default=1e-6)
    parser.add_argument("--clip-range", type=float, default=0.2)
    parser.add_argument("--kl-coef", type=float, default=0.02)
    parser.add_argument("--max-length", type=int, default=1536)
    parser.add_argument(
        "--advantage-mode",
        choices=["normalized", "centered", "raw"],
        default="normalized",
        help="How to transform reward_score before the PPO-style objective.",
    )
    parser.add_argument("--min-reward-score", type=float, help="Drop rows with reward_score below this value before training")
    parser.add_argument("--max-reward-score", type=float, help="Drop rows with reward_score above this value before training")
    parser.add_argument(
        "--require-clean-new-evidence",
        action="store_true",
        help="Keep only rows whose evidence_indices are all newly covered evidence, with no repeated evidence.",
    )
    parser.add_argument("--max-new-evidence-count", type=int, help="Drop rows with more than this many new evidence indices")
    parser.add_argument("--torch-dtype", choices=["auto", "float16", "bfloat16", "float32"], default="bfloat16")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--gradient-checkpointing", action="store_true")
    parser.add_argument("--model-type", choices=["auto", "qwen2"], default="auto")
    args = parser.parse_args()

    from transformers import AutoModelForCausalLM, AutoTokenizer

    print(f"loading rows: {args.input}", flush=True)
    rows = load_training_rows(args.input, limit=args.limit_rows, shuffle_seed=args.shuffle_seed)
    rows = [row for row in rows if str(row.get("response", "")).strip()]
    rows = filter_training_rows(
        rows,
        min_reward_score=args.min_reward_score,
        max_reward_score=args.max_reward_score,
        require_clean_new_evidence=args.require_clean_new_evidence,
        max_new_evidence_count=args.max_new_evidence_count,
    )
    print(f"loaded rows: {len(rows)}", flush=True)
    if not rows:
        raise ValueError("no training rows loaded")

    rewards = [float(row.get("reward_score", 0.0)) for row in rows]
    advantages = build_advantages(rewards, mode=args.advantage_mode)
    print(f"reward_mean={sum(rewards) / len(rewards):.4f} reward_min={min(rewards):.4f} reward_max={max(rewards):.4f}", flush=True)
    print(
        f"advantage_mode={args.advantage_mode} advantage_mean={float(advantages.mean()):.4f} "
        f"advantage_min={float(advantages.min()):.4f} advantage_max={float(advantages.max()):.4f}",
        flush=True,
    )

    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available; pass --device cpu for tiny CPU debugging only")
    device = torch.device(args.device)
    dtype_map = {"float16": torch.float16, "bfloat16": torch.bfloat16, "float32": torch.float32}
    torch_dtype = dtype_map.get(args.torch_dtype)

    print(f"loading tokenizer/model: {args.model_path}", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(str(args.model_path), local_files_only=True, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    model_kwargs = {"local_files_only": True, "trust_remote_code": True}
    if torch_dtype is not None:
        model_kwargs["torch_dtype"] = torch_dtype
    if args.model_type == "qwen2":
        from transformers import AutoConfig, Qwen2ForCausalLM

        config = AutoConfig.from_pretrained(str(args.model_path), local_files_only=True, trust_remote_code=True)
        model = Qwen2ForCausalLM(config).to(device)
    else:
        model = AutoModelForCausalLM.from_pretrained(str(args.model_path), **model_kwargs).to(device)
    model.train()
    if args.gradient_checkpointing and hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable()
        if hasattr(model.config, "use_cache"):
            model.config.use_cache = False

    print("encoding rows", flush=True)
    features = [encode_row(tokenizer, row, max_length=args.max_length) for row in rows]
    valid = [i for i, feature in enumerate(features) if any(label != -100 for label in feature["labels"])]
    features = [features[i] for i in valid]
    advantages = advantages[valid].to(device)
    print(f"encoded rows: {len(features)}", flush=True)

    batches = batched_indices(len(features), args.batch_size)
    old_logprobs_chunks = []
    print("caching old/reference logprobs", flush=True)
    model.eval()
    with torch.no_grad():
        for step, indices in enumerate(batches, start=1):
            batch = collate_features([features[i] for i in indices], tokenizer.pad_token_id, device)
            old_logprobs_chunks.append(sequence_logprobs(model, batch).detach().cpu())
            print(f"cached batch {step}/{len(batches)}", flush=True)
    old_logprobs = torch.cat(old_logprobs_chunks).to(device)
    ref_logprobs = old_logprobs.clone()

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
    global_step = 0
    model.train()
    for epoch in range(1, args.epochs + 1):
        print(f"epoch {epoch}/{args.epochs}", flush=True)
        for batch_number, indices in enumerate(batches, start=1):
            global_step += 1
            batch = collate_features([features[i] for i in indices], tokenizer.pad_token_id, device)
            new_logprobs = sequence_logprobs(model, batch)
            loss, stats = compute_ppo_loss(
                new_logprobs=new_logprobs,
                old_logprobs=old_logprobs[indices],
                advantages=advantages[indices],
                ref_logprobs=ref_logprobs[indices],
                clip_range=args.clip_range,
                kl_coef=args.kl_coef,
            )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            print(
                f"step={global_step} epoch={epoch} batch={batch_number}/{len(batches)} "
                f"loss={stats['loss']:.6f} policy_loss={stats['policy_loss']:.6f} "
                f"kl={stats['approx_kl']:.6f} clip={stats['clip_fraction']:.4f} "
                f"ratio={stats['mean_ratio']:.4f} grad_norm={float(grad_norm):.4f}",
                flush=True,
            )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    print(f"saving checkpoint: {args.output_dir}", flush=True)
    model.save_pretrained(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)
    metadata = {
        "input": str(args.input),
        "model_path": str(args.model_path),
        "rows": len(features),
        "shuffle_seed": args.shuffle_seed,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "learning_rate": args.learning_rate,
        "clip_range": args.clip_range,
        "kl_coef": args.kl_coef,
        "advantage_mode": args.advantage_mode,
        "min_reward_score": args.min_reward_score,
        "max_reward_score": args.max_reward_score,
        "require_clean_new_evidence": args.require_clean_new_evidence,
        "max_new_evidence_count": args.max_new_evidence_count,
    }
    (args.output_dir / "precomputed_ppo_metadata.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    print("done", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
