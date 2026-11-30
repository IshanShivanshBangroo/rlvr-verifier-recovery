"""Auditable on-policy group-relative updates and complete checkpoint restore.

The objective is the one-update, KL=0 case of group-relative policy optimization.
There is one sample collection per update and no reuse of old-policy rollouts.
Consequently the PPO ratio is one at the update point, clipping is inactive, and
its gradient is the group advantage times the response-token log probability.
The implementation takes the mean across response tokens, then responses. It is
not a claim to reproduce a multi-epoch, KL-regularized GRPO implementation.

Training samples the unwarped policy (temperature=1, top_p=1, top_k=0). Dropout is
disabled during both sampling and gradient computation. All-zero-advantage
batches skip the optimizer and scheduler, explicitly avoiding momentum-only
steps. Test fixtures in tests/ are software checks, never experimental evidence.
"""
from __future__ import annotations

import hashlib
import inspect
import json
import os
from pathlib import Path
import random
import re
import tempfile
import time
from typing import Any, Callable, Sequence

import numpy as np
import torch

CHECKPOINT_VERSION = 1


def _canonical_json(value: Any) -> str:
    def normal(item: Any) -> Any:
        if isinstance(item, dict):
            return {str(key): normal(val) for key, val in item.items()}
        if isinstance(item, (set, frozenset)):
            return sorted((normal(val) for val in item), key=lambda val: json.dumps(val, sort_keys=True))
        if isinstance(item, (list, tuple)):
            return [normal(val) for val in item]
        if item is None or isinstance(item, (str, int, float, bool)):
            return item
        return str(item)
    return json.dumps(normal(value), sort_keys=True, separators=(",", ":"), allow_nan=False)


def _compact_identity(model: Any) -> dict[str, Any]:
    """Describe an unquantized adapter model whose frozen base can be recovered."""
    if not getattr(model, "peft_config", None):
        raise ValueError("Compact checkpoints require a PEFT adapter model")
    if getattr(model, "is_loaded_in_4bit", False) or getattr(model, "is_loaded_in_8bit", False):
        raise ValueError("Compact checkpoints currently require an unquantized base model")
    config = model.config
    name = getattr(config, "_name_or_path", None)
    revision = getattr(config, "_commit_hash", None)
    if not name or not revision or not re.fullmatch(r"[0-9a-fA-F]{40}", str(revision)):
        raise ValueError("Compact checkpoints need immutable base _name_or_path and 40-hex _commit_hash")
    adapter_configs = {key: value.to_dict() for key, value in model.peft_config.items()}
    if any(str(value.get("peft_type")) not in {"LORA", "PeftType.LORA"}
           for value in adapter_configs.values()):
        raise ValueError("Compact checkpoints currently support LoRA adapters only")
    return {"base_model_id": str(name), "base_revision": str(revision).lower(),
            "model_config": _canonical_json(config.to_dict()),
            "adapter_configs": _canonical_json(adapter_configs)}


def frozen_parameters_digest(model: torch.nn.Module) -> str:
    """Hash frozen parameter identities and exact bytes in canonical name order."""
    digest = hashlib.sha256()
    frozen = [(name, value) for name, value in model.named_parameters() if not value.requires_grad]
    if not frozen:
        raise ValueError("Compact checkpoint model has no frozen base parameters")
    for name, value in sorted(frozen):
        if value.is_sparse or value.is_quantized:
            raise ValueError("Compact frozen-parameter hashing requires dense unquantized tensors")
        header = _canonical_json({"name": name, "shape": list(value.shape), "dtype": str(value.dtype)})
        digest.update(header.encode("utf-8") + b"\0")
        raw = value.detach().contiguous().cpu().reshape(-1).view(torch.uint8).numpy()
        digest.update(memoryview(raw))
    return digest.hexdigest()


def _compact_model_state(model: Any) -> dict[str, Any]:
    identity = _compact_identity(model)
    trainables = {name: value.detach().cpu().clone() for name, value in model.named_parameters()
                  if value.requires_grad}
    if not trainables:
        raise ValueError("Compact checkpoint model has no trainable adapter parameters")
    buffers = {name: value.detach().cpu().clone() for name, value in model.named_buffers()}
    return {"identity": identity, "frozen_sha256": frozen_parameters_digest(model),
            "trainable_parameters": trainables, "buffers": buffers}


def _restore_compact_model(model: Any, saved: dict[str, Any]) -> None:
    """Validate the pinned frozen base before copying any checkpoint tensors."""
    if _compact_identity(model) != saved["identity"]:
        raise ValueError("Compact checkpoint base revision, model configuration, or adapter configuration differs")
    trainables = {name: value for name, value in model.named_parameters() if value.requires_grad}
    buffers = dict(model.named_buffers())
    if set(trainables) != set(saved["trainable_parameters"]):
        raise ValueError("Compact checkpoint trainable parameter set differs")
    if set(buffers) != set(saved["buffers"]):
        raise ValueError("Compact checkpoint buffer set differs")
    for current, stored in [(trainables, saved["trainable_parameters"]), (buffers, saved["buffers"])]:
        for name, value in current.items():
            if value.shape != stored[name].shape or value.dtype != stored[name].dtype:
                raise ValueError(f"Compact checkpoint tensor shape or dtype differs: {name}")
    if frozen_parameters_digest(model) != saved["frozen_sha256"]:
        raise ValueError("Compact checkpoint frozen base SHA-256 does not match")
    with torch.no_grad():
        for name, value in trainables.items():
            value.copy_(saved["trainable_parameters"][name].to(value.device))
        for name, value in buffers.items():
            value.copy_(saved["buffers"][name].to(value.device))


def standardized_advantages(rewards: torch.Tensor, epsilon: float = 1e-4) -> torch.Tensor:
    """Standardize each row using the sample SD; constant rows are exactly zero."""
    if rewards.ndim != 2 or rewards.shape[0] < 1 or rewards.shape[1] < 2:
        raise ValueError("Rewards must have shape [groups, samples] with at least two samples")
    if epsilon <= 0:
        raise ValueError("epsilon must be positive")
    rewards = rewards.to(dtype=torch.float32)
    if not torch.isfinite(rewards).all():
        raise ValueError("Rewards must be finite")
    centered = rewards - rewards.mean(dim=1, keepdim=True)
    sd = rewards.std(dim=1, correction=1, keepdim=True)
    return torch.where(sd > 0, centered / (sd + epsilon), torch.zeros_like(centered))


def sequence_policy_loss(
    logprobs: torch.Tensor, mask: torch.Tensor, advantages: torch.Tensor
) -> torch.Tensor:
    """Response-length-normalized score-function loss, then a response mean."""
    if logprobs.ndim != 2 or mask.shape != logprobs.shape:
        raise ValueError("logprobs and mask must share shape [responses, tokens]")
    if advantages.ndim != 1 or advantages.shape[0] != logprobs.shape[0]:
        raise ValueError("One advantage is required per response")
    if not torch.isfinite(advantages).all():
        raise ValueError("Advantages must be finite")
    if not torch.all((mask == 0) | (mask == 1)):
        raise ValueError("Response masks must contain only zero or one")
    lengths = mask.sum(dim=1)
    if torch.any(lengths <= 0):
        raise ValueError("Every response must include at least one sampled token")
    # where avoids an invalid padded log probability contaminating the mean.
    valid = torch.where(mask.bool(), logprobs, torch.zeros_like(logprobs))
    if not torch.isfinite(valid).all():
        raise FloatingPointError("Nonfinite response log probabilities")
    means = valid.sum(dim=1) / lengths
    return -(means * advantages.detach()).mean()


def _model_device(model: torch.nn.Module) -> torch.device:
    return next(model.parameters()).device


def _eos_ids(model: Any, tokenizer: Any) -> list[int]:
    eos = getattr(getattr(model, "generation_config", None), "eos_token_id", None)
    if eos is None:
        eos = getattr(tokenizer, "eos_token_id", None)
    if eos is None:
        return []
    return [int(eos)] if isinstance(eos, int) else [int(x) for x in eos]


def generate_rollouts(
    model: Any,
    tokenizer: Any,
    prompts: Sequence[str],
    *,
    group_size: int = 8,
    max_new_tokens: int = 64,
    generation_batch_size: int = 1,
    do_sample: bool = True,
) -> list[dict[str, Any]]:
    """Generate actual model responses without changing policy parameters.

    input_ids stores prompt tokens only. response_ids includes the first EOS,
    if present, and excludes subsequent padding. The reward evaluator receives
    decoded text separately; EOS still contributes to the policy gradient.
    For greedy evaluation, generation_batch_size batches separate prompts.
    For sampled training, it retains the existing per-prompt response batching.
    """
    if not prompts or group_size < 1 or max_new_tokens < 1 or generation_batch_size < 1:
        raise ValueError("Prompts and positive generation settings are required")
    if not do_sample and group_size != 1:
        raise ValueError("Greedy evaluation uses one response per prompt")
    from transformers import GenerationConfig

    eos_ids = _eos_ids(model, tokenizer)
    pad_id = getattr(tokenizer, "pad_token_id", None)
    if pad_id is None:
        pad_id = eos_ids[0] if eos_ids else 0
    gen_config = GenerationConfig(
        do_sample=do_sample,
        max_new_tokens=max_new_tokens,
        min_new_tokens=0,
        min_length=0,
        temperature=1.0,
        top_p=1.0,
        top_k=0,
        typical_p=1.0,
        num_beams=1,
        repetition_penalty=1.0,
        no_repeat_ngram_size=0,
        eos_token_id=eos_ids or None,
        pad_token_id=int(pad_id),
        bos_token_id=getattr(tokenizer, "bos_token_id", None),
        use_cache=True,
        return_dict_in_generate=False,
        output_scores=False,
        remove_invalid_values=False,
    )
    was_training = model.training
    model.eval()
    rows: list[dict[str, Any]] = []
    try:
        with torch.no_grad():
            if not do_sample:
                device = _model_device(model)
                for start in range(0, len(prompts), generation_batch_size):
                    prompt_batch = prompts[start:start + generation_batch_size]
                    token_batches = [tokenizer(prompt, return_tensors="pt", add_special_tokens=False)
                                     ["input_ids"][0].tolist() for prompt in prompt_batch]
                    if any(not tokens for tokens in token_batches):
                        raise ValueError("An empty tokenized prompt is not valid")
                    width = max(map(len, token_batches))
                    input_ids = torch.full((len(token_batches), width), int(pad_id),
                                           dtype=torch.long, device=device)
                    attention_mask = torch.zeros_like(input_ids)
                    for i, tokens in enumerate(token_batches):
                        input_ids[i, -len(tokens):] = torch.tensor(tokens, dtype=torch.long, device=device)
                        attention_mask[i, -len(tokens):] = 1
                    generated = model.generate(input_ids=input_ids, attention_mask=attention_mask,
                        generation_config=gen_config, num_return_sequences=1)
                    if generated.ndim != 2 or generated.shape[0] != len(token_batches):
                        raise RuntimeError("Greedy generation returned an unexpected batch shape")
                    if generated.shape[1] <= width or not torch.equal(generated[:, :width], input_ids):
                        raise RuntimeError("Greedy generation did not preserve its input-prefix mapping")
                    for offset, sequence in enumerate(generated):
                        response = sequence[width:].tolist()
                        stop = next((i for i, token in enumerate(response) if token in eos_ids), None)
                        if stop is not None:
                            response = response[:stop + 1]
                        truncated = stop is None and len(response) >= max_new_tokens
                        rows.append({
                            "prompt_index": start + offset,
                            "sample_index": 0,
                            "text": tokenizer.decode(response, skip_special_tokens=True),
                            "input_ids": token_batches[offset],
                            "response_ids": response,
                            "response_mask": [1] * len(response),
                            "truncated": truncated,
                            "generated_tokens": len(response),
                            "finish_reason": "eos" if stop is not None else ("length" if truncated else "stop"),
                        })
                return rows
            for prompt_index, prompt in enumerate(prompts):
                encoded = tokenizer(prompt, return_tensors="pt", add_special_tokens=False)
                encoded = {key: val.to(_model_device(model)) for key, val in encoded.items()}
                prompt_ids = encoded["input_ids"][0].tolist()
                if not prompt_ids:
                    raise ValueError("An empty tokenized prompt is not valid")
                for start in range(0, group_size, generation_batch_size):
                    count = min(generation_batch_size, group_size - start)
                    generated = model.generate(
                        **encoded, generation_config=gen_config, num_return_sequences=count
                    )
                    if generated.ndim != 2 or generated.shape[0] != count:
                        raise RuntimeError("Model generation returned an unexpected batch shape")
                    for offset, sequence in enumerate(generated):
                        response = sequence[len(prompt_ids):].tolist()
                        stop = next((i for i, token in enumerate(response) if token in eos_ids), None)
                        if stop is not None:
                            response = response[:stop + 1]
                        if not response:
                            raise RuntimeError("Model generation returned an empty completion")
                        truncated = stop is None and len(response) >= max_new_tokens
                        rows.append({
                            "prompt_index": prompt_index,
                            "sample_index": start + offset,
                            "text": tokenizer.decode(response, skip_special_tokens=True),
                            "input_ids": prompt_ids,
                            "response_ids": response,
                            "response_mask": [1] * len(response),
                            "truncated": truncated,
                            "generated_tokens": len(response),
                            "finish_reason": "eos" if stop is not None else ("length" if truncated else "stop"),
                        })
    finally:
        model.train(was_training)
    return rows


def _response_logprobs(model: Any, rows: Sequence[dict[str, Any]]) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute only sampled-token log probabilities, with correct causal shift."""
    device = _model_device(model)
    lengths = [len(row["input_ids"]) + len(row["response_ids"]) for row in rows]
    max_length = max(lengths)
    max_response = max(len(row["response_ids"]) for row in rows)
    input_ids = torch.zeros((len(rows), max_length), dtype=torch.long, device=device)
    attention = torch.zeros_like(input_ids)
    for i, row in enumerate(rows):
        seq = row["input_ids"] + row["response_ids"]
        input_ids[i, :len(seq)] = torch.tensor(seq, device=device)
        attention[i, :len(seq)] = 1
    # Current Qwen2 and Llama implementations can project only selected hidden
    # positions into the vocabulary. Avoid materializing prompt_length x vocab
    # logits that are never used by the response objective.
    base_model = model.get_base_model() if hasattr(model, "get_base_model") else model
    supports_selected_logits = "logits_to_keep" in inspect.signature(base_model.forward).parameters
    kept_positions = None
    kwargs = {}
    if supports_selected_logits:
        kept_positions = sorted({position for row in rows
            for position in range(len(row["input_ids"]) - 1,
                                  len(row["input_ids"]) + len(row["response_ids"]) - 1)})
        kwargs["logits_to_keep"] = torch.tensor(kept_positions, device=device, dtype=torch.long)
    output = model(input_ids=input_ids, attention_mask=attention, use_cache=False, **kwargs)
    position_map = {position: i for i, position in enumerate(kept_positions or [])}
    all_logps = []
    masks = []
    for i, row in enumerate(rows):
        prompt_length = len(row["input_ids"])
        response_length = len(row["response_ids"])
        if kept_positions is None:
            logits = output.logits[i, prompt_length - 1:prompt_length + response_length - 1]
        else:
            indices = [position_map[position] for position in
                       range(prompt_length - 1, prompt_length + response_length - 1)]
            logits = output.logits[i, indices]
        target = torch.tensor(row["response_ids"], dtype=torch.long, device=device)
        # Chunk the float32 normalizer to limit peak memory on small GPUs.
        chunks = []
        for start in range(0, response_length, 32):
            local = logits[start:start + 32].float()
            if not torch.isfinite(local).all():
                raise FloatingPointError("Nonfinite policy logits")
            chosen = local.gather(-1, target[start:start + 32, None]).squeeze(-1)
            chunks.append(chosen - torch.logsumexp(local, dim=-1))
        values = torch.cat(chunks)
        all_logps.append(torch.nn.functional.pad(values, (0, max_response - response_length)))
        row_mask = row.get("response_mask", [1] * response_length)
        if len(row_mask) != response_length:
            raise ValueError("Response mask length differs from response token count")
        mask = torch.tensor(row_mask, dtype=torch.float32, device=device)
        masks.append(torch.nn.functional.pad(mask, (0, max_response - response_length)))
    return torch.stack(all_logps), torch.stack(masks)


def safe_update(
    loss: torch.Tensor,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    *,
    scheduler: Any = None,
    max_grad_norm: float = 1.0,
) -> float:
    """Backpropagate a finite loss and refuse an update with invalid gradients."""
    optimizer.zero_grad(set_to_none=True)
    if not torch.isfinite(loss).all():
        optimizer.zero_grad(set_to_none=True)
        raise FloatingPointError("Nonfinite policy loss")
    loss.backward()
    return _finish_update(model, optimizer, scheduler, max_grad_norm)


def _finish_update(model: Any, optimizer: Any, scheduler: Any, max_grad_norm: float) -> float:
    parameters = [p for p in model.parameters() if p.requires_grad and p.grad is not None]
    if not parameters:
        optimizer.zero_grad(set_to_none=True)
        raise RuntimeError("No trainable parameter received a gradient")
    if any(not torch.isfinite(p.grad).all() for p in parameters):
        optimizer.zero_grad(set_to_none=True)
        raise FloatingPointError("Nonfinite policy gradient; optimizer was not stepped")
    grad_norm = torch.nn.utils.clip_grad_norm_(parameters, max_grad_norm, error_if_nonfinite=True)
    optimizer.step()
    if scheduler is not None:
        scheduler.step()
    if any(not torch.isfinite(p).all() for p in parameters):
        raise FloatingPointError("Nonfinite model parameter after optimizer update")
    optimizer.zero_grad(set_to_none=True)
    return float(grad_norm)


def update_from_rollouts(
    model: Any,
    rollouts: Sequence[dict[str, Any]],
    rewards: Sequence[float],
    optimizer: torch.optim.Optimizer,
    *,
    scheduler: Any = None,
    microbatch_size: int = 1,
    max_grad_norm: float = 1.0,
    epsilon: float = 1e-4,
) -> dict[str, Any]:
    """Apply one on-policy group-relative update to freshly collected rollouts.

    The caller must not reuse stale rollouts after a policy update. For small
    devices, response microbatches accumulate a gradient divided by the total
    number of responses, preserving the full-batch response-mean objective.
    """
    if not rollouts or len(rollouts) != len(rewards) or microbatch_size < 1 or max_grad_norm <= 0:
        raise ValueError("Matched rollouts/rewards and positive update settings are required")
    by_group: dict[int, list[int]] = {}
    for i, row in enumerate(rollouts):
        if not row["input_ids"] or not row["response_ids"]:
            raise ValueError("Prompt and response token IDs cannot be empty")
        by_group.setdefault(int(row["prompt_index"]), []).append(i)
    reward_tensor = torch.as_tensor(rewards, dtype=torch.float32)
    advantages = torch.zeros_like(reward_tensor)
    for indices in by_group.values():
        sample_indices = [rollouts[i]["sample_index"] for i in indices]
        if len(set(sample_indices)) != len(indices):
            raise ValueError("Duplicate sample index within a prompt group")
        if sorted(sample_indices) != list(range(len(indices))):
            raise ValueError("Sample indices must be consecutive within each prompt group")
        first_prompt = rollouts[indices[0]]["input_ids"]
        if any(rollouts[i]["input_ids"] != first_prompt for i in indices):
            raise ValueError("A prompt group contains different prompt token sequences")
        advantages[indices] = standardized_advantages(reward_tensor[indices][None, :], epsilon)[0]
    metrics = {
        "optimizer_updated": False,
        "loss": 0.0,
        "grad_norm": 0.0,
        "mean_reward": float(reward_tensor.mean()),
        "mean_advantage": float(advantages.mean()),
        "nonzero_advantages": int((advantages != 0).sum()),
        "groups": len(by_group),
        "rollouts": len(rollouts),
        "objective": "group_relative_on_policy_response_mean_kl0_single_update",
    }
    optimizer.zero_grad(set_to_none=True)
    if not metrics["nonzero_advantages"]:
        return metrics
    was_training = model.training
    model.eval()  # Gradients remain enabled; stochastic dropout stays disabled.
    # HF's checkpoint wrappers only run when that wrapper's training flag is
    # true. Set those flags directly, without recursively enabling stochastic
    # attention or dropout children. Nonreentrant checkpoints support frozen
    # embeddings and trainable LoRA weights without an input-gradient hook.
    for module in model.modules():
        if getattr(module, "gradient_checkpointing", False):
            module.training = True
    total_loss = 0.0
    try:
        active = [i for i in range(len(rollouts)) if float(advantages[i]) != 0.0]
        for start in range(0, len(active), microbatch_size):
            indices = active[start:start + microbatch_size]
            rows = [rollouts[i] for i in indices]
            logprobs, mask = _response_logprobs(model, rows)
            local_advantages = advantages[indices].to(logprobs.device)
            loss = sequence_policy_loss(logprobs, mask, local_advantages)
            loss = loss * (len(indices) / len(rollouts))
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite policy loss")
            loss.backward()
            total_loss += float(loss.detach())
        metrics["grad_norm"] = _finish_update(model, optimizer, scheduler, max_grad_norm)
        metrics["optimizer_updated"] = True
        metrics["loss"] = total_loss
        return metrics
    except BaseException:
        optimizer.zero_grad(set_to_none=True)
        raise
    finally:
        model.train(was_training)


def rollout_and_update(
    model: Any,
    tokenizer: Any,
    prompts: Sequence[str],
    reward_fn: Callable[[list[dict[str, Any]]], Sequence[float]],
    optimizer: torch.optim.Optimizer,
    *,
    scheduler: Any = None,
    group_size: int = 8,
    max_new_tokens: int = 64,
    generation_batch_size: int = 1,
    microbatch_size: int = 1,
    max_grad_norm: float = 1.0,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Collect and immediately update, leaving evaluation/reward assignment external."""
    start = time.perf_counter()
    rows = generate_rollouts(model, tokenizer, prompts, group_size=group_size,
                             max_new_tokens=max_new_tokens,
                             generation_batch_size=generation_batch_size)
    generation_seconds = time.perf_counter() - start
    rewards = list(reward_fn(rows))
    start = time.perf_counter()
    metrics = update_from_rollouts(model, rows, rewards, optimizer, scheduler=scheduler,
                                  microbatch_size=microbatch_size, max_grad_norm=max_grad_norm)
    metrics["generation_seconds"] = generation_seconds
    metrics["update_seconds"] = time.perf_counter() - start
    for row, reward in zip(rows, rewards):
        row["assigned_reward"] = float(reward)
    return rows, metrics


def _rng_state() -> dict[str, Any]:
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
    }


def _restore_rng(state: dict[str, Any]) -> None:
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"].cpu())
    if state["cuda"] is not None:
        if not torch.cuda.is_available():
            raise RuntimeError("A CUDA checkpoint cannot exactly restore RNG on a CPU-only host")
        if len(state["cuda"]) != torch.cuda.device_count():
            raise RuntimeError("CUDA device count differs from checkpoint RNG state")
        torch.cuda.set_rng_state_all([item.cpu() for item in state["cuda"]])


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def save_checkpoint(
    path: str | Path,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    *,
    scheduler: Any = None,
    data_cursor: int = 0,
    optimizer_step: int = 0,
    extra: dict[str, Any] | None = None,
    compact: bool = False,
) -> dict[str, Any]:
    """Save at an optimizer boundary; external fault/budget clocks are not restored.

    compact=True stores all LoRA trainable tensors and all buffers, plus full
    optimizer/scheduler/RNG state. The immutable base must be loaded separately;
    its revision, configuration, and frozen parameter digest are checked before
    restoration. Such a checkpoint is not a standalone copy of base weights.
    """
    if any(p.grad is not None and torch.count_nonzero(p.grad) for p in model.parameters()):
        raise ValueError("Save checkpoints only at optimizer boundaries without accumulated gradients")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "checkpoint_version": CHECKPOINT_VERSION,
        "model_format": "compact_lora" if compact else "full",
        "model": _compact_model_state(model) if compact else model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict() if scheduler is not None else None,
        "rng": _rng_state(),
        "data_cursor": int(data_cursor),
        "optimizer_step": int(optimizer_step),
        "extra": extra or {},
    }
    fd, temp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as stream:
            torch.save(payload, stream)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temp_name, path)
    finally:
        if os.path.exists(temp_name):
            os.unlink(temp_name)
    return {"path": str(path), "sha256": sha256_file(path), "size_bytes": path.stat().st_size,
            "model_format": payload["model_format"]}


def load_checkpoint(
    path: str | Path,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    *,
    scheduler: Any = None,
    map_location: Any = None,
    expected_sha256: str | None = None,
) -> dict[str, Any]:
    """Restore only a trusted checkpoint produced by save_checkpoint.

    This format contains Python/NumPy RNG state and uses pickle. Do not load
    untrusted third-party checkpoints with this function. Checkpoint identity
    should be checked against the run manifest's expected SHA-256.
    """
    path = Path(path)
    if expected_sha256 is not None and sha256_file(path) != expected_sha256:
        raise ValueError("Checkpoint SHA-256 does not match the recorded identity")
    # Deserialize on CPU first. Loading the whole checkpoint onto the accelerator
    # would briefly duplicate the model, optimizer moments, and other tensors.
    # load_state_dict copies policy weights into the existing model and PyTorch
    # moves optimizer state to each parameter's device during optimizer loading.
    payload = torch.load(path, map_location=map_location or "cpu", weights_only=False)
    if payload.get("checkpoint_version") != CHECKPOINT_VERSION:
        raise ValueError("Unsupported checkpoint version")
    if (payload["scheduler"] is None) != (scheduler is None):
        raise ValueError("Scheduler presence differs from the saved training state")
    if payload.get("model_format", "full") == "compact_lora":
        _restore_compact_model(model, payload["model"])
    elif payload.get("model_format", "full") == "full":
        model.load_state_dict(payload["model"], strict=True)
    else:
        raise ValueError("Unknown checkpoint policy format")
    optimizer.load_state_dict(payload["optimizer"])
    if scheduler is not None:
        scheduler.load_state_dict(payload["scheduler"])
    _restore_rng(payload["rng"])
    return {"data_cursor": payload["data_cursor"], "optimizer_step": payload["optimizer_step"],
            "extra": payload["extra"]}
