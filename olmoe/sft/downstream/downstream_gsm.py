"""GSM8K main/test, single greedy completion, strict marked numeric exact match.

Prompt tokens exactly match the SFT data builder. The first line starting with
four hash signs in the model's continuation supplies the answer. Its entire
remainder must be a signed or unsigned decimal number, optionally with proper
thousands separators. A missing/malformed answer scores zero. Later examples
introduced by "Question:" are ignored. We compare decimal values exactly.
"""
from __future__ import annotations

from decimal import Decimal
import hashlib
import json
from pathlib import Path
import re

GSM_TEST_SIZE = 1319
# sha256 of original openai/grade-school-math test.jsonl:
# 3730d312f6e3440559ace48831e51066acaca737f6eabec99bccb9e4b3c39d14.
# Hash the ordered [question, answer] pairs for identical HF and JSONL inputs.
GSM_QA_SHA256 = "3fb31cfaeb4e270b7a44e0f3d244d96494e3c0956e699a1670ba24af1522cabd"

_MARK = re.compile(r"^[ \t]*####(?!#)(.*)$")
_NUMBER = re.compile(r"[+-]?(?:(?:[0-9]{1,3}(?:,[0-9]{3})+|[0-9]+)(?:\.[0-9]*)?|\.[0-9]+)")

def extract_gsm_answer(continuation):
    """Return a canonical decimal string, or None if the first marker is invalid."""
    for line in continuation.splitlines():
        if line.lstrip().startswith("Question:"):
            return None
        match = _MARK.fullmatch(line)
        if match is None:
            continue
        number = match.group(1).strip()
        if _NUMBER.fullmatch(number) is None:
            return None
        value = Decimal(number.replace(",", ""))
        if not value:
            return "0"
        # Decimal.normalize() would round a long answer to the active context.
        text = format(value, "f")
        return text.rstrip("0").rstrip(".") if "." in text else text
    return None


def load_gsm(source=None):
    """Load the complete official main/test in its source order, never a train split."""
    if source is None:
        from datasets import load_dataset

        records = load_dataset("openai/gsm8k", "main", split="test")
    else:
        path = Path(source).expanduser()
        with path.open(encoding="utf-8-sig") as stream:
            records = [json.loads(line) for line in stream if line.strip()]

    digest = hashlib.sha256()
    out = []
    for index, record in enumerate(records):
        q, a = record["question"], record["answer"]
        if not isinstance(q, str) or not isinstance(a, str) or not q.strip() or not a.strip():
            raise ValueError(f"GSM8K test row {index} has an invalid question or answer")
        digest.update((json.dumps([q, a], ensure_ascii=False, separators=(",", ":")) + "\n").encode("utf-8"))
        gold = extract_gsm_answer(a)
        if gold is None:
            raise ValueError(f"GSM8K test row {index} has an invalid reference answer")
        out.append({"id": index, "question": q, "answer": a, "gold": gold})
    if len(out) != GSM_TEST_SIZE or digest.hexdigest() != GSM_QA_SHA256:
        raise ValueError(f"Expected ordered official GSM8K main/test ({GSM_TEST_SIZE} rows); "
                         f"got {len(out)}, QA hash {digest.hexdigest()}")
    return out


def evaluate_gsm_batch(model, tokenizer, rows, *, device, max_new_tokens=512):
    """Generate once per item; return auditable JSON-serializable question-level records."""
    import torch
    from transformers import GenerationConfig

    if not rows:
        return []
    if max_new_tokens < 1:
        raise ValueError("max_new_tokens must be positive")
    eos = tokenizer.eos_token_id
    if not isinstance(eos, int):
        raise ValueError("The SFT tokenizer must supply one integer EOS id")
    pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else eos
    prompts = []
    for row in rows:
        q = row["question"].replace("\r\n", "\n").strip()
        prompts.append(tokenizer.encode(f"Question: {q}\nAnswer:\n", add_special_tokens=False))
    width = max(map(len, prompts))
    if any(not seq for seq in prompts):
        raise ValueError("Empty tokenized GSM8K prompt")
    if width + max_new_tokens > model.config.max_position_embeddings:
        raise ValueError("GSM8K prompt and generation budget exceed the model's context; reduce --max-new-tokens")
    # Left padding aligns the final prompt token across rows. The HF OLMoE
    # generation path computes per-row position IDs from this explicit mask.
    ids = torch.full((len(rows), width), pad, dtype=torch.long, device=device)
    mask = torch.zeros_like(ids)
    for i, seq in enumerate(prompts):
        ids[i, -len(seq):] = torch.tensor(seq, dtype=torch.long, device=device)
        mask[i, -len(seq):] = 1
    config = GenerationConfig(
        max_new_tokens=max_new_tokens, do_sample=False, num_beams=1,
        num_return_sequences=1, use_cache=True, eos_token_id=eos,
        pad_token_id=pad, bos_token_id=tokenizer.bos_token_id,
    )
    model.eval()
    with torch.inference_mode():
        # SFT sets model.config.use_cache=False during training. In HF 4.51,
        # model-specific defaults may otherwise replace decoding settings
        # that happen to equal GenerationConfig's library defaults.
        output = model.generate(input_ids=ids, attention_mask=mask,
                                generation_config=config, use_model_defaults=False)
    continuations = output[:, width:].tolist()
    results = []
    for row, token_ids in zip(rows, continuations):
        if eos in token_ids:
            count = token_ids.index(eos) + 1
            reason = "eos"
            token_ids = token_ids[:count - 1]
        else:
            count = len(token_ids)
            reason = "max_new_tokens"
        completion = tokenizer.decode(token_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)
        pred = extract_gsm_answer(completion)
        results.append({
            "id": row["id"], "question": row["question"], "gold": row["gold"],
            "completion": completion, "prediction": pred, "correct": pred == row["gold"],
            "parsed": pred is not None, "generated_tokens": count, "stop_reason": reason,
        })
    return results
