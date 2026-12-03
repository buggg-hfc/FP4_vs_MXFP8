"""ARC-Challenge test: zero-shot continuation likelihood of each answer text.

The prompt and choice are encoded independently as in the SFT recipe. "correct_norm"
uses mean log probability per tokenizer token, not a standardized harness score.
"""
import hashlib
import json
import math
from pathlib import Path

DATASET = "allenai/ai2_arc"
CONFIG = "ARC-Challenge"
REVISION = "210d026faf9955653af8916fad021475a3f00453"
OFFICIAL_COUNT = 1172
# Order-independent hash of the complete official test rows in the normalized schema below.
OFFICIAL_CONTENT_SHA256 = "5ecb9b530f6c93798fdb29c66306d3c9fdab165717e217fe2953454b8276a566"
PROTOCOL = "arc-challenge-zero-shot-sft-template-answer-text-v1"


def _text(value):
    if not isinstance(value, str) or not value.strip():
        raise ValueError("ARC expects nonempty question, option, id and label strings")
    return value.strip()


def _normalize(row):
    question = row["question"]
    if isinstance(question, dict):  # Original AI2 JSON Lines
        choices = question["choices"]
        question = question["stem"]
    else:  # HF parquet / datasets representation
        choices = row["choices"]
    if isinstance(choices, list):
        choices = {field: [c[field] for c in choices] for field in ("text", "label")}
    labels = [_text(v) for v in choices["label"]]
    texts = [_text(v) for v in choices["text"]]
    gold = _text(row["answerKey"])
    if len(labels) != len(texts) or len(texts) < 2 or len(set(labels)) != len(labels) or gold not in labels:
        raise ValueError(f"Invalid questions/labels in ARC example {row.get('id')}")
    return {"id": _text(row["id"]), "question": _text(question),
            "choices": {"label": labels, "text": texts}, "answerKey": gold}


def _digest(rows):
    hasher = hashlib.sha256()
    for r in rows:
        hasher.update((json.dumps(r, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n").encode())
    return hasher.hexdigest()


def load_arc(jsonl=None):
    """Read the pinned HF test or a local faithful JSONL export; return rows and metadata."""
    if jsonl is None:
        from datasets import load_dataset
        data = load_dataset(DATASET, CONFIG, split="test", revision=REVISION)
        rows = [_normalize(row) for row in data]
        source = DATASET
    else:
        path = Path(jsonl)
        with path.open(encoding="utf-8-sig") as stream:
            rows = [_normalize(json.loads(line)) for line in stream if line.strip()]
        source = str(path.resolve())
    content = _digest(sorted(rows, key=lambda r: r["id"]))
    if len(rows) != OFFICIAL_COUNT or content != OFFICIAL_CONTENT_SHA256:
        raise ValueError("Input is not the complete pinned ARC-Challenge test split (1172 questions). "
                         "Check the config, split and file. Use --limit on the full input for a short run.")
    return rows, {"source": source, "dataset": DATASET, "config": CONFIG, "split": "test",
                  "revision": REVISION, "protocol": PROTOCOL, "count": len(rows),
                  "sha256": _digest(rows), "content_sha256": content}


def _score_choices(model, prefix, choices, pad, device):
    """One model forward; score only predictor positions for actual continuation tokens."""
    import torch
    lengths = [len(prefix) + len(c) for c in choices]
    width = max(lengths)
    if width > model.config.max_position_embeddings:
        raise ValueError(f"An ARC sequence uses {width} tokens; supported context is {model.config.max_position_embeddings}")
    ids = torch.tensor([prefix + c + [pad] * (width - n) for c, n in zip(choices, lengths)],
                       device=device, dtype=torch.long)
    mask = torch.arange(width, device=device)[None, :] < torch.tensor(lengths, device=device)[:, None]
    # Right padding keeps the same absolute positions for all non-padding tokens.
    with torch.inference_mode():
        states = model.model(input_ids=ids, attention_mask=mask.long(), use_cache=False,
                             return_dict=True, output_router_logits=False).last_hidden_state
        batch_rows, target_cols = [], []
        for i, c in enumerate(choices):
            batch_rows.extend([i] * len(c))
            target_cols.extend(range(len(prefix), len(prefix) + len(c)))
        b = torch.tensor(batch_rows, dtype=torch.long, device=device)
        t = torch.tensor(target_cols, dtype=torch.long, device=device)
        # The HF OLMoE causal LM applies lm_head directly to final hidden states.
        # Only choice-token positions require vocabulary logits; cap the temporary buffer.
        head = model.get_output_embeddings()
        values = []
        for br, tc in zip(b.split(64), t.split(64)):
            logits = head(states[br, tc - 1]).float()
            gold = ids[br, tc].unsqueeze(1)
            logp = logits.gather(1, gold).squeeze(1) - logits.logsumexp(dim=1)
            values.append(logp)
        token_scores = torch.cat(values).double().cpu().split([len(c) for c in choices])
    return [s.sum().item() for s in token_scores]


def score_arc(model, tokenizer, rows, *, device, batch_size=1):
    """Yield one record per question; batch_size caps simultaneous options per forward."""
    if not isinstance(batch_size, int) or batch_size < 1:
        raise ValueError("ARC batch_size must be a positive integer")
    pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    if pad is None:
        raise ValueError("ARC evaluation needs a tokenizer pad or EOS id")
    for row in rows:
        labels = row["choices"]["label"]
        prefix = tokenizer.encode("Question: " + row["question"] + "\nAnswer:\n", add_special_tokens=False)
        encoded = [tokenizer.encode(text, add_special_tokens=False) for text in row["choices"]["text"]]
        if not prefix or any(not c for c in encoded):
            raise ValueError(f"Empty encoded question or answer in {row['id']}")
        scores = []
        for i in range(0, len(encoded), batch_size):
            scores.extend(_score_choices(model, prefix, encoded[i:i + batch_size], pad, device))
        if not all(math.isfinite(score) for score in scores):
            raise FloatingPointError(f"Non-finite ARC log likelihood in {row['id']}")
        lengths = [len(choice) for choice in encoded]
        norm = [score / n for score, n in zip(scores, lengths)]
        # max on the original option order breaks exact ties identically across formats.
        pred = labels[max(range(len(scores)), key=scores.__getitem__)]
        pred_norm = labels[max(range(len(norm)), key=norm.__getitem__)]
        yield {"id": row["id"], "gold": row["answerKey"], "prediction": pred, "prediction_norm": pred_norm,
               "correct": pred == row["answerKey"], "correct_norm": pred_norm == row["answerKey"],
               "candidate_labels": labels, "candidate_scores": scores, "candidate_lengths": lengths}
