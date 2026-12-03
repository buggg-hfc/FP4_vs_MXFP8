"""Opt-in ARC scoring with a shared batch of candidate sequences across questions."""
from itertools import islice
import math

from downstream_arc import _score_choices


def _options(tokenizer, rows):
    for row in rows:
        prefix = tokenizer.encode(f"Question: {row['question']}\nAnswer:\n", add_special_tokens=False)
        for index, text in enumerate(row["choices"]["text"]):
            answer = tokenizer.encode(text, add_special_tokens=False)
            if not prefix or not answer:
                raise ValueError(f"Empty encoded question or answer in {row['id']}")
            yield row, index, prefix, answer


def _mixed_scores(model, options, pad, device):
    import torch

    prefix = options[0][2]
    if all(item[2] is prefix for item in options):
        return _score_choices(model, prefix, [item[3] for item in options], pad, device)

    sequences = [p + a for _, _, p, a in options]
    widths = [len(seq) for seq in sequences]
    width = max(widths)
    if width > model.config.max_position_embeddings:
        raise ValueError(f"ARC sequence length {width} exceeds the model context")
    ids = torch.tensor([seq + [pad] * (width - len(seq)) for seq in sequences], device=device)
    mask = torch.arange(width, device=device)[None, :] < torch.tensor(widths, device=device)[:, None]
    # Token t in each continuation is predicted by the hidden state at t-1.
    batch_rows, target_cols = [], []
    for i, (_, _, prefix, answer) in enumerate(options):
        batch_rows.extend([i] * len(answer))
        target_cols.extend(range(len(prefix), len(prefix) + len(answer)))
    br = torch.tensor(batch_rows, device=device)
    tc = torch.tensor(target_cols, device=device)
    with torch.inference_mode():
        hidden = model.model(input_ids=ids, attention_mask=mask.long(), use_cache=False,
                             return_dict=True, output_router_logits=False).last_hidden_state
        head = model.get_output_embeddings()
        values = []
        for b, t in zip(br.split(64), tc.split(64)):
            logits = head(hidden[b, t - 1]).float()
            chosen = logits.gather(1, ids[b, t].unsqueeze(1)).squeeze(1)
            values.append(chosen - logits.logsumexp(dim=1))
        parts = torch.cat(values).double().cpu().split([len(a) for _, _, _, a in options])
    return [part.sum().item() for part in parts]


def score_questions(model, tok, rows, *, device, choice_batch_size):
    """Stream results in question order, batching at most choice_batch_size options per forward."""
    if type(choice_batch_size) is not int or choice_batch_size < 1:
        raise ValueError("choice_batch_size must be a positive integer")
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    if pad is None:
        raise ValueError("ARC evaluation needs a tokenizer pad or EOS id")
    stream = _options(tok, rows)
    lengths, scores = [], []
    while options := list(islice(stream, choice_batch_size)):
        batch_scores = _mixed_scores(model, options, pad, device)
        for (row, index, _, answer), score in zip(options, batch_scores):
            if not math.isfinite(score):
                raise FloatingPointError(f"Non-finite ARC log likelihood in {row['id']}")
            lengths.append(len(answer))
            scores.append(score)
            labels = row["choices"]["label"]
            if index + 1 != len(labels):
                continue
            pred = labels[max(range(len(scores)), key=scores.__getitem__)]
            norm = [s / n for s, n in zip(scores, lengths)]
            pred_norm = labels[max(range(len(norm)), key=norm.__getitem__)]
            gold = row["answerKey"]
            yield {"id": row["id"], "gold": gold, "prediction": pred, "prediction_norm": pred_norm,
                   "correct": pred == gold, "correct_norm": pred_norm == gold,
                   "candidate_labels": labels, "candidate_lengths": lengths, "candidate_scores": scores}
            lengths, scores = [], []
