"""Fixed train-only splits and answer-token SFT batches.

No test split is read. Tokenization is deliberately a plain Question/Answer
template, identical across model families, with separately encoded prompt and
answer so the supervision boundary is unambiguous.
"""
from __future__ import annotations

import hashlib
import json
import argparse
import os
import shutil
import tempfile
from functools import lru_cache

import numpy as np
from pathlib import Path
import random
from typing import Any


def _digest(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
                                     separators=(",", ":")).encode()).hexdigest()


def _load_records(config: dict) -> tuple[list[dict], str]:
    source = str(config.get("source", "openai/gsm8k"))
    if config.get("split", "train") != "train":
        raise ValueError("Only source split='train' is allowed; validation is held out from train")
    if source == "synthetic":
        # Intentionally artificial data; never present these as task results.
        return [{"question": f"What is {i} plus one?", "answer": f"{i} + 1 = {i + 1}.\n#### {i + 1}"}
                for i in range(32)], "synthetic_engineering_fixture"
    path = Path(source).expanduser()
    if path.is_file():
        if path.suffix.lower() == ".jsonl":
            records = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()
                       if line.strip()]
        elif path.suffix.lower() == ".json":
            records = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(records, dict):
                if "train" not in records:
                    raise ValueError("A JSON object source must contain a 'train' list")
                records = records["train"]
        else:
            raise ValueError("Local source must be a .json/.jsonl file or a datasets save_to_disk directory")
        if not isinstance(records, list) or not all(isinstance(x, dict) for x in records):
            raise ValueError("Source records must be a list of objects")
        return records, str(path.resolve())
    if path.exists() and not path.is_dir():
        raise ValueError(f"Invalid data source: {source}")
    from datasets import load_dataset, load_from_disk
    if path.is_dir():
        # Open only the train child of a saved DatasetDict, including on offline hosts.
        dataset_path = path / "train" if (path / "dataset_dict.json").is_file() else path
        if not dataset_path.is_dir():
            raise ValueError("Local DatasetDict must contain a train split")
        dataset = load_from_disk(str(dataset_path))
    else:
        dataset = load_dataset(source, config.get("config", "main"), split="train", revision=config.get("revision"))
    return [dict(x) for x in dataset], str(path.resolve()) if path.is_dir() else source


def _pair(record: dict) -> tuple[str, str] | None:
    if "question" in record and "answer" in record:
        prompt, response = record["question"], record["answer"]
    elif "prompt" in record and "response" in record:
        prompt, response = record["prompt"], record["response"]
    else:
        return None
    if not isinstance(prompt, str) or not isinstance(response, str):
        return None
    prompt = prompt.replace("\r\n", "\n").strip()
    response = response.replace("\r\n", "\n").strip()
    return (prompt, response) if prompt and response else None


def _encode(tokenizer, text: str) -> list[int]:
    values = tokenizer.encode(text, add_special_tokens=False)
    if not isinstance(values, list):
        values = list(values)
    return [int(x) for x in values]


def prepare_data(tokenizer, config_data: dict) -> tuple[list[dict], list[dict], dict]:
    """Return tokenized train/validation lists and an exact-content manifest.

    Duplicate prompt/answer pairs are removed before a seeded sample limit.
    Whitespace-normalized identical questions are kept in one split, even if
    their answer strings differ. Overlength examples are discarded in full.
    """
    config = dict(config_data)
    seed = int(config.get("seed", 1234))
    max_length = int(config.get("max_length", 512))
    max_samples = int(config.get("max_samples", 0))
    fraction = float(config.get("validation_fraction", .05))
    if max_length < 2 or max_samples < 0 or not (0 < fraction < 1):
        raise ValueError("Need max_length>=2, max_samples>=0 and 0<validation_fraction<1")
    eos = getattr(tokenizer, "eos_token_id", None)
    if eos is None or not isinstance(eos, int):
        raise ValueError("Tokenizer must define one integer eos_token_id")
    records, source = _load_records(config)
    source_sha256 = _digest(records)
    pairs: list[tuple[str, str]] = []
    seen: set[tuple[str, str]] = set()
    invalid = duplicates = 0
    for record in records:
        pair = _pair(record)
        if pair is None:
            invalid += 1
        elif pair in seen:
            duplicates += 1
        else:
            seen.add(pair)
            pairs.append(pair)
    rng = random.Random(seed)
    rng.shuffle(pairs)
    limited = max(0, len(pairs) - max_samples) if max_samples else 0
    if max_samples:
        pairs = pairs[:max_samples]
    accepted: list[tuple[str, dict]] = []
    too_long = 0
    for question, answer in pairs:
        prompt_tokens = _encode(tokenizer, f"Question: {question}\nAnswer:\n")
        answer_tokens = _encode(tokenizer, answer) + [eos]
        tokens = prompt_tokens + answer_tokens
        if len(tokens) > max_length:
            too_long += 1
            continue
        if not prompt_tokens:
            raise ValueError("Tokenizer produced an empty question/answer prefix")
        item = {"input_ids": tokens, "attention_mask": [1] * len(tokens),
                "labels": [-100] * len(prompt_tokens) + answer_tokens}
        group = " ".join(question.split())
        accepted.append((group, item))
    if not accepted:
        raise ValueError("No train examples remain after validation and length filtering")
    groups = sorted({group for group, _ in accepted})
    random.Random(seed + 1).shuffle(groups)
    validation_groups = min(len(groups) - 1, max(1, int(len(groups) * fraction)))
    val_groups = set(groups[:validation_groups])
    train = [item for group, item in accepted if group not in val_groups]
    validation = [item for group, item in accepted if group in val_groups]
    if not validation:
        raise ValueError("No held-out validation examples; use at least two distinct questions and a positive validation fraction")
    if not train:
        raise ValueError("No training samples remain after the holdout")
    manifest = {
        "protocol": "train_only_qa_answer_mask_v1", "source": source,
        "source_sha256": source_sha256, "data_config": config,
        "template": "Question: {question}\\nAnswer:\\n{answer}{eos}",
        "encoding": "prompt and answer independently encoded without special tokens; EOS appended once",
        "sample_limit": "seeded shuffle after exact-pair deduplication, before length filtering",
        "split_rule": "seeded whitespace-normalized question groups; never read test split",
        "counts": {"source": len(records), "invalid_dropped": invalid,
                   "duplicates_dropped": duplicates, "sample_limit_dropped": limited,
                   "overlength_dropped": too_long, "train": len(train), "validation": len(validation)},
        "train_sha256": _digest(train), "validation_sha256": _digest(validation),
        "train_answer_tokens": sum(sum(label != -100 for label in x["labels"][1:]) for x in train),
        "validation_answer_tokens": sum(sum(label != -100 for label in x["labels"][1:]) for x in validation),
        "synthetic": config.get("source") == "synthetic",
    }
    manifest["fingerprint"] = _digest(manifest)
    return train, validation, manifest


FORMAT = "olmoe_sft_packed_v1"
_TOKENIZER_FILES = ("tokenizer.json", "tokenizer.model", "spiece.model", "vocab.json", "vocab.txt",
                    "merges.txt", "added_tokens.json", "special_tokens_map.json", "tokenizer_config.json")


def _file_sha(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def tokenizer_signature(model_dir):
    """Content signature portable between identical local copies of the HF model."""
    root = Path(model_dir).expanduser()
    files = {name: _file_sha(root / name) for name in _TOKENIZER_FILES if (root / name).is_file()}
    if not any(name in files for name in _TOKENIZER_FILES[:5]):
        raise ValueError(f"No tokenizer vocabulary found under {root}")
    return _digest(files)


class FixtureTokenizer:
    """Small deterministic tokenizer for the explicit engineering fixture only."""
    eos_token_id = 50279
    pad_token_id = 1

    def encode(self, text, add_special_tokens=False):
        return [2 + int.from_bytes(hashlib.sha256(word.encode()).digest()[:2], "little") % 30000
                for word in text.split()]


def _source_id(source):
    path = Path(source).expanduser()
    if path.is_file():
        return {"source": str(path.resolve()), "sha256": _file_sha(path)}
    if path.is_dir():
        # Hash the train files only; load_from_disk may also contain a test split.
        train_dir = path / "train" if (path / "dataset_dict.json").is_file() else path
        return {"source": str(path.resolve()), "files": {
            str(f.relative_to(train_dir)): _file_sha(f) for f in sorted(train_dir.rglob("*")) if f.is_file()}}
    return {"source": source}


def _write_split(path, items):
    # The token sequence plus the first answer index reconstruct the wgbias labels exactly.
    sizes = np.fromiter((len(x["input_ids"]) for x in items), dtype=np.int64)
    offsets = np.concatenate(([0], np.cumsum(sizes, dtype=np.int64)))
    ids = np.fromiter((token for x in items for token in x["input_ids"]), dtype="<i4", count=int(offsets[-1]))
    prompt_lengths = np.fromiter((x["labels"].count(-100) for x in items), dtype="<i4")
    np.savez_compressed(path, ids=ids, offsets=offsets.astype("<i8"), prompts=prompt_lengths)


def write_corpus(output, tokenizer, config, spec):
    """Build a new staged corpus from an already selected tokenizer and source."""
    train, valid, original = prepare_data(tokenizer, config)
    pad = getattr(tokenizer, "pad_token_id", None)
    eos = int(tokenizer.eos_token_id)
    manifest = dict(original, format=FORMAT, max_length=config["max_length"], pad_token_id=eos if pad is None else int(pad),
                    eos_token_id=eos, tokenizer_sha256=spec["tokenizer_sha256"],
                    valid_sha256=original["validation_sha256"], prepare_spec=spec)
    manifest.pop("fingerprint")
    files = {}
    for name, items in (("train", train), ("valid", valid)):
        path = Path(output) / f"{name}.npz"
        _write_split(path, items)
        files[path.name] = _file_sha(path)
    manifest["files"] = files
    manifest["fingerprint"] = _digest(manifest)
    (Path(output) / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf8")
    return manifest


def prepare_directory(output, model_dir=None, source="openai/gsm8k", max_length=512, split_seed=1234,
                      tiny_fixture=False, revision=None, validation_fraction=.05):
    import fcntl

    if tiny_fixture:
        if model_dir is not None or source != "openai/gsm8k" or revision is not None:
            raise ValueError("Use --tiny-fixture alone; it has its own tokenizer and synthetic questions")
        source = "synthetic"
        tokenizer_hash = _digest("engineering_whitespace_fixture_50279_v1")
    else:
        if model_dir is None or source == "synthetic":
            raise ValueError("Supply --model-dir for real SFT data; synthetic data requires --tiny-fixture")
        tokenizer_hash = tokenizer_signature(model_dir)
    source_id = _source_id(source)
    config = dict(source=source_id["source"], config="main", split="train", seed=split_seed,
                  max_length=max_length, validation_fraction=validation_fraction, revision=revision)
    spec = dict(config=config, source_identity=source_id, tokenizer_sha256=tokenizer_hash, format=FORMAT)
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with (output.parent / (output.name + ".prepare.lock")).open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if output.exists():
            data = SFTData(output)
            if data.manifest["prepare_spec"] != spec:
                raise ValueError("Existing SFT data use a different tokenizer/source/recipe. Select another output directory.")
            return data.manifest
        if tiny_fixture:
            tokenizer = FixtureTokenizer()
        else:
            from transformers import AutoTokenizer
            tokenizer = AutoTokenizer.from_pretrained(str(Path(model_dir).expanduser()), local_files_only=True,
                                                      trust_remote_code=False, use_fast=True)
        staging = Path(tempfile.mkdtemp(prefix=output.name+".preparing-", dir=output.parent))
        try:
            manifest = write_corpus(staging, tokenizer, config, spec)
            os.rename(staging, output)
        finally:
            if staging.exists():
                shutil.rmtree(staging)
    return manifest


@lru_cache(maxsize=4)
def _order(n, seed, epoch):
    indices = list(range(n))
    random.Random(int(seed) + epoch * 1_000_003).shuffle(indices)
    return indices


def _stream(n, start, count, seed):
    selected = []
    while count > 0:
        epoch, pos = divmod(start, n)
        take = min(count, n - pos)
        selected.extend(_order(n, seed, epoch)[pos:pos + take])
        count -= take
        start += take
    return selected


class _Split:
    def __init__(self, path, examples, targets, max_length):
        with np.load(path, allow_pickle=False) as z:
            self.ids, self.offsets, self.prompts = z["ids"], z["offsets"], z["prompts"]
        sizes = np.diff(self.offsets)
        if (len(self.offsets) != examples + 1 or self.offsets[0] != 0 or self.offsets[-1] != len(self.ids)
                or self.prompts.shape != sizes.shape or np.any(self.prompts < 1) or np.any(self.prompts >= sizes)
                or np.any(sizes > max_length)):
            raise ValueError(f"Invalid SFT example offsets or answer boundaries in {path}")
        self.answers = sizes - self.prompts
        self.answer_prefix = np.concatenate(([0], np.cumsum(self.answers, dtype=np.int64)))
        if self.answer_prefix[-1] != targets:
            raise ValueError(f"Wrong number of supervised answer tokens in {path}")

    def __len__(self):
        return len(self.prompts)


class SFTData:
    def __init__(self, path):
        directory = Path(path)
        self.manifest = manifest = json.loads((directory / "manifest.json").read_text(encoding="utf8"))
        unsigned = {k: v for k, v in manifest.items() if k != "fingerprint"}
        if manifest.get("format") != FORMAT or _digest(unsigned) != manifest.get("fingerprint"):
            raise ValueError(f"Not an intact OLMoE SFT manifest: {directory}")
        for name in ("train.npz", "valid.npz"):
            if _file_sha(directory / name) != manifest["files"][name]:
                raise ValueError(f"SFT dataset checksum mismatch for {name}")
        self.train = _Split(directory / "train.npz", manifest["counts"]["train"], manifest["train_answer_tokens"],
                            manifest["max_length"])
        self.valid = _Split(directory / "valid.npz", manifest["counts"]["validation"], manifest["validation_answer_tokens"],
                            manifest["max_length"])
        self.pad = manifest["pad_token_id"]

    def answer_count(self, step0, global_batch, seed):
        if global_batch < 1 or step0 < 0:
            raise ValueError("Invalid training step or global batch")
        indices = _stream(len(self.train), step0 * global_batch, global_batch, seed)
        return int(self.train.answers[indices].sum())

    def train_batch(self, step0, micro_index, micro_batch, accum, world, rank, seed, device, global_batch=None):
        capacity = accum * micro_batch * world
        batch = capacity if global_batch is None else global_batch
        if (step0 < 0 or micro_batch < 1 or not 0 <= micro_index < accum or not 0 <= rank < world
                or not capacity - micro_batch * world < batch <= capacity):
            raise ValueError("Invalid training step/rank, or accumulation does not fit global batch")
        # Deterministic wgbias partition: contiguous rank-local slices. Pad unused slots
        # for an indivisible batch (e.g. global_batch=16 on 3 GPUs).
        start = (rank * accum + micro_index) * micro_batch
        count = max(0, min(micro_batch, batch - start))
        indices = _stream(len(self.train), step0 * batch + start, count, seed)
        return self._batch(self.train, indices, micro_batch, device)

    def validation_batches(self, micro_batch, world):
        capacity = micro_batch * world
        if micro_batch < 1 or world < 1:
            raise ValueError("Empty validation batch")
        return (len(self.valid) + capacity - 1) // capacity

    def valid_batch(self, batch_index, micro_batch, world, rank, device):
        if not (0 <= rank < world and 0 <= batch_index < self.validation_batches(micro_batch, world)):
            raise ValueError("Invalid validation rank or batch index")
        first = min(len(self.valid), (batch_index * world + rank) * micro_batch)
        indices = list(range(first, min(first + micro_batch, len(self.valid))))
        batch = self._batch(self.valid, indices, micro_batch, device)
        batch["first_answer"] = int(self.valid.answer_prefix[first])
        return batch

    def _batch(self, split, indices, rows, device):
        import torch
        length = max((int(split.offsets[i + 1] - split.offsets[i]) - 1 for i in indices), default=1)
        x = np.full((rows, length), self.pad, dtype="int64")
        y = np.full((rows, length), -100, dtype="int64")
        mask = np.zeros((rows, length), dtype="bool")
        for r, i in enumerate(indices):
            seq = split.ids[split.offsets[i]:split.offsets[i + 1]]
            size = len(seq) - 1
            prompt = int(split.prompts[i])
            x[r, :size] = seq[:-1]
            y[r, prompt - 1:size] = seq[prompt:]
            mask[r, :size] = True
        attention = mask.copy()
        attention[len(indices):, 0] = True  # safe SDPA position for dummy, excluded from CE/router statistics.
        return {name: torch.as_tensor(a, device=device) for name, a in
                (("x", x), ("y", y), ("attention_mask", attention), ("router_mask", mask))}


def main():
    parser = argparse.ArgumentParser(description="Prepare once and freeze GSM8K answer-only SFT data for all five OLMoE arms.")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path)
    parser.add_argument("--source", default="openai/gsm8k", help="HF dataset id, local train .json(l), or datasets directory")
    parser.add_argument("--revision", help="Optional dataset revision when preparing a new corpus")
    parser.add_argument("--max-length", type=int, default=512)
    parser.add_argument("--split-seed", type=int, default=1234)
    parser.add_argument("--validation-fraction", type=float, default=.05)
    parser.add_argument("--tiny-fixture", action="store_true", help="Synthetic offline engineering test in a separate output directory")
    manifest = prepare_directory(**vars(parser.parse_args()))
    print(json.dumps({k: manifest[k] for k in ("counts", "train_sha256", "valid_sha256", "train_answer_tokens",
                                               "validation_answer_tokens", "synthetic")}, indent=2))


if __name__ == "__main__":
    main()
