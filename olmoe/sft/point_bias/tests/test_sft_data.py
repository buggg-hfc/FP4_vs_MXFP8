import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
from sft_data import FixtureTokenizer, SFTData, _stream, prepare_data, prepare_directory, write_corpus


class SFTDataTests(unittest.TestCase):
    def test_matches_wgbias_split_masks_and_integrity(self):
        with tempfile.TemporaryDirectory() as directory:
            pack = Path(directory) / "pack"
            prepared = prepare_directory(pack, tiny_fixture=True)
            # wgbias prepare_data (same explicit tokenizer/seed/input) frozen output.
            self.assertEqual(prepared["valid_sha256"], "35e61952cbebb35c868d468726e27e1d47fd1bef939170e4db5036c0f96196d2")
            self.assertEqual(prepared["train_sha256"], "69ee74245e4124f2807536c60490c4173a905690ed9bdf06ba7893c543ce9fe5")
            self.assertEqual(prepared, prepare_directory(pack, tiny_fixture=True))
            with self.assertRaisesRegex(ValueError, "different"):
                prepare_directory(pack, tiny_fixture=True, split_seed=42)
            data = SFTData(pack)
            self.assertEqual((len(data.train), len(data.valid)), (31, 1))
            self.assertEqual(prepared["validation_answer_tokens"], 8)
            (pack / "train.npz").write_bytes(b"broken")
            with self.assertRaisesRegex(ValueError, "checksum"):
                SFTData(pack)

    def test_drops_overlong_deduplicates_and_never_reads_test_split(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "qa.json"
            # Different answers to the same normalized question must remain together.
            rows = [{"question": f"Unique Q {i}?", "answer": f"#### {i}"} for i in range(20)]
            rows += [rows[0], {"question": "Unique   Q 0?", "answer": "OTHER"},
                     {"question": "too long " * 64, "answer": "long"}, {"question": "", "answer": "empty"}]
            source.write_text(json.dumps({"train": rows, "test": ["invalid"]}))
            tokenizer = FixtureTokenizer()
            train, valid, manifest = prepare_data(tokenizer, {"source": str(source), "max_length": 24})
            self.assertEqual((manifest["counts"]["overlength_dropped"], manifest["counts"]["invalid_dropped"],
                              manifest["counts"]["duplicates_dropped"]), (1, 1, 1))
            qa_prefix = tokenizer.encode("Question: Unique Q 0?\nAnswer:\n")
            count = lambda items: sum(t["input_ids"][:len(qa_prefix)] == qa_prefix for t in items)
            self.assertEqual(sorted((count(train), count(valid))), [0, 2])

    @unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch required for the microbatch tests")
    def test_global_denominators_world_invariance_and_eval_last_partial(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "train.json"
            source.write_text(json.dumps([{"question": f"Q {i}", "answer": "word " * (1+i%5) + f"#### {i}"}
                                          for i in range(71)]))
            config = {"source": str(source), "seed": 1234, "max_length": 32, "validation_fraction": .1}
            split = Path(directory) / "pack"
            split.mkdir()
            tokenizer = FixtureTokenizer()
            write_corpus(split, tokenizer, config, {"tokenizer_sha256": "test"})
            data = SFTData(split)
            for step0 in (0, 1, 7):
                indices = _stream(len(data.train), step0 * 16, 16, 42)
                expected = [data.train.ids[data.train.offsets[i]+data.train.prompts[i]:data.train.offsets[i+1]]
                            .tolist() for i in indices]
                for world in (1, 2, 3, 4):
                    accum = (16 + world-1)//world
                    actual = []
                    for rank in range(world):
                        for micro in range(accum):
                            batch = data.train_batch(step0, micro, 1, accum, world, rank, 42, "cpu", global_batch=16)
                            labels = batch["y"][0]
                            supervised = labels[labels != -100].tolist()
                            if supervised:
                                self.assertEqual(supervised[-1], tokenizer.eos_token_id)
                                answer_start = int((labels != -100).nonzero()[0].item())
                                self.assertEqual(batch["x"][0, answer_start].item(), tokenizer.encode("Answer:")[0])
                                actual.append(supervised)
                            else:
                                self.assertEqual(int(batch["router_mask"].sum()), 0)
                                self.assertEqual(int(batch["attention_mask"].sum()), 1)
                    self.assertEqual(actual, expected)
                    self.assertEqual(sum(map(len,actual)), data.answer_count(step0,16,42))
            self.assertEqual(len(data.valid),7)
            cursor = 0
            for idx in range(data.validation_batches(2,3)):
                for rank in range(3):
                    batch = data.valid_batch(idx, 2, 3, rank, "cpu")
                    self.assertEqual(batch["first_answer"],cursor)
                    cursor += int((batch["y"] != -100).sum())
                    self.assertTrue(np.all(batch["y"].numpy()[~batch["router_mask"].numpy()] == -100))
            self.assertEqual(cursor, data.manifest["validation_answer_tokens"])


if __name__ == "__main__":
    unittest.main()
