import json
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest

import torch

from sft_train import (answer_nll, checkpoint_cursor, learning_rate, load_sft_state,
                       recover_logs, save_sft_state)
from train import complete_checkpoints


class SftObjectiveTests(unittest.TestCase):
    def test_answer_only_gradients_and_global_token_denominator(self):
        torch.manual_seed(4)
        values = torch.randn(3, 4, 7, requires_grad=True)
        labels = torch.tensor([[-100, 2, -100, -100], [3, 4, 5, -100], [1, -100, -100, 1]])
        counts = int(labels.ne(-100).sum())
        ref = answer_nll(values, labels)/counts
        expected, = torch.autograd.grad(ref, values)
        grads = []
        for rank in range(3):
            # ZeRO DP averages the three contributions. Our caller disables GAS scaling.
            local, = torch.autograd.grad(answer_nll(values[rank:rank+1], labels[rank:rank+1]) * (3/counts), values)
            grads.append(local)
        torch.testing.assert_close(sum(grads)/3, expected)
        self.assertEqual(expected[labels == -100].count_nonzero().item(), 0)
        filtered = torch.full_like(labels, -100)
        dummy = answer_nll(values, filtered)
        self.assertEqual(dummy.item(), 0)
        self.assertEqual(torch.autograd.grad(dummy, values)[0].count_nonzero().item(), 0)

    def test_wgbias_learning_rates(self):
        self.assertEqual(learning_rate(1, 200, 1e-5, 6), 1e-5/6)
        self.assertEqual(learning_rate(6, 200, 1e-5, 6), 1e-5)
        self.assertEqual(learning_rate(7, 200, 1e-5, 6), 1e-5)
        self.assertAlmostEqual(learning_rate(200, 200, 1e-5, 6), 1e-5/194)


class SftStateTests(unittest.TestCase):
    def test_committed_cursor_contains_answer_counts_and_retains_one_generation(self):
        device = torch.device("cpu")
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            (directory/"checkpoints").mkdir()
            log = directory/"metrics.jsonl"
            model = torch.nn.Linear(2, 1)
            opt = torch.optim.AdamW(model.parameters(), lr=.01)
            args = SimpleNamespace(output=directory, backend="plain", keep_checkpoints=1,
                                   global_batch=3, data_seed=19)
            for step, total in ((1, 7), (2, 16)):
                with log.open("a") as f:
                    print(json.dumps(dict(step=step, tokens=(7, 9)[step-1], total_tokens=total,
                                          next_example=3*step)), file=f)
                client = checkpoint_cursor(step, "runhash", 3, 2, total)
                save_sft_state(args, model, opt, device, 0, 1, client)
            self.assertEqual(len(complete_checkpoints(directory/"checkpoints", "runhash")), 1)
            step, tag = complete_checkpoints(directory/"checkpoints", "runhash")[0]
            self.assertEqual(step, 2)
            pack = directory/"checkpoints"/tag
            marker = json.loads((pack/"committed.json").read_text())
            self.assertEqual((marker["next_example"], marker["supervised_targets"]), (6, 16))
            torch.testing.assert_close(torch.load(pack/"state.pt", weights_only=True)["model"]["weight"], model.weight)
            self.assertEqual(load_sft_state(args, tag, model, opt, device, 0, client), 2)
            with self.assertRaisesRegex(ValueError, "cursor"):
                load_sft_state(args, tag, model, opt, device, 0, {**client, "supervised_targets": 17})
            correct = SimpleNamespace(answer_count=lambda s, g, seed: (7, 9)[s])
            with log.open("a") as f:
                f.write('{"step":3')
            self.assertEqual(recover_logs(directory, 2, correct, args), 16)
            wrong = SimpleNamespace(answer_count=lambda s, g, seed: 1)
            with self.assertRaisesRegex(ValueError, "cursor"):
                recover_logs(directory, 2, wrong, args)
