"""Collect next-token distributions on labeled GSM8K answer positions only."""
import numpy as np

from diagnostic_kl import ValidationKL


class AnswerValidationKL(ValidationKL):
    def observe(self, logits, labels, first_answer):
        """first_answer is a rank batch's offset in the ordered stream of supervised targets."""
        import torch

        if logits.ndim != 3 or logits.shape[:2] != labels.shape or logits.device != labels.device:
            raise ValueError("SFT KL requires aligned logits [B,T,V] and shifted labels [B,T]")
        # Enumerate token locations only. Indexing logits[labels != -100] would copy the
        # full vocabulary for every answer token, even when this rank owns no sampled rows.
        coordinates = torch.nonzero(labels.ne(-100), as_tuple=False)
        first = int(first_answer)
        end = first + len(coordinates)
        if first < 0 or end > self.total_tokens:
            raise ValueError("SFT KL answer positions are outside the validation split")

        vocab = logits.shape[-1]
        if self.log_probs is None:
            # An all-padding tail rank still contributes an initialized buffer to all_reduce.
            self.log_probs = torch.zeros(len(self.indices), vocab, dtype=torch.float32, device=logits.device)
        elif self.log_probs.shape[1] != vocab:
            raise ValueError("Vocabulary changed during SFT validation")
        start_row, stop_row = np.searchsorted(self.indices, (first, end))
        if start_row < stop_row:
            local = torch.as_tensor(self.indices[start_row:stop_row] - first, device=logits.device)
            row, col = coordinates.index_select(0, local).unbind(1)
            with torch.no_grad():
                self.log_probs[start_row:stop_row].copy_(logits[row, col].float().log_softmax(-1))
            self.seen[start_row:stop_row] += 1
