"""Check two-rank Gloo updates against a single-process global-batch oracle."""

import math
from copy import deepcopy

import torch
import torch.distributed as dist
from torch.nn import functional as F

from qicore_training.backends import GitHubActionsBackend
from qicore_training.data import StreamingTextData
from qicore_training.model import DecoderOnlyTransformer, ModelConfig
from qicore_training.trainer.cli import RankData, runtime


def main():
    torch.set_num_threads(1)
    torch.manual_seed(42)
    with runtime("cpu") as group:
        if group is None or dist.get_world_size(group) != 2:
            raise ValueError("Launch this check with torchrun --nproc-per-node=2")
        rank = dist.get_rank(group)
        model = DecoderOnlyTransformer(ModelConfig())
        backend = GitHubActionsBackend(model, process_group=group)
        oracle = deepcopy(model)
        optimizer = torch.optim.AdamW(oracle.parameters(), lr=3e-4, foreach=False)
        corpus = StreamingTextData()
        batches = corpus.batches(batch_size=2, seq_len=128)
        local_batches = RankData(corpus, rank, 2).batches(batch_size=2, seq_len=128)
        max_weight_error = 0.0
        max_grad_error = 0.0
        for step in range(2):
            inputs, labels = next(batches)
            local_inputs, local_labels = next(local_batches)
            assert not torch.equal(inputs[0], inputs[1])
            torch.testing.assert_close(local_inputs, inputs[rank : rank + 1])
            torch.testing.assert_close(local_labels, labels[rank : rank + 1])
            # First compare unequal answer lengths, then an entirely masked rank.
            masked = 65 if step == 0 else 128
            labels = labels.clone()
            local_labels = local_labels.clone()
            labels[0, :masked] = -100
            if rank == 0:
                local_labels[0, :masked] = -100

            loss = backend.train_step((local_inputs, local_labels))
            optimizer.zero_grad(set_to_none=True)
            expected = F.cross_entropy(oracle(inputs).flatten(0, 1), labels.flatten())
            expected.backward()
            torch.nn.utils.clip_grad_norm_(oracle.parameters(), 1.0)
            optimizer.step()
            assert math.isclose(loss, expected.item(), rel_tol=1e-6)

            # Compare every clipped gradient and updated weight. Each replica
            # must also match rank zero exactly after each optimizer step.
            for actual, reference in zip(
                model.parameters(), oracle.parameters(), strict=True
            ):
                torch.testing.assert_close(
                    actual.grad, reference.grad, rtol=1e-4, atol=1e-6
                )
                torch.testing.assert_close(actual, reference, rtol=1e-4, atol=1e-6)
                max_weight_error = max(
                    max_weight_error,
                    (actual.detach() - reference.detach()).abs().max().item(),
                )
                max_grad_error = max(
                    max_grad_error, (actual.grad - reference.grad).abs().max().item()
                )
                rank_zero = actual.detach().clone()
                dist.broadcast(rank_zero, src=0, group=group)
                torch.testing.assert_close(actual, rank_zero, rtol=0, atol=0)
        if rank == 0:
            print(
                f"Two CPU/Gloo ranks match exactly after 2 updates. "
                f"Max absolute error against global-batch reference: "
                f"weights={max_weight_error:.3g}, gradients={max_grad_error:.3g}."
            )


if __name__ == "__main__":
    main()
