from pathlib import Path

import pytest
import torch

from qicore_training.backends import GitHubActionsBackend
from qicore_training.data import StreamingTextData
from qicore_training.model import DecoderOnlyTransformer, ModelConfig


def test_decoder_forward_is_causal():
    torch.manual_seed(41)
    config = ModelConfig()
    model = DecoderOnlyTransformer(config).eval()
    assert sum(parameter.numel() for parameter in model.parameters()) == (
        config.parameter_count
    )
    tokens = torch.randint(config.vocab_size, (2, 16))
    changed = tokens.clone()
    changed[:, 8:] = (changed[:, 8:] + 1) % config.vocab_size

    with torch.inference_mode():
        logits = model(tokens)
        changed_logits = model(changed)

    assert logits.shape == (2, 16, config.vocab_size)
    assert logits.isfinite().all()
    torch.testing.assert_close(changed_logits[:, :8], logits[:, :8])
    assert not torch.allclose(changed_logits[:, 8:], logits[:, 8:])


@pytest.mark.parametrize(
    "overrides",
    [{"max_seq_len": 2049}, {"n_layers": 24, "dim": 1024, "hidden_dim": 3072}],
)
def test_config_rejects_oversized_reference_runs(overrides):
    with pytest.raises(ValueError):
        ModelConfig(**overrides)


def test_streaming_batches_use_next_byte_targets(tmp_path: Path):
    corpus = tmp_path / "tiny.txt"
    corpus.write_bytes(b"ABCDEFGHIJ")
    batches = StreamingTextData(corpus).batches(batch_size=2, seq_len=4)
    inputs, targets = next(batches)
    assert inputs.dtype == targets.dtype == torch.long
    assert inputs.shape == targets.shape == (2, 4)
    assert inputs[0].tolist() == [65, 66, 67, 68]
    torch.testing.assert_close(targets, inputs + 1)
    wrapped_inputs, wrapped_targets = next(batches)
    assert bytes(wrapped_inputs.flatten().tolist()) == b"IJABCDEF"
    assert bytes(wrapped_targets.flatten().tolist()) == b"JABCDEFG"


def test_checkpoint_restores_optimizer_for_next_step(tmp_path: Path):
    torch.manual_seed(43)
    config = ModelConfig(dim=16, hidden_dim=32, n_layers=1)
    model = DecoderOnlyTransformer(config)
    backend = GitHubActionsBackend(model)
    sequence = torch.randint(config.vocab_size, (2, 9))
    batch = (sequence[:, :-1], sequence[:, 1:])
    backend.train_step(batch)
    path = tmp_path / "checkpoint.pt"
    backend.save_checkpoint(path, step=1)

    restored_model = DecoderOnlyTransformer(config)
    restored_backend = GitHubActionsBackend(restored_model)
    assert restored_backend.load_checkpoint(path) == 1
    torch.testing.assert_close(restored_model.state_dict(), model.state_dict())

    new_sequence = torch.randint(config.vocab_size, (2, 9))
    next_batch = (new_sequence[:, :-1], new_sequence[:, 1:])
    expected_loss = backend.train_step(next_batch)
    actual_loss = restored_backend.train_step(next_batch)
    assert actual_loss == pytest.approx(expected_loss)
    torch.testing.assert_close(restored_model.state_dict(), model.state_dict())


def test_100m_preset_trainable_tensor_count():
    config = ModelConfig.exact_100m(max_seq_len=512)
    with torch.device("meta"):
        model = DecoderOnlyTransformer(config)
    assert (
        sum(p.numel() for p in model.parameters() if p.requires_grad)
        == (config.parameter_count)
        == 100_000_000
    )


def test_resume_advances_data_and_step_numbers(tmp_path):
    from qicore_training.trainer import Trainer

    class Reader:
        def train_step(self, batch):
            return float(batch[0][0, 0])

    path = tmp_path / "sequence.txt"
    path.write_bytes(b"abcdefghij")
    trainer = Trainer(Reader(), StreamingTextData(path))
    uninterrupted = list(trainer.train(4, 1, 2))
    assert list(trainer.train(2, 1, 2, start_step=2)) == uninterrupted[2:]
