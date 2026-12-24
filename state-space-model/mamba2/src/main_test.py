import main
import torch
from models.selective_copy_model import SelectiveCopyModel


class TestSelectiveCopyModel:
    def test_output_depends_only_on_past_tokens(self) -> None:
        model = SelectiveCopyModel(
            vocabulary_size=main.VOCAB_SIZE,
            embedding_dimension=8,
            state_dimension=4,
            head_count=2,
            layer_count=1,
        ).eval()
        tokens = torch.tensor([[2, 3, 4, 5]])
        changed_tokens = torch.tensor([[2, 3, 4, 6]])

        logits = model(tokens)
        changed_logits = model(changed_tokens)

        assert logits.shape == (1, 4, main.VOCAB_SIZE)
        torch.testing.assert_close(logits[:, :3], changed_logits[:, :3])
        assert not torch.allclose(logits[:, 3], changed_logits[:, 3])


class TestGenerateSelectiveCopyBatch:
    def test_target_repeats_token_after_copy_marker(self) -> None:
        inputs, targets = main.generate_selective_copy_batch(
            batch_size=4,
            sequence_length=16,
            device=torch.device("cpu"),
            pad_token=main.PAD_TOKEN,
            copy_token=main.COPY_TOKEN,
            vocab_start=main.VOCAB_START,
            vocab_size=main.VOCAB_SIZE,
        )

        is_after_copy = inputs[:, :-1] == main.COPY_TOKEN
        assert torch.equal(
            targets[:, 1:][is_after_copy],
            inputs[:, 1:][is_after_copy],
        )
