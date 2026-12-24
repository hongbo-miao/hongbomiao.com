import main
import torch


class TestTransformer:
    def test_greedy_decode_generates_tokens(self) -> None:
        model = main.create_model(
            source_vocabulary_size=11,
            target_vocabulary_size=11,
            embed_dim=16,
            num_layers=1,
            num_heads=2,
        )
        source = torch.tensor([[1, 2, 3, 4]])

        tokens = main.greedy_decode(
            model,
            source,
            torch.ones(1, 1, 4),
            max_len=5,
            start_symbol=1,
        )

        assert tokens.shape == (1, 5)
        assert tokens[0, 0] == 1

    def test_causal_mask_hides_future_tokens(self) -> None:
        assert main.create_causal_mask(2).tolist() == [[[True, False], [True, True]]]
