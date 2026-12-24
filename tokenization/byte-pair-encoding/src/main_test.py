from types import SimpleNamespace

import main
import pytest
from tokenizers.pre_tokenizers import ByteLevel


class TestBytePairEncoding:
    def test_tokenizes_with_learned_merges(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        backend_tokenizer = SimpleNamespace(
            pre_tokenizer=ByteLevel(add_prefix_space=False),
        )
        monkeypatch.setattr(
            main.AutoTokenizer,
            "from_pretrained",
            lambda _name: SimpleNamespace(backend_tokenizer=backend_tokenizer),
        )

        tokenizer, merges, vocab = main.train_bpe_tokenizer(main.create_corpus())
        tokens = main.tokenize_text("This is not a token.", tokenizer, merges)

        assert len(vocab) == 50
        assert tokens == ["This", "Ġis", "Ġ", "n", "o", "t", "Ġa", "Ġtoken", "."]
