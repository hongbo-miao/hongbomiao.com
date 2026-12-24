import main
import numpy as np
import pytest
from model2vec import StaticModel
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace


class TestMain:
    def test_embeds_sentences(
        self,
        monkeypatch: pytest.MonkeyPatch,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        caplog.set_level("INFO")
        tokenizer = Tokenizer(
            WordLevel({"[UNK]": 0, "the": 1, "of": 2, "is": 3}, unk_token="[UNK]"),  # noqa: S106
        )
        tokenizer.pre_tokenizer = Whitespace()
        model = StaticModel(vectors=np.eye(4), tokenizer=tokenizer)
        monkeypatch.setattr(main.StaticModel, "from_pretrained", lambda _name: model)

        main.main()

        assert "Embeddings shape: (3, 4)" in caplog.text
        assert "Token embeddings count: 3" in caplog.text
