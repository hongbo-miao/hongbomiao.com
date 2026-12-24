from unittest.mock import MagicMock

import main
import pytest
import torch


class TestVectorAdd:
    def test_splits_vector_into_blocks(self, monkeypatch: pytest.MonkeyPatch) -> None:
        kernel = MagicMock()
        monkeypatch.setattr(main, "vector_add_kernel", kernel)

        output = main.vector_add(torch.ones(1000), torch.ones(1000))

        assert output.shape == (1000,)
        kernel.__getitem__.assert_called_once_with((8,))
