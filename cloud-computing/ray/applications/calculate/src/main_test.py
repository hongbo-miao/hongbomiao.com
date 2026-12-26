from main import sum_list


class TestSumList:
    def test_sums_numbers(self) -> None:
        assert sum_list._function([1, 4, 9]) == 14  # noqa: SLF001
