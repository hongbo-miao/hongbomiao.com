import ray


class TestSmoke:
    def test_runs_remote_task(self) -> None:
        with ray.init(num_cpus=1, include_dashboard=False):
            square = ray.remote(lambda number: number**2)

            results = ray.get([square.remote(number) for number in range(3)])

        assert results == [0, 1, 4]
