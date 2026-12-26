import multiprocessing
import os
from collections.abc import Callable, Iterator
from concurrent.futures import ProcessPoolExecutor, as_completed

MAX_PROCESS_COUNT = 4


def run_in_processes[Result](
    function: Callable[..., Result],
    argument_lists: list[tuple],
) -> Iterator[tuple[int, Result]]:
    """
    Run a function once per argument list, and yield each index and result when it is ready.

    The simulator allows only one world per process, so parallel worlds need parallel processes.
    """
    with ProcessPoolExecutor(
        max_workers=min(MAX_PROCESS_COUNT, os.cpu_count() or 1),
        mp_context=multiprocessing.get_context("spawn"),
        max_tasks_per_child=1,
    ) as executor:
        futures = {
            executor.submit(function, *arguments): index
            for index, arguments in enumerate(argument_lists)
        }
        for future in as_completed(futures):
            yield futures[future], future.result()
