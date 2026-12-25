from collections.abc import Callable

from datasets import load_dataset


def load_prompts(workload: str, count: int) -> list[str]:
    path, name, split, get_prompt = WORKLOADS[workload]
    dataset = load_dataset(path, name, split=f"{split}[:{count}]")
    return [get_prompt(row) for row in dataset]


WORKLOADS: dict[str, tuple[str, str, str, Callable[[dict], str]]] = {
    "Chat (MT-Bench)": (
        "HuggingFaceH4/mt_bench_prompts",
        "default",
        "train",
        lambda row: row["prompt"][0],
    ),
    "Math (GSM8K)": (
        "openai/gsm8k",
        "main",
        "test",
        lambda row: row["question"],
    ),
    "Code (HumanEval)": (
        "openai/openai_humaneval",
        "openai_humaneval",
        "test",
        lambda row: f"Complete this Python function:\n\n{row['prompt']}",
    ),
}
