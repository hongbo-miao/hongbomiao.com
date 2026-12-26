import json
import logging
import random
from pathlib import Path

import torch
from datasets import Dataset
from peft import LoraConfig
from shop.shop_environment import ShopEnvironment
from shop.types.question import Question
from shop.utils.build_database import build_database
from shop.utils.build_questions import build_questions
from training.utils.build_prompt import build_prompt
from training.utils.score_right_answer import score_right_answer
from trl import GRPOConfig, GRPOTrainer

logger = logging.getLogger(__name__)

MODEL_NAME = "Qwen/Qwen3-0.6B"
OUTPUT_DIRECTORY = Path("output")
TEST_QUESTION_COUNT = 40


def build_dataset(questions: list[Question]) -> Dataset:
    return Dataset.from_list(
        [{"prompt": build_prompt(q.text), "answer": q.answer} for q in questions],
    )


def main() -> None:
    questions = build_questions(build_database())
    random.Random(0).shuffle(questions)  # noqa: S311
    test_dataset = build_dataset(questions[:TEST_QUESTION_COUNT])
    train_dataset = build_dataset(questions[TEST_QUESTION_COUNT:])

    config = GRPOConfig(
        output_dir=str(OUTPUT_DIRECTORY),
        model_init_kwargs={"dtype": torch.bfloat16},
        bf16=True,
        use_cpu=not torch.accelerator.is_available(),
        max_steps=30,
        # Each step plays 8 questions, 8 attempts each
        num_generations=8,
        per_device_train_batch_size=8,
        gradient_accumulation_steps=8,
        learning_rate=1e-4,
        lr_scheduler_type="constant",
        # Tool results count toward this length, but the loss skips them
        max_completion_length=256,
        max_tool_calling_iterations=4,
        chat_template_kwargs={"enable_thinking": False},
        scale_rewards="none",
        num_generations_eval=2,
        per_device_eval_batch_size=16,
        logging_steps=1,
        save_strategy="no",
        report_to="none",
    )
    trainer = GRPOTrainer(
        model=MODEL_NAME,
        args=config,
        train_dataset=train_dataset,
        eval_dataset=test_dataset,
        reward_funcs=score_right_answer,
        environment_factory=ShopEnvironment,
        peft_config=LoraConfig(
            r=16,
            lora_alpha=32,
            target_modules="all-linear",
            task_type="CAUSAL_LM",
        ),
    )

    logger.info(f"Before training: {trainer.evaluate()}")
    trainer.train()
    logger.info(f"After training: {trainer.evaluate()}")
    trainer.save_model(str(OUTPUT_DIRECTORY / "adapter"))
    (OUTPUT_DIRECTORY / "history.json").write_text(
        json.dumps(trainer.state.log_history, indent=2),
    )


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(message)s",
    )
    main()
