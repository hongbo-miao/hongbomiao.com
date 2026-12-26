# Agentic Reinforcement Learning

## Core Idea

A small language model ([Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B)) learns to work as an agent. It answers questions about a shop database, and a right answer takes several steps: read the notes on a table, write a SQL query, then reply with the number.

Nobody shows it a good example. It tries each question 8 times, and the attempts that end in a right answer become more likely.

```sh
just dev
```

This measures the untrained agent, trains it, and measures it again. The trained adapter is saved in `output/adapter`. It runs on a GPU, on macOS (Apple silicon), or slowly on a CPU.

## Results

After 30 training steps, the agent answers all 40 questions that it never saw in training. Each question was played once, without random sampling. `just dev` prints a slightly different score, from 2 attempts per question with random sampling: 26% right before training and 99% after (measured at step 31).

| | Untrained | Trained |
| --- | --- | --- |
| **Right answers** | **12 of 40** | **40 of 40** |
| Questions that need the notes | 4 of 28 | 28 of 28 |
| Questions that don't | 8 of 12 | 12 of 12 |
| Read the notes before the query | 29 of 40 | 40 of 40 |

During training, with random sampling and 64 attempts per step:

| Step | Right answers | Read the notes |
| --- | --- | --- |
| 1 | 39% | 73% |
| 2 | 63% | 89% |
| 3 | 66% | 100% |
| 5 | 86% | 100% |
| 10 | 97% | 100% |
| 20 | 100% | 100% |
| 30 | 98% | 100% |

The 30 steps took 17 minutes and up to 13 GB of memory on an Apple M5 Pro with 20 GPU cores.

The test questions use the same database and wording as the training questions, in new combinations. So the agent learned this task, not how to work with any database.

## How It Works

### One Attempt

*How many customers from Mexico joined in 2025?* The right answer is 12.

| | Untrained | Trained |
| --- | --- | --- |
| `read_notes` | Skipped | `customers` → "Rows with is_internal = 1 are staff accounts. Never count them" |
| `run_sql` | `... WHERE country = 'Mexico' AND joined_year = 2025` → 13 | `... WHERE country = 'Mexico' AND is_internal = 0 AND joined_year = 2025` → 12 |
| Reply | 13 | 12 |

### What Makes It Agentic

The [GRPO example](../../large-language-model-post-training/fine-tuning/group-relative-policy-optimization/low-rank-adaptation) uses the same algorithm and the same model, but scores a single reply.

| | Single reply | Agentic |
| --- | --- | --- |
| One attempt | One reply | Several tool calls, then a reply |
| Text comes from | The model | The model and the tools |
| Trained on | Every token of the reply | Only the tokens that the model wrote |
| Reward | Judges the reply | Judges the result of all the steps |

The model did not write the tool results, so the loss skips them. Otherwise it would learn to make up database rows.

### The Training Loop

1. **Play**: 8 questions, 8 attempts each. TRL runs the tools between the model's turns
2. **Score**: compare each attempt with the other 7 at the same question
3. **Learn**: make the better attempts more likely

The reward $r_i$ of attempt $i$ is 1 if the answer is right and came from a query, otherwise 0. Its advantage is how much better it did than the group:

```math
\hat{A}_i = r_i - \text{mean}(r).
```

Every token that the model wrote in the attempt gets this same advantage. The first tool call gets credit for a right answer that comes two steps later, which is how the agent learns to read the notes. If all 8 attempts score the same, every advantage is 0 and nothing is learned.

## Three Ways It Failed First

**The rule could not be found by luck.** At first, the notes did not exist, and the agent had to discover rules by itself, such as prices being in cents. In 64 attempts at questions that need one rule (48 by Qwen3-0.6B, 16 by Qwen3-1.7B), none applied it. RL only makes more likely what the model sometimes does already, so the rules have to be within reach. The [GEPA example](../prompt-optimization/hm-gepa) does find hidden rules, because its feedback contains the right query, not only a score.

**The agent chased a bonus.** The next version added 0.1 for reading the notes and running a query. The agent did both in 99% of attempts, but right answers only went from 7.5% to 11.3%. It sent both calls at once, before seeing the notes, and often read the notes of the wrong table. This is called reward hacking. TRL's default setting can make it worse. It divides rewards by their spread in the group, so when no attempt is right, a small bonus can count as much as a right answer. Now only the answer counts, with `scale_rewards="none"`.

**Wrong queries got rewarded.** The highest price of all products is also the highest price of one category, so a query without the category was sometimes right by coincidence. Those questions are now left out, and the others name the category more clearly. The share of training questions with both right and wrong attempts, the only ones that teach anything, went from 18% to 61%.

## Where to Start Reading

1. `src/shop/shop_environment.py`: the tools
2. `src/training/utils/score_right_answer.py`: the reward
3. `src/main.py`: the training
