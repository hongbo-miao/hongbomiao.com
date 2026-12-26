# GEPA

Uses [GEPA](https://github.com/gepa-ai/gepa) to improve an agent's prompt without training the model. A larger model reads the agent's failed attempts and rewrites the prompt.

The agent answers questions about a shop database by writing SQL. The shop has four house rules that the agent isn't told, such as prices being stored in cents.

## Results

Share of 100 test questions answered correctly by Qwen3.5-4B:

| Questions | Starting prompt | Handwritten prompt | GEPA prompt |
| --- | --- | --- | --- |
| All | 25% | 57% | **100%** |
| Need no house rule | 100% | 100% | 100% |
| Need 1 house rule | 0% | 96% | **100%** |
| Need 2 house rules | 0% | 28% | **100%** |
| Need 3 or 4 house rules | 0% | 4% | **100%** |

- **GEPA found all four rules** from the feedback on wrong answers. It used 92 agent attempts and one rewrite, and took about 2 minutes.
- **Knowing the rules wasn't enough.** The handwritten prompt lists the same four rules, one line each, but the agent often failed to combine them. GEPA's prompt also has SQL patterns and steps, which may be why it does better.
- **Runs vary.** An earlier run needed 284 attempts and five rewrites to get every validation question right.

## How It Works

1. **Try:** the agent answers six training questions with the current prompt.
2. **Reflect:** the teacher, Qwen3.5-9B, reads the questions, the SQL, the answers and the feedback, then writes a new prompt.
3. **Check:** the agent tries the same six questions again. A prompt that doesn't do better is dropped.
4. **Keep:** a better prompt is scored on 40 validation questions. GEPA picks the next prompt to improve from those that do best on at least one question.
5. **Repeat** until a prompt gets every validation question right, or after about 600 attempts.

The feedback matters most. A score only says that an answer is wrong, while this feedback also gives the right answer and a query that finds it:

```text
Wrong. The correct answer is 9.47. A query that gives it: SELECT ROUND(MIN(price) / 100.0, 2) FROM products WHERE category = 'shoes'
```

From feedback like this, the teacher wrote rules like this one:

```text
Fiscal Year Definition: The fiscal year for this company runs from February 1st of year Y to January 31st of year Y+1.
```

## Code

- [`src/shop.py`](src/shop.py) builds the database, the questions and the scorer. It keeps a question only if breaking any one of its rules changes the answer.
- [`src/agent.py`](src/agent.py) runs the agent, which has one tool, `run_sql`.
- [`src/main.py`](src/main.py) connects the agent to GEPA through an adapter, which runs the agent and writes the feedback.

## Setup

- **Data:** 48 training, 40 validation and 100 test questions. No question is in two sets, but all three use the same question templates.
- **Hardware:** MacBook Pro, Apple M5 Pro with 20 GPU cores, 64 GB memory, macOS 26.6. The models are 4-bit and run on llama.cpp 1.2.0.
- **Limits:** the results are from one run. The feedback includes a correct query, so this shows that GEPA can recover hidden rules, not that it reaches 100% on other tasks.

## Run

Install [llama.cpp](https://github.com/ggml-org/llama.cpp), then start the two models. The first start downloads about 9 GB.

```sh
just start-models
```

In another terminal:

```sh
just dev
```

It takes about 7 minutes, mostly for the test. The new prompt is saved to `output/best-prompt.md` and the scores to `output/report.json`.
