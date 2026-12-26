# SpecForge

Measures how much faster [Qwen4-35B-A3B](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4) answers with [speculative decoding](https://docs.sglang.io/cookbook/autoregressive/Qwen/Qwen4-35B-A3B): a small draft proposes several tokens, and the large model checks them all in one pass. It compares no draft, the draft head built into Qwen4 (MTP), and a separate [DFlash2 draft model](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) in SpecForge's SpecBundle format.

## Results

- **DFlash2 is the fastest on math and code**: 2.6 to 2.8 times the speed without a draft for one request at a time, and about 1.7 to 1.8 times with 16.
- **On chat, the built-in MTP is as good or better.** It needs no extra model, and it is ahead with 4 requests at a time.
- **How well the draft guesses decides the gain.** With DFlash2, each pass of Qwen4 yields 5.2 to 5.7 tokens on math and code, but only 3.0 on chat. MTP yields 3.4 and 2.6.
- **A busier server gains less** from either draft.

| Prompts | Requests at a time | No draft | Built-in MTP | DFlash2 draft |
| --- | --- | --- | --- | --- |
| Chat | 1 | 147 tokens/s | 226 tokens/s (x1.54) | 230 tokens/s (x1.57) |
| Math | 1 | 145 tokens/s | 276 tokens/s (x1.91) | **409 tokens/s (x2.83)** |
| Code | 1 | 147 tokens/s | 288 tokens/s (x1.96) | **380 tokens/s (x2.59)** |
| Chat | 4 | 460 tokens/s | **641 tokens/s (x1.39)** | 574 tokens/s (x1.25) |
| Math | 4 | 427 tokens/s | 733 tokens/s (x1.72) | **874 tokens/s (x2.05)** |
| Code | 4 | 457 tokens/s | 790 tokens/s (x1.73) | **913 tokens/s (x2.00)** |
| Chat | 16 | 1,152 tokens/s | 1,345 tokens/s (x1.17) | 1,336 tokens/s (x1.16) |
| Math | 16 | 1,025 tokens/s | 1,410 tokens/s (x1.38) | **1,824 tokens/s (x1.78)** |
| Code | 16 | 1,206 tokens/s | 1,730 tokens/s (x1.43) | **2,083 tokens/s (x1.73)** |

## How it speeds up

**Without a draft**, Qwen4 writes one token per pass. Each pass has to read its large weights from GPU memory, and that reading, not the math, is usually what takes the time. Checking several tokens in one pass reads the weights once for all of them, so it costs far less than several passes.

**With a draft**, each round has three steps:

```mermaid
flowchart LR
    text["Text so far"] --> guess["1. Guess<br/>The draft proposes<br/>the next few tokens"]
    guess --> check["2. Check<br/>Qwen4 reads them all<br/>in one pass"]
    check --> keep["3. Keep<br/>Right guesses, plus<br/>one token from Qwen4"]
    keep -->|Next round| text
```

1. **Guess:** a small, fast draft proposes the next few tokens.
2. **Check:** Qwen4 runs once over all of them, and works out which token it would have picked at each position.
3. **Keep:** the guesses are kept up to the first wrong one, which is replaced by Qwen4's own token.

For example, after "The capital of France":

| | Token 1 | Token 2 | Token 3 | Token 4 |
| --- | --- | --- | --- | --- |
| Draft guesses | is | Paris | , | which |
| Qwen4 would pick | is | Paris | . | |
| Kept | is | Paris | . | |

One pass gives three tokens instead of one. Qwen4 has the final say on every token, so the draft changes the speed and, apart from small rounding differences on the GPU, not the answer.

**The speedup is the tokens per round divided by the cost of a round.** For math, one request at a time:

| | No draft | Built-in MTP | DFlash2 draft |
| --- | --- | --- | --- |
| Tokens per round | 1.0 | 3.4 | 5.7 |
| Time per round | 6.9 ms | 12.3 ms | 13.8 ms |
| Cost of a round | x1.0 | x1.8 | x2.0 |
| **Speedup** | **x1.0** | **3.4 / 1.8 = x1.9** | **5.7 / 2.0 = x2.8** |

Here are the same rounds drawn to scale. In the time of 6 passes without a draft (6 tokens), three rounds give about 10 tokens with MTP and 17 with DFlash2:

```mermaid
---
displayMode: compact
---
gantt
    dateFormat x
    axisFormat %-S ms
    tickInterval 10second
    section No draft
    1 token :0, 6900
    1 token :6900, 13800
    1 token :13800, 20700
    1 token :20700, 27600
    1 token :27600, 34500
    1 token :34500, 41400
    section MTP
    3.4 tokens :0, 12300
    3.4 tokens :12300, 24600
    3.4 tokens :24600, 36900
    section DFlash2
    5.7 tokens :0, 13800
    5.7 tokens :13800, 27600
    5.7 tokens :27600, 41400
```

- **Why DFlash2 beats MTP here:** MTP guesses 3 tokens one after another, so a round gives at most 4. DFlash2 guesses 7 in parallel, so a round gives up to 8 and costs only a little more.
- **Why chat gains less:** the next words of a chat answer are harder to guess than the next step of a calculation or a line of code, so more guesses are thrown away.
- **Why a busy server gains less:** 16 requests already share each read of the weights, so there is less waste to save. DFlash2 still gives 5.7 tokens per round on math, but a round now costs about 3.2 times a normal pass instead of 2.0.

## Setup

- **Prompts:** 80 each from MT-Bench (chat), GSM8K (math) and HumanEval (code), with thinking on, temperature 0 and up to 512 new tokens.
- **Hardware:** one NVIDIA RTX PRO 6000 Blackwell Server Edition (96 GB), 24 Intel Xeon 6776P vCPUs, 214 GB of memory, Ubuntu 24.04.
- **Measurement:** average of two runs, with SGLang 1.0.1. The runs differ by up to about 5% without a draft and with MTP, and by up to about 14% with DFlash2, so small gaps mean little.
- **Answers:** only speed is measured, not quality. Answers rarely match word for word with and without a draft, but Qwen4 without a draft also repeated only 4 of 120 answers when asked twice.
- **Limits:** this is one model on one GPU. The 4-bit (NVFP4) weights need an NVIDIA Blackwell GPU, and take 47 GB of its memory.

## Run

Needs Rust to build one of SGLang's dependencies.

```sh
just install-dependencies
just dev
```

`just dev` runs all three setups once. It takes about 65 minutes the first time, including about 25 minutes of compiling GPU code, and about 40 minutes after that.
