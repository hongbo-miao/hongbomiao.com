# Speculative Decoding with SGLang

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
