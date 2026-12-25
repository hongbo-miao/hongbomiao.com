# Streaming Computer Use

A small vision language model watches live video of a pretend screen, finds a blue square and clicks it. It is written in Rust and shows what makes a computer use agent fast. It never touches the real screen or mouse.

The two sides run in one program and only talk over WebRTC, through a simulated network with a 40 ms round trip and a 20 Mbit/s upload:

```mermaid
flowchart LR
    subgraph Computer [Computer side]
        Board["Board<br/>pretend screen"] -->|30 fps| Encoder[H.264 encoder]
        Mouse[Simulated mouse] -->|click| Board
    end

    subgraph Model [Model side]
        Decoder[H.264 decoder] --> Frame[Newest frame]
        Frame -->|"when the screen changes:<br/>picture, 640 x 352"| Vision["Qwen3-VL-2B<br/>on PMetal and MLX"]
        Cache[(Instructions<br/>already read)] -.-> Vision
        Vision -->|"first half of the answer"| Corner[Corner of the box]
        Vision -->|"whole answer"| Middle[Middle of the box]
    end

    Encoder -->|"video, 1280 x 720"| Decoder
    Frame -->|"data channel:<br/>stop"| Mouse
    Corner -->|"data channel:<br/>move x y"| Mouse
    Middle -->|"data channel:<br/>click x y"| Mouse
```

## Run

The model runs on the GPU of an Apple silicon Mac. The first run downloads the model and MLX, and takes a few minutes.

```bash
just dev
```

This opens a window that shows the mouse turning around when the square moves, with a red dot where it clicks. It keeps the real speed and only pauses for a second after each click.

## Evaluate

```bash
just evaluate
just evaluate move-early
just test
```

`just evaluate` runs every experiment on the same squares and compares it with the first one, in about three minutes. With names, it only runs those and the first one. `just test` checks the rules around the model in a moment, without the model.

To try a new idea, add an option to `Options` in `src/evaluation.rs`, use it where the idea belongs, and add a line to `EXPERIMENTS`.

## How each approach works

| Approach | In plain words |
| --- | --- |
| **Live video** | Keep a video call open instead of asking for a photo every time. The newest picture is already there. |
| **No fixed pause** | Look as soon as the screen changes. Some agents wait after every action, such as 2 s by default in OSWorld. |
| **Watch while moving** | Keep the eyes open while the hand moves. When the screen changes, the mouse stops and turns around, instead of first clicking on the old place. |
| **Move early** | When someone says "upstairs, in the closet", start climbing the stairs at "upstairs". The model writes `450, 330, 512, 441`, and the first two numbers already are a corner of the box. The mouse starts moving there, and turns to the middle when the other two arrive. |
| **Skip certain text** | Do not wait for words that can only be one thing. Positions end at 1000, so after `450` only a comma and a space can follow. The program fills them in, and the model reads them together with the last digit instead of writing them one by one. |
| **Packed model** | Keep the 4-bit model packed while it runs. PMetal unpacks it by default, and the GPU then has to move more data for every token. |
| **Reused prompt** | Read the instructions once and remember them, so that only the new picture is read. |
| **Merged GPU steps** | Give the GPU one long list of work for the picture, instead of many small notes. |
| **Short answer** | Start the answer for the model, so that it only adds four numbers. It writes 19 tokens instead of 29 tokens of JSON. |
| **Half-size picture** | A smaller picture has less to look at: 640 x 352 instead of 1280 x 704 gives 220 picture tokens instead of 880. |

## Results

Measured on an Apple M5 Pro.

### Clicking a moving square

The square jumps to another place while the simulated mouse is on its way, about 0.1 s into a 0.4 s move. Median of 20 steps:

| Experiment | Square moves to click | Compared | Clicks on the old place | Hits |
| --- | --- | --- | --- | --- |
| `watch` | 661 ms | | 0 | 19/20 |
| `wait` | 909 ms | +248 ms | 20 | 19/20 |
| `skip-certain-text` | 633 ms | -28 ms | 0 | 19/20 |
| `move-early` | 617 ms | -45 ms | 0 | 19/20 |
| `everything` | 593 ms | -69 ms | 0 | 19/20 |

- `wait` only looks again after the click. All the others watch while the mouse moves, and `everything` is what the window uses.
- Moving early does not make the model faster. The mouse starts while the model writes the second half of the answer.
- Of the 593 ms, 400 ms is the chosen travel time of the mouse. The time that watching saves is the rest of the old move, so it depends on that too.
- A change on the screen reaches the model side in about 50 ms, median of 40.
- As soon as the screen changes, the model side sends `stop`. Without it, the mouse can still reach the old place while the model is thinking.
- Both sides run on one computer, and the model still looks at one frame at a time.

### The model alone

Median of all 144 square positions. The picture is about half the size of the screen, and the instructions are only read once:

| Version | Model writes | Look at picture | Read prompt | Write answer | Total | Hits |
| --- | --- | --- | --- | --- | --- | --- |
| Rust and MLX, used now | Box, without the certain text | 32 ms | 37 ms | 67 ms | 136 ms | 143/144 |
| Rust and MLX, used before | Box | 32 ms | 37 ms | 94 ms | 163 ms | 143/144 |
| Rust and MLX, used before | Point | 32 ms | 37 ms | 44 ms | 113 ms | 137/144 |
| Python and MLX, used before | Point | 42 ms | 36 ms | 48 ms | 127 ms | 140/144 |
| Rust and llama.cpp, used before | Point | 60 ms | 64 ms | 53 ms | 176 ms | 141/144 |

- When the model writes a point, it aims about 14 pixels too far left, so some clicks land just outside the square. Now it writes the box around the square, and the click goes to the middle. That is about 20 tokens instead of 10.
- Skipping certain text changes some of the numbers a little, because the GPU rounds differently when it reads several tokens at once. The clicks stay as close to the middle: 12.1 pixels instead of 12.3, median.
- The engine matters more than the language. On MLX, Rust reads and writes about as fast as Python.
- The [PMetal](https://github.com/Epistates/pmetal) library runs the many small GPU steps for the picture one by one, which takes 61 ms. This project merges them with PMetal's `CompiledFn`, which takes 32 ms.
- PMetal builds MLX with Xcode. The `justfile` avoids that by using the official ready-built `mlx-metal` package.

### The tricks inside the model

Each version adds one trick to the version above it. Median of 21 square positions:

| Version | Look at picture | Read prompt | Write answer | Total | Speedup |
| --- | --- | --- | --- | --- | --- |
| No tricks | 290 ms | 204 ms | 400 ms | 894 ms | 1.0x |
| + Packed model | 288 ms | 201 ms | 157 ms | 646 ms | 1.4x |
| + Reused prompt | 289 ms | 124 ms | 158 ms | 571 ms | 1.6x |
| + Merged GPU steps | 148 ms | 122 ms | 157 ms | 427 ms | 2.1x |
| + Short answer | 148 ms | 122 ms | 102 ms | 373 ms | 2.4x |
| + Half-size picture | 32 ms | 37 ms | 94 ms | 164 ms | 5.5x |

All versions hit 21/21. The switches for this test are not part of this project. Skipping certain text came later, and takes the model from 163 ms to 136 ms.

## Earlier experiment: send the screen over a network

This was measured with an earlier Python version, which has been removed. The PNG version asks for each screenshot. The WebRTC version sends H.264 video all the time. Both go through a simulated network with a 40 ms round trip and a 20 Mbit/s upload. Median of 40 changes:

| Screen | Sent as | Change to picture | Sent per change | Hits |
| --- | --- | --- | --- | --- |
| Plain | PNG request | 63 ms | 5 KB | 37/40 |
| Plain | WebRTC | 41 ms | 3 KB | 37/40 |
| Detailed | PNG request | 401 ms | 739 KB | 30/40 |
| Detailed | WebRTC | 46 ms | 14 KB | 21/40 |

- WebRTC saves the request, and the video sends little more than what changed.
- Video compression blurs a detailed picture, which may be why it has fewer hits.
- The network values are chosen, and packet loss is left out.
