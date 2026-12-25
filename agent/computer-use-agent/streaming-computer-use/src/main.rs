mod board;
mod click;
mod computer;
mod live_test;
mod model_test;
mod peer;
mod video;
mod vision_model;
mod watcher;
mod window;

use std::env;
use std::path::{Path, PathBuf};
use std::sync::mpsc::channel;
use std::thread;

use anyhow::{Context, Result, anyhow, bail};
use board::Board;
use vision_model::VisionModel;

const SYSTEM_PROMPT: &str = include_str!("computer_use_system.md");

fn load_model(directory: &Path) -> Result<VisionModel> {
    VisionModel::new(
        directory,
        &format!(
            "<|im_start|>system\n{SYSTEM_PROMPT}<|im_end|>\n<|im_start|>user\nReply with only one line: the box around the target, [x1, y1, x2, y2]"
        ),
    )
}

/// macOS only allows windows on the main thread, so everything else runs on another one.
fn run_with_window(model_directory: &Path) -> Result<()> {
    let board = &Board::new(live_test::SEED);
    let (caption_sender, captions) = channel();
    thread::scope(|scope| {
        let test_thread = scope.spawn(move || {
            live_test::run_for_window(&mut load_model(model_directory)?, board, &caption_sender)
        });
        let result = window::show(board, &captions);
        // The test stops when nobody receives its captions
        drop(captions);
        test_thread
            .join()
            .map_err(|_| anyhow!("the test thread panicked"))??;
        result
    })
}

fn main() -> Result<()> {
    let mut arguments = env::args().skip(1);
    let usage =
        "usage: streaming-computer-use <window|benchmark|benchmark-model> <model directory>";
    let mode = arguments.next().context(usage)?;
    let model_directory = PathBuf::from(arguments.next().context(usage)?);

    match mode.as_str() {
        "window" => run_with_window(&model_directory),
        "benchmark" => live_test::run(&mut load_model(&model_directory)?),
        "benchmark-model" => model_test::run(&mut load_model(&model_directory)?),
        _ => bail!(usage),
    }
}
