mod board;
mod click;
mod computer;
mod evaluation;
mod form;
mod form_test;
mod live_test;
mod model_test;
mod peer;
mod question;
mod video;
#[cfg_attr(not(target_os = "macos"), path = "vision_model_stub.rs")]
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

/// macOS only allows windows on the main thread, so everything else runs on another one.
fn run_with_window(model_directory: &Path) -> Result<()> {
    let board = &Board::new(live_test::SEED);
    let (caption_sender, captions) = channel();
    thread::scope(|scope| {
        let test_thread = scope.spawn(move || {
            live_test::run_for_window(
                &mut VisionModel::new(model_directory)?,
                board,
                &caption_sender,
            )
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
    let usage = "usage: streaming-computer-use <window|evaluate> <model directory> [experiment...]";
    let mode = arguments.next().context(usage)?;
    let model_directory = PathBuf::from(arguments.next().context(usage)?);

    match mode.as_str() {
        "window" => run_with_window(&model_directory),
        "evaluate" => evaluation::run(
            &mut VisionModel::new(&model_directory)?,
            &arguments.collect::<Vec<_>>(),
        ),
        _ => bail!(usage),
    }
}
