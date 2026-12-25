use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{Receiver, Sender, channel};
use std::thread;
use std::time::{Duration, Instant};

use anyhow::{Context, Result, anyhow};

use crate::board::{Board, is_target_visible};
use crate::click::square_instructions;
pub use crate::computer::StepResult;
use crate::computer::{Command, parse_command, run_step, start_next_step};
use crate::evaluation::{EVERYTHING, Options};
use crate::peer::{Incoming, Outgoing, Peer};
use crate::video::{FRAME_INTERVAL, NewestFrame, Screen, VideoDecoder, film};
use crate::vision_model::VisionModel;
use crate::watcher::watch;

pub const SEED: u64 = 0;
const STEP_COUNT: usize = 10;
const CHANGE_COUNT: usize = 40;
const CHANGE_INTERVAL: Duration = Duration::from_millis(100);
const PICTURE_TIMEOUT: Duration = Duration::from_secs(10);
// Without this pause the square moves too fast to follow in the window
const CLICK_DISPLAY: Duration = Duration::from_secs(1);

/// Everything the two sides use to talk while they are connected.
pub struct Session<'a> {
    pub newest_frame: &'a NewestFrame,
    pub is_stopped: &'a AtomicBool,
    pub to_model: Sender<Outgoing>,
    pub to_computer: Sender<Outgoing>,
    pub commands: Receiver<Command>,
    pub done_messages: Receiver<()>,
}

/// Connect both sides, film the screen, and run the test until it returns.
pub fn with_session<T>(screen: &impl Screen, test: impl FnOnce(Session) -> Result<T>) -> Result<T> {
    str0m::crypto::from_feature_flags().install_process_default();
    let newest_frame = NewestFrame::default();
    let is_stopped = AtomicBool::new(false);
    let needs_keyframe = AtomicBool::new(false);
    let (computer_peer, model_peer) = Peer::connect_pair()?;
    let (to_model, computer_outgoing) = channel();
    let (to_computer, model_outgoing) = channel();
    let (command_sender, commands) = channel();
    let (done_sender, done_messages) = channel();
    let (open_sender, open) = channel();

    thread::scope(|scope| {
        let needs_keyframe = &needs_keyframe;
        let newest_frame = &newest_frame;
        let computer_thread = scope.spawn(move || {
            computer_peer.run(&computer_outgoing, |incoming| {
                match incoming {
                    Incoming::Open => open_sender.send(())?,
                    Incoming::Text(text) => {
                        let command = parse_command(&text).context("unknown command")?;
                        // The test may already be over
                        let _ = command_sender.send(command);
                    }
                    Incoming::KeyframeRequest => needs_keyframe.store(true, Ordering::Relaxed),
                    Incoming::Video(_) => {}
                }
                Ok(())
            })
        });
        let model_thread = scope.spawn(move || {
            let mut decoder = VideoDecoder::new()?;
            model_peer.run(&model_outgoing, |incoming| {
                match incoming {
                    Incoming::Video(data) => {
                        if let Some(frame) = decoder.decode(&data)? {
                            newest_frame.set(frame);
                        }
                    }
                    Incoming::Text(_) => {
                        let _ = done_sender.send(());
                    }
                    Incoming::Open | Incoming::KeyframeRequest => {}
                }
                Ok(())
            })
        });

        let result = open
            .recv_timeout(PICTURE_TIMEOUT)
            .context("the two sides did not connect")
            .and_then(|()| {
                let video_outgoing = to_model.clone();
                let is_stopped = &is_stopped;
                let film_thread =
                    scope.spawn(move || film(screen, needs_keyframe, is_stopped, &video_outgoing));
                let result = test(Session {
                    newest_frame,
                    is_stopped,
                    to_model: to_model.clone(),
                    to_computer: to_computer.clone(),
                    commands,
                    done_messages,
                });
                is_stopped.store(true, Ordering::Relaxed);
                film_thread
                    .join()
                    .map_err(|_| anyhow!("the video thread panicked"))??;
                result
            });
        let _ = to_model.send(Outgoing::Close);
        let _ = to_computer.send(Outgoing::Close);
        for peer_thread in [computer_thread, model_thread] {
            peer_thread
                .join()
                .map_err(|_| anyhow!("a connection thread panicked"))??;
        }
        result
    })
}

/// Measure how long a change on the screen takes to reach the model side.
pub fn measure_video_delay() -> Result<Vec<Duration>> {
    let board = Board::new(SEED);
    with_session(&board, |session| {
        let wait_for_target = || {
            let target = board.target();
            session
                .newest_frame
                .wait_for(PICTURE_TIMEOUT, |frame| is_target_visible(target, frame))
                .context("the expected picture did not arrive")
        };
        wait_for_target()?;
        thread::sleep(Duration::from_secs(1));
        (0..CHANGE_COUNT)
            .map(|_| {
                thread::sleep(CHANGE_INTERVAL + FRAME_INTERVAL.mul_f64(rand::random()));
                board.move_target();
                let moved_at = Instant::now();
                wait_for_target()?;
                Ok(moved_at.elapsed())
            })
            .collect()
    })
}

/// Click until `on_step` returns false.
fn click_moving_targets(
    model: &mut VisionModel,
    options: Options,
    board: &Board,
    mut on_step: impl FnMut(StepResult) -> bool + Send,
) -> Result<()> {
    with_session(board, |session| {
        let Session {
            newest_frame,
            is_stopped,
            to_model,
            to_computer,
            commands,
            done_messages,
        } = session;
        thread::scope(|scope| {
            let computer = scope.spawn(move || {
                let mut run_steps = || {
                    while on_step(run_step(board, &commands, &to_model)?) {
                        start_next_step(board, &to_model)?;
                    }
                    Ok(())
                };
                let result = run_steps();
                is_stopped.store(true, Ordering::Relaxed);
                result
            });
            watch(
                model,
                options,
                newest_frame,
                &done_messages,
                &to_computer,
                is_stopped,
            )?;
            computer
                .join()
                .map_err(|_| anyhow!("the computer thread panicked"))?
        })
    })
}

/// Time everything together: video, network, mouse and model. The same seed moves the square in the same way.
pub fn run(model: &mut VisionModel, options: Options, seed: u64) -> Result<Vec<StepResult>> {
    let mut results = Vec::new();
    click_moving_targets(model, options, &Board::new(seed), |result| {
        results.push(result);
        results.len() <= STEP_COUNT
    })?;
    // The first step warms up and is not counted
    results.remove(0);
    Ok(results)
}

/// Keep clicking for the window, until it is closed.
pub fn run_for_window(
    model: &mut VisionModel,
    board: &Board,
    captions: &Sender<String>,
) -> Result<()> {
    model.read_instructions(&square_instructions())?;
    let mut step_count = 0;
    let mut hit_count = 0;
    click_moving_targets(model, EVERYTHING, board, |result| {
        step_count += 1;
        hit_count += usize::from(result.is_hit);
        let caption = format!(
            "{} {:.0} ms after the square moved, {hit_count}/{step_count} hits",
            if result.is_hit { "Hit" } else { "Miss" },
            result.elapsed.as_secs_f64() * 1000.0,
        );
        println!("{caption}");
        let is_window_open = captions.send(caption).is_ok();
        thread::sleep(CLICK_DISPLAY);
        is_window_open
    })
}
