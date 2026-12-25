use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{Receiver, RecvTimeoutError, Sender};
use std::time::Duration;

use anyhow::Result;
use image::RgbImage;

use crate::board::to_half_size;
use crate::click::{parse_click, parse_corner};
use crate::evaluation::Options;
use crate::peer::Outgoing;
use crate::video::NewestFrame;
use crate::vision_model::VisionModel;

const STOP_CHECK_INTERVAL: Duration = Duration::from_millis(100);
const SAMPLE_STEP: usize = 4;
const MIN_COLOR_CHANGE: u8 = 100;
const MIN_CHANGED_SAMPLES: usize = 50;

/// Compare a few pixels, and ignore the small differences that video compression makes.
fn is_changed(before: &RgbImage, after: &RgbImage) -> bool {
    let red_values = |image: &RgbImage| {
        image
            .rows()
            .step_by(SAMPLE_STEP)
            .flat_map(|row| row.step_by(SAMPLE_STEP).map(|pixel| pixel[0]))
            .collect::<Vec<_>>()
    };
    red_values(before)
        .into_iter()
        .zip(red_values(after))
        .filter(|(old, new)| old.abs_diff(*new) > MIN_COLOR_CHANGE)
        .count()
        > MIN_CHANGED_SAMPLES
}

/// The model side: stop the mouse and ask the model whenever the screen has changed.
pub fn watch(
    model: &mut VisionModel,
    options: Options,
    newest_frame: &NewestFrame,
    done_messages: &Receiver<()>,
    outgoing: &Sender<Outgoing>,
    is_stopped: &AtomicBool,
) -> Result<()> {
    let mut last_frame = None;
    let mut may_look = true;
    while !is_stopped.load(Ordering::Relaxed) {
        if !options.watch_while_moving && !may_look {
            match done_messages.recv_timeout(STOP_CHECK_INTERVAL) {
                Ok(()) => may_look = true,
                Err(RecvTimeoutError::Timeout) => {}
                Err(RecvTimeoutError::Disconnected) => break,
            }
            continue;
        }
        let Some(frame) = newest_frame.wait_for(STOP_CHECK_INTERVAL, |frame| {
            last_frame
                .as_deref()
                .is_none_or(|last_frame| is_changed(last_frame, frame))
        }) else {
            continue;
        };
        if options.watch_while_moving && last_frame.is_some() {
            // Thinking takes time, and the mouse may still be on its way to the old place
            outgoing.send(Outgoing::Text("stop".to_owned()))?;
        }
        let mut is_moving = false;
        let answer = model.answer(&to_half_size(&frame), options, |text| {
            if options.move_early
                && !is_moving
                && let Some((x, y)) = parse_corner(text)
            {
                outgoing.send(Outgoing::Text(format!("move {x:.0} {y:.0}")))?;
                is_moving = true;
            }
            Ok(())
        })?;
        // A click outside the screen counts as a miss
        let (x, y) = parse_click(&answer.text).unwrap_or((-1.0, -1.0));
        outgoing.send(Outgoing::Text(format!("click {x:.0} {y:.0}")))?;
        last_frame = Some(frame);
        may_look = false;
    }
    Ok(())
}
