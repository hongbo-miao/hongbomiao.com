use std::sync::mpsc::{Receiver, RecvTimeoutError, Sender};
use std::time::{Duration, Instant};

use anyhow::{Context, Result, bail};

use crate::board::{Board, MOUSE_TRAVEL, Position};
use crate::peer::Outgoing;
use crate::video::FRAME_INTERVAL;

// Chosen, not measured
const TARGET_MOVES_AFTER: Duration = Duration::from_millis(100);
const COMMAND_TIMEOUT: Duration = Duration::from_secs(10);

pub struct StepResult {
    /// From the square moving to the click that follows it
    pub elapsed: Duration,
    pub old_place_click_count: usize,
    pub is_hit: bool,
}

struct Mouse {
    /// Unknown while only the rough direction is known
    click_position: Option<Position>,
    commanded_at: Instant,
}

pub enum Command {
    /// Start moving, and wait for the exact place to click
    Move(Position),
    Click(Position),
    /// Click on a field and type into it
    Fill(Position, String),
    Stop,
}

pub fn parse_command(text: &str) -> Option<Command> {
    if text == "stop" {
        return Some(Command::Stop);
    }
    let (name, numbers) = text.split_once(' ')?;
    let mut parts = numbers.splitn(3, ' ');
    let position = (parts.next()?.parse().ok()?, parts.next()?.parse().ok()?);
    match name {
        "fill" => Some(Command::Fill(position, parts.next()?.to_owned())),
        "move" => Some(Command::Move(position)),
        "click" => Some(Command::Click(position)),
        _ => None,
    }
}

/// The computer side: move a simulated mouse, and let a newer command change its course.
pub fn run_step(
    board: &Board,
    commands: &Receiver<Command>,
    outgoing: &Sender<Outgoing>,
) -> Result<StepResult> {
    // The random part keeps the steps from falling into the rhythm of the video
    let moves_after = TARGET_MOVES_AFTER + FRAME_INTERVAL.mul_f64(rand::random());
    let mut first_commanded_at = None;
    let mut target_moved_at = None;
    let mut mouse: Option<Mouse> = None;
    let mut old_place_click_count = 0;
    loop {
        let target_moves_at = first_commanded_at
            .filter(|_| target_moved_at.is_none())
            .map(|commanded_at| commanded_at + moves_after);
        let mouse_arrives_at = mouse
            .as_ref()
            .filter(|mouse| mouse.click_position.is_some())
            .map(|mouse| mouse.commanded_at + MOUSE_TRAVEL);
        let next_event_at = target_moves_at.into_iter().chain(mouse_arrives_at).min();

        let wait = next_event_at.map_or(COMMAND_TIMEOUT, |at| {
            at.saturating_duration_since(Instant::now())
        });
        match commands.recv_timeout(wait) {
            Ok(Command::Stop) => {
                board.stop_mouse();
                mouse = None;
                continue;
            }
            Ok(command @ (Command::Move(position) | Command::Click(position))) => {
                // A mouse that is already on its way only changes its direction
                let commanded_at = mouse
                    .as_ref()
                    .filter(|mouse| mouse.click_position.is_none())
                    .map_or_else(Instant::now, |mouse| mouse.commanded_at);
                board.move_mouse(position, commanded_at + MOUSE_TRAVEL);
                first_commanded_at.get_or_insert(commanded_at);
                mouse = Some(Mouse {
                    click_position: matches!(command, Command::Click(_)).then_some(position),
                    commanded_at,
                });
                continue;
            }
            Ok(Command::Fill(..)) => bail!("the square cannot be filled in"),
            Err(RecvTimeoutError::Timeout) if next_event_at.is_none() => {
                bail!("the model side sent no command")
            }
            Err(RecvTimeoutError::Timeout) => {}
            Err(RecvTimeoutError::Disconnected) => bail!("the connection closed"),
        }

        if next_event_at == target_moves_at {
            board.move_target();
            target_moved_at = Some(Instant::now());
            continue;
        }
        let arrived_mouse = mouse.take().context("the mouse is not moving")?;
        let moved_at = target_moved_at.context("the square has not moved yet")?;
        let click_position = arrived_mouse
            .click_position
            .context("the mouse does not know where to click")?;
        let is_hit = board.click(click_position);
        if arrived_mouse.commanded_at < moved_at {
            old_place_click_count += 1;
            outgoing.send(Outgoing::Text("done".to_owned()))?;
            continue;
        }
        return Ok(StepResult {
            elapsed: moved_at.elapsed(),
            old_place_click_count,
            is_hit,
        });
    }
}

/// Move the square and let the model side look again.
pub fn start_next_step(board: &Board, outgoing: &Sender<Outgoing>) -> Result<()> {
    board.move_target();
    outgoing.send(Outgoing::Text("done".to_owned()))?;
    Ok(())
}
