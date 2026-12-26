use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{Receiver, RecvTimeoutError, Sender};
use std::thread;
use std::time::{Duration, Instant};

use anyhow::{Context, Result, anyhow, bail};
use serde_json::Value;

use crate::board::{MOUSE_TRAVEL, Position, to_half_size};
use crate::click::{COORDINATE_RANGE, box_middle};
use crate::computer::Command;
use crate::evaluation::FormOptions;
use crate::form::{Form, SUBMIT, SUBMIT_LABEL};
use crate::live_test::{Session, with_session};
use crate::peer::Outgoing;
use crate::question::Question;
use crate::video::NewestFrame;
use crate::vision_model::VisionModel;

pub const INSTRUCTIONS: &str = "<|im_start|>user\n";
const MAX_LOOK_COUNT: usize = 8;
const TIMEOUT: Duration = Duration::from_secs(10);
const STOP_CHECK_INTERVAL: Duration = Duration::from_millis(50);
/// A picture needs longer than a message, so the next one may still show the old screen
const SETTLED_FRAME_COUNT: usize = 2;

pub struct FormResult {
    /// From the first look to the end of the last action
    pub elapsed: Duration,
    pub look_count: usize,
    pub is_correct: bool,
}

/// One step that the model wrote.
struct Step {
    name: String,
    text: String,
    /// Unknown if the model wrote something that is not on the screen
    position: Option<Position>,
}

/// Read the steps that are already complete in an unfinished answer.
fn parse_steps(text: &str) -> Vec<Step> {
    text.split_inclusive('}')
        .filter_map(|part| serde_json::from_str::<Value>(&part[part.find('{')?..]).ok())
        .map(|step| {
            let text_of = |key: &str| step[key].as_str().unwrap_or_default().to_owned();
            Step {
                name: text_of("name"),
                text: text_of("text"),
                position: parse_position(&step),
            }
        })
        .collect()
}

fn parse_position(step: &Value) -> Option<Position> {
    if let Some(number) = step["id"].as_u64() {
        let control = usize::try_from(number).ok()?.checked_sub(1)?;
        return (control <= SUBMIT).then(|| Form::middle(control));
    }
    let sides: Vec<_> = step["bbox_2d"]
        .as_array()?
        .iter()
        .filter_map(Value::as_f64)
        .filter(|side| (0.0..=COORDINATE_RANGE).contains(side))
        .collect();
    Some(box_middle(sides.try_into().ok()?))
}

fn ask_for(steps: &[(&str, &str)], labels: &[&str], options: FormOptions) -> String {
    let list = |lines: Vec<String>| lines.join("\n");
    let steps = list(
        steps
            .iter()
            .map(|(name, text)| format!("- {name}: {text}"))
            .collect(),
    );
    let controls = if options.control_list {
        let lines = labels.iter().enumerate();
        format!(
            "On the screen:\n{}\n\n",
            list(
                lines
                    .map(|(index, label)| format!("{}. {label}", index + 1))
                    .collect()
            )
        )
    } else {
        String::new()
    };
    let amount = if options.several_actions {
        "a JSON list with all the steps in the order above"
    } else {
        "JSON for this one step"
    };
    let place = if options.control_list {
        "\"id\": 3"
    } else {
        "\"bbox_2d\": [x1, y1, x2, y2]"
    };
    let task = if options.several_actions {
        "Fill in the form in the picture"
    } else {
        "The form in the picture is partly filled in. Do only this step"
    };
    format!(
        "{task}:\n{steps}\n\n{controls}Reply with {amount}, like this:\n{{\"name\": \"Color\", \"text\": \"Blue\", {place}}}"
    )
}

/// The model side: look, and send every action as soon as the model has written it.
fn fill_in(
    model: &mut VisionModel,
    options: FormOptions,
    form: &Form,
    newest_frame: &NewestFrame,
    done_messages: &Receiver<()>,
    outgoing: &Sender<Outgoing>,
) -> Result<usize> {
    let mut left_steps = form.wanted.clone();
    left_steps.push((SUBMIT_LABEL, "click"));
    let answer_start = if options.several_actions {
        "[{\"name\": \""
    } else {
        "{\"name\": \""
    };
    let mut frame = newest_frame
        .wait_for(TIMEOUT, |_| true)
        .context("no picture arrived")?;
    for look_count in 1..=MAX_LOOK_COUNT {
        let step_count = if options.several_actions {
            left_steps.len()
        } else {
            1
        };
        let after_picture = ask_for(&left_steps[..step_count], &form.labels, options);
        let question = Question {
            after_picture: &after_picture,
            answer_start,
            max_answer_tokens: 60 * step_count,
            certain_text: None,
        };
        let mut read_count = 0;
        let mut sent_count = 0;
        model.answer(&to_half_size(&frame), &question, |text| {
            // Only a closing bracket can complete a step
            if !text.ends_with(['}', ']', ',']) {
                return Ok(false);
            }
            for step in parse_steps(&format!("{answer_start}{text}"))
                .into_iter()
                .skip(read_count)
            {
                read_count += 1;
                let Some((x, y)) = step.position else {
                    continue;
                };
                // Remember what is done, so that the next look only asks for the rest
                // The model sometimes writes the name of the button as its text
                let found = left_steps.iter().position(|(name, text)| {
                    *name == step.name || *text == step.text || *name == step.text
                });
                let is_button = found.is_some_and(|index| left_steps[index].0 == SUBMIT_LABEL);
                if let Some(index) = found {
                    left_steps.remove(index);
                }
                outgoing.send(Outgoing::Text(if is_button {
                    format!("click {x:.0} {y:.0}")
                } else {
                    format!("fill {x:.0} {y:.0} {}", step.text)
                }))?;
                sent_count += 1;
            }
            Ok(read_count >= step_count || text.contains("}]"))
        })?;
        for _ in 0..sent_count {
            done_messages
                .recv_timeout(TIMEOUT)
                .context("an action did not finish")?;
        }
        if left_steps.is_empty() {
            return Ok(look_count);
        }
        frame = newest_frame
            .wait_for_newer(SETTLED_FRAME_COUNT, TIMEOUT)
            .context("no new picture arrived")?;
    }
    Ok(MAX_LOOK_COUNT)
}

/// The computer side: do one action after the other, until the model side is finished.
fn act(
    form: &Form,
    commands: &Receiver<Command>,
    outgoing: &Sender<Outgoing>,
    is_stopped: &AtomicBool,
) -> Result<()> {
    while !is_stopped.load(Ordering::Relaxed) {
        let command = match commands.recv_timeout(STOP_CHECK_INTERVAL) {
            Ok(command) => command,
            Err(RecvTimeoutError::Timeout) => continue,
            Err(RecvTimeoutError::Disconnected) => break,
        };
        thread::sleep(MOUSE_TRAVEL);
        match command {
            Command::Click(position) => form.act(position, ""),
            Command::Fill(position, text) => form.act(position, &text),
            Command::Move(_) | Command::Stop => bail!("the form only knows click and fill"),
        }
        outgoing.send(Outgoing::Text("done".to_owned()))?;
    }
    Ok(())
}

/// Fill in one form over the simulated network.
pub fn run(model: &mut VisionModel, options: FormOptions, seed: u64) -> Result<FormResult> {
    let form = &Form::new(seed)?;
    let (elapsed, look_count) = with_session(form, |session| {
        let Session {
            newest_frame,
            is_stopped,
            to_model,
            to_computer,
            commands,
            done_messages,
        } = session;
        // The first pictures can still be blurry
        newest_frame
            .wait_for_newer(SETTLED_FRAME_COUNT, TIMEOUT)
            .context("no picture arrived")?;
        thread::scope(|scope| {
            let computer = scope.spawn(move || act(form, &commands, &to_model, is_stopped));
            let started_at = Instant::now();
            let look_count = fill_in(
                model,
                options,
                form,
                newest_frame,
                &done_messages,
                &to_computer,
            );
            let elapsed = started_at.elapsed();
            is_stopped.store(true, Ordering::Relaxed);
            computer
                .join()
                .map_err(|_| anyhow!("the computer thread panicked"))??;
            Ok((elapsed, look_count?))
        })
    })?;
    Ok(FormResult {
        elapsed,
        look_count,
        is_correct: form.is_correct(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reads_only_complete_steps() {
        let text = r#"[{"name": "City", "text": "Paris", "id": 2}, {"name": "Name", "te"#;
        let steps = parse_steps(text);
        assert_eq!(steps.len(), 1);
        assert_eq!(steps[0].text, "Paris");
        assert_eq!(steps[0].position, Some(Form::middle(1)));
    }

    #[test]
    fn ignores_places_that_do_not_exist() {
        for place in [r#""id": 0"#, r#""id": 9"#, r#""bbox_2d": [1, 2, 3]"#] {
            let steps = parse_steps(&format!(r#"{{"name": "City", "text": "Paris", {place}}}"#));
            assert_eq!(steps[0].position, None, "{place}");
        }
    }
}
